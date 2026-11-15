// Paged attention decode over an fp4 KV cache: one query token per seq, split-KV across blocks, merge fused into the
// last block of each (seq, kv head).
// block = 1 query row x 8 GQA heads (M = 8, padded to one m16 tile), one split of the KV range, tiles of BN tokens:
//   S = Q K^T : Q on reg (one m-tile); warps split the tile's tokens (BN / 4 each), a K fragment is dequantized once
//   softmax   : row max reduced across warps through smem, P (bf16, 8 rows) written to smem, l kept per warp on reg
//   O += P V  : warps split head_dim (d / 4 each), a V fragment is dequantized once; V rows are loaded coalesced by
//               the whole block and parked in smem
//   merge     : every block writes its unnormalized O and (max, sum); the last block of the (seq, kv head) combines
// K / V packed bytes are register double buffered: the next tile's loads are issued before this tile's mmas.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "fp4_common.cuh"

#ifndef ATTN_BN
#define ATTN_BN 128
#endif
constexpr int HEAD_DIM = 128, GQA = 8, WARPS = 4, BN = ATTN_BN;
constexpr int WARP_TOK = BN / WARPS, K_NT = WARP_TOK / 8, WARP_D = HEAD_DIM / WARPS, V_ITEMS = BN * 4 / (WARPS * 32);
static_assert((BN == 64 || BN == 128) && WARP_D == 32, "a warp: K_NT token n-tiles in S, 4 head-dim n-tiles in O");

struct DecodeParams {
    const __nv_bfloat16* q; const uint8_t* k_cache; const uint8_t* v_cache; const uint8_t* k_scale;
    const uint8_t* v_scale; const int* block_tables; const int* q_seq; const int* q_ctx;
    __nv_bfloat16* o; float* o_part; float2* ml_part; int* counters;
    int q_stride_row, q_stride_head, o_stride_row, o_stride_head, bt_stride;
    float scale_log2;
    int num_kv_heads, block_size, num_heads, splits;
};

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ float bf16x2_sum(uint32_t v) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
    return f.x + f.y;
}

// the 8 valid rows of an A fragment (rows 0..7, k 0..7 and k 8..15): lanes 0..15 supply row lane % 8, half lane / 8
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&a)[2], const void* src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(src));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(a[0]), "=r"(a[1]) : "r"(addr));
}

__global__ void __launch_bounds__(WARPS * 32) attn_decode_kernel(DecodeParams p) {
    __shared__ uint32_t lut[16];
    // P [8 heads, BN]: rows of 16-byte chunks, chunk ^= row so the 8 row addresses of an ldmatrix phase hit 8 bank groups
    __shared__ __align__(16) uint4 p_tile[GQA][BN / 8];
    // the tile's V rows [BN tokens, 4 x 16-byte chunks] and 8 scale bytes per token; chunk ^= tok / 2 % 4 so the 4
    // tokens 2t (+1) a PV fragment read touches hit 4 bank groups
    __shared__ __align__(16) uint4 v_tile[BN][HEAD_DIM / 32];
    __shared__ __align__(8) uint2 v_sc_tile[BN];
    // per head, the 4 warps' max (each KV tile), then their partial sums (at the end)
    __shared__ __align__(16) float4 row_red[GQA];
    __shared__ int is_last;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, lane_grp = lane >> 2, lane_in_grp = lane & 3;
    init_lut(lut);

    // this block's query row, kv head and split; the split covers whole tiles of the row's ctx
    const int split = blockIdx.x, kv_head = blockIdx.y, row = blockIdx.z, q_head = kv_head * GQA + lane_grp;
    const int ctx = p.q_ctx[row];
    const int* seq_blocks = p.block_tables + (size_t)p.q_seq[row] * p.bt_stride;
    const int split_len = ((ctx + p.splits - 1) / p.splits + BN - 1) / BN * BN;
    const int tok_begin = min(ctx, split * split_len), tok_end = min(ctx, tok_begin + split_len);
    const int num_tiles = (tok_end - tok_begin + BN - 1) / BN;

    // Q on reg for the whole loop: head lane_grp, d 32 lane_in_grp .. + 31 (the K fragment byte order, see
    // fp4_common.cuh); rows 8..15 of the m-tile are padding, their A registers are 0
    uint32_t q_reg[16];
    {
        const uint4* src = reinterpret_cast<const uint4*>(p.q + (size_t)row * p.q_stride_row + q_head * p.q_stride_head
                                                          + 32 * lane_in_grp);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v = src[i];
            q_reg[4 * i] = v.x; q_reg[4 * i + 1] = v.y; q_reg[4 * i + 2] = v.z; q_reg[4 * i + 3] = v.w;
        }
    }

    // logical token -> its row in the paged cache
    auto cache_row = [&](int tok) -> size_t {
        return ((size_t)seq_blocks[tok / p.block_size] * p.block_size + tok % p.block_size) * p.num_kv_heads + kv_head;
    };
    // this lane's K bytes of a tile: token WARP_TOK warp + 8 n + lane_grp, bytes 16 lane_in_grp .. + 15, 2 scales
    auto load_k = [&](int tile_tok, uint4 (&words)[K_NT], uint32_t (&sc)[K_NT]) {
        #pragma unroll
        for (int n = 0; n < K_NT; ++n) {
            const int tok = tile_tok + WARP_TOK * warp + 8 * n + lane_grp;
            words[n] = make_uint4(0, 0, 0, 0); sc[n] = 0;
            if (tok < tok_end) {
                const size_t r = cache_row(tok);
                words[n] = ld_stream128(p.k_cache + r * (HEAD_DIM / 2) + 16 * lane_in_grp);
                sc[n] = *reinterpret_cast<const uint16_t*>(p.k_scale + r * (HEAD_DIM / 16) + 2 * lane_in_grp);
            }
        }
    };
    // this thread's share of the tile's V rows: 4 consecutive threads copy one 64-byte row (coalesced), threads 0..BN-1
    // one row's 8 scale bytes
    auto load_v = [&](int tile_tok, uint4 (&words)[V_ITEMS], uint2& sc) {
        #pragma unroll
        for (int i = 0; i < V_ITEMS; ++i) {
            const int item = tid + WARPS * 32 * i, tok = tile_tok + item / 4;
            words[i] = make_uint4(0, 0, 0, 0);
            if (tok < tok_end) words[i] = ld_stream128(p.v_cache + cache_row(tok) * (HEAD_DIM / 2) + 16 * (item % 4));
        }
        sc = make_uint2(0, 0);
        if (tid < BN && tile_tok + tid < tok_end)
            sc = *reinterpret_cast<const uint2*>(p.v_scale + cache_row(tile_tok + tid) * (HEAD_DIM / 16));
    };

    uint4 k_words[K_NT], next_k_words[K_NT], v_words[V_ITEMS];
    uint32_t k_sc[K_NT], next_k_sc[K_NT];
    uint2 v_sc;
    // pipeline prologue: the first tile's K / V
    if (num_tiles > 0) { load_k(tok_begin, k_words, k_sc); load_v(tok_begin, v_words, v_sc); }
    float row_max = -INFINITY, row_sum = 0.f, acc_o[4][4] = {};

    // loop over the split's KV tiles: S = Q K^T, online softmax, O += P V
    for (int tile = 0; tile < num_tiles; ++tile) {
        const int tile_tok = tok_begin + tile * BN;
        // every warp is done with the previous tile's V / P: park this tile's V rows, then prefetch the next tile
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < V_ITEMS; ++i) {
            const int item = tid + WARPS * 32 * i, tok = item / 4;
            v_tile[tok][(item % 4) ^ ((tok >> 1) & 3)] = v_words[i];
        }
        if (tid < BN) v_sc_tile[tid] = v_sc;
        if (tile + 1 < num_tiles) {
            load_k(tile_tok + BN, next_k_words, next_k_sc);
            load_v(tile_tok + BN, v_words, v_sc);
        }

        uint32_t k_s[K_NT][2];
        #pragma unroll
        for (int n = 0; n < K_NT; ++n) { k_s[n][0] = e4m3_bf16x2(k_sc[n]); k_s[n][1] = e4m3_bf16x2(k_sc[n] >> 8); }
        float s_acc[K_NT][4] = {};
        // loop over the head dim in mma steps: dequantize the warp's K fragments once, mma with the Q m-tile
        #pragma unroll
        for (int j = 0; j < HEAD_DIM / 16; ++j) {
            const uint32_t q_frag[4] = {q_reg[2 * j], 0u, q_reg[2 * j + 1], 0u};
            #pragma unroll
            for (int n = 0; n < K_NT; ++n) {
                const uint32_t k_bytes = (&k_words[n].x)[j >> 1] >> (16 * (j & 1));
                mma_bf16(s_acc[n], q_frag, dec(lut, k_bytes, k_s[n][j >> 2]), dec(lut, k_bytes >> 8, k_s[n][j >> 2]));
            }
        }

        // mask the ragged tail (only the split's last tile), scale, and take the warp's row max; c2 / c3 are padding
        const int tok_base = tile_tok + WARP_TOK * warp + 2 * lane_in_grp;
        const bool full_tile = tile_tok + BN <= tok_end;
        float mx = -INFINITY;
        #pragma unroll
        for (int n = 0; n < K_NT; ++n)
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                float& s = s_acc[n][c];
                if (full_tile) s *= p.scale_log2;
                else s = tok_base + 8 * n + c < tok_end ? s * p.scale_log2 : -INFINITY;
                mx = fmaxf(mx, s);
            }
        // reduce across the lanes sharing a row, then hand the warp's max to the other warps
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        if (lane_in_grp == 0) reinterpret_cast<float*>(&row_red[lane_grp])[warp] = mx;
        __syncthreads();

        // online softmax: block max, rescale O / l, P = exp(S - max) to smem
        const float4 warp_max = row_red[lane_grp];
        const float new_max = fmaxf(fmaxf(row_max, fmaxf(warp_max.x, warp_max.y)), fmaxf(warp_max.z, warp_max.w));
        const float ref = new_max == -INFINITY ? 0.f : new_max;
        const float rescale = exp2f(row_max - ref);
        row_max = new_max;
        float p_sum = 0.f;
        #pragma unroll
        for (int n = 0; n < K_NT; ++n) {
            const uint32_t p_pair = pack_bf16(exp2f(s_acc[n][0] - ref), exp2f(s_acc[n][1] - ref));
            p_sum += bf16x2_sum(p_pair);
            reinterpret_cast<uint32_t*>(&p_tile[lane_grp][(K_NT * warp + n) ^ lane_grp])[lane_in_grp] = p_pair;
        }
        row_sum = row_sum * rescale + p_sum;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) { acc_o[nt][0] *= rescale; acc_o[nt][1] *= rescale; }
        __syncthreads();

        // loop over the tile's tokens in mma steps: O += P V on the warp's head-dim slice
        #pragma unroll
        for (int ks = 0; ks < BN / 16; ++ks) {
            // V B fragments: tokens 16 ks + {2t, 2t+1 | 2t+8, 2t+9}, head dim 32 warp + 4 lane_grp + nt (nt = n-tile)
            uint32_t v_bytes[4], v_s[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tok = 16 * ks + 2 * lane_in_grp + (i & 1) + 8 * (i >> 1);
                v_bytes[i] = reinterpret_cast<const uint16_t*>(&v_tile[tok][warp ^ ((tok >> 1) & 3)])[lane_grp];
                v_s[i] = reinterpret_cast<const uint8_t*>(&v_sc_tile[tok])[2 * warp + (lane_grp >> 2)];
            }
            const uint32_t v_s01 = (e4m3_bf16x2(v_s[0]) & 0xFFFF) | (e4m3_bf16x2(v_s[1]) << 16);
            const uint32_t v_s23 = (e4m3_bf16x2(v_s[2]) & 0xFFFF) | (e4m3_bf16x2(v_s[3]) << 16);
            uint32_t p_half[2];
            const int p_row = lane & 7;
            ldmatrix_x2(p_half, &p_tile[p_row][(2 * ks + ((lane >> 3) & 1)) ^ p_row]);
            const uint32_t p_frag[4] = {p_half[0], 0u, p_half[1], 0u};
            // dequantize the warp's 4 V fragments once, mma with the P m-tile
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int shift = 4 * nt;
                mma_bf16(acc_o[nt], p_frag,
                         hmul2(lut[(v_bytes[0] >> shift) & 0xF] | (lut[(v_bytes[1] >> shift) & 0xF] << 16), v_s01),
                         hmul2(lut[(v_bytes[2] >> shift) & 0xF] | (lut[(v_bytes[3] >> shift) & 0xF] << 16), v_s23));
            }
        }

        // swap K buffers: the next tile becomes the current one
        #pragma unroll
        for (int n = 0; n < K_NT; ++n) { k_words[n] = next_k_words[n]; k_sc[n] = next_k_sc[n]; }
    }

    // finish the split's row sum: across the lanes sharing a row, then across the warps through smem
    row_sum += __shfl_xor_sync(0xffffffff, row_sum, 1);
    row_sum += __shfl_xor_sync(0xffffffff, row_sum, 2);
    __syncthreads();
    if (lane_in_grp == 0) reinterpret_cast<float*>(&row_red[lane_grp])[warp] = row_sum;
    __syncthreads();
    const float4 warp_sum = row_red[lane_grp];

    // store the split's unnormalized O (the lane holds head dims 32 warp + 8 lane_in_grp .. + 7) and its (max, sum)
    const size_t part = ((size_t)row * p.num_heads + q_head) * p.splits + split;
    float4* o_dst = reinterpret_cast<float4*>(p.o_part + part * HEAD_DIM + WARP_D * warp + 8 * lane_in_grp);
    o_dst[0] = make_float4(acc_o[0][0], acc_o[1][0], acc_o[2][0], acc_o[3][0]);
    o_dst[1] = make_float4(acc_o[0][1], acc_o[1][1], acc_o[2][1], acc_o[3][1]);
    if (warp == 0 && lane_in_grp == 0)
        p.ml_part[part] = make_float2(row_max, warp_sum.x + warp_sum.y + warp_sum.z + warp_sum.w);

    // count this split in; the last block of the (seq, kv head) merges all splits and resets the counter
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        int* counter = p.counters + row * p.num_kv_heads + kv_head;
        is_last = atomicAdd(counter, 1) == p.splits - 1;
        if (is_last) *counter = 0;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    // merge: thread -> head tid / 16, head dims 8 (tid % 16) .. + 7; combine the splits by their (max, sum)
    const int head = kv_head * GQA + tid / 16, d0 = 8 * (tid % 16);
    const size_t base = ((size_t)row * p.num_heads + head) * p.splits;
    float mx = -INFINITY, total = 0.f, out[8] = {};
    // combined max over the splits
    for (int s = 0; s < p.splits; ++s) mx = fmaxf(mx, __ldcg(&p.ml_part[base + s]).x);
    // weight each non-empty split's sum and partial O
    for (int s = 0; s < p.splits; ++s) {
        const float2 ml = __ldcg(&p.ml_part[base + s]);
        if (ml.y > 0.f) {
            const float weight = exp2f(ml.x - mx);
            const float4* src = reinterpret_cast<const float4*>(p.o_part + (base + s) * HEAD_DIM + d0);
            const float4 a = __ldcg(src), b = __ldcg(src + 1);
            total += weight * ml.y;
            out[0] += weight * a.x; out[1] += weight * a.y; out[2] += weight * a.z; out[3] += weight * a.w;
            out[4] += weight * b.x; out[5] += weight * b.y; out[6] += weight * b.z; out[7] += weight * b.w;
        }
    }
    const float inv = total > 0.f ? 1.f / total : 0.f;
    *reinterpret_cast<uint4*>(p.o + (size_t)row * p.o_stride_row + head * p.o_stride_head + d0) =
        make_uint4(pack_bf16(out[0] * inv, out[1] * inv), pack_bf16(out[2] * inv, out[3] * inv),
                   pack_bf16(out[4] * inv, out[5] * inv), pack_bf16(out[6] * inv, out[7] * inv));
}

// decode: one query row per seq, split-KV over `splits` blocks per (row, kv head), merge fused into the last block
torch::Tensor paged_attn_decode(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
                                torch::Tensor block_tables, torch::Tensor q_seq, torch::Tensor q_ctx, double scale,
                                torch::Tensor k_scale, torch::Tensor v_scale, int64_t splits) {
    const int num_rows = q.size(0), num_heads = q.size(1), num_kv_heads = k_cache.size(2);
    TORCH_CHECK(q.size(2) == HEAD_DIM && num_heads / num_kv_heads == GQA, "head_dim 128, GQA 8");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.stride(2) == 1 && q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0,
                "q: bf16, unit-stride head_dim, 16-byte aligned rows");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous() && k_scale.is_contiguous() && v_scale.is_contiguous()
                && k_scale.element_size() == 1, "contiguous cache, e4m3 scales as uint8");
    TORCH_CHECK(block_tables.scalar_type() == torch::kInt32 && q_seq.scalar_type() == torch::kInt32 &&
                q_ctx.scalar_type() == torch::kInt32, "int32 tables");
    // split counters: zeroed once, every merge resets its own back to 0
    static torch::Tensor counters;
    if (!counters.defined() || counters.numel() < num_rows * num_kv_heads || counters.device() != q.device())
        counters = torch::zeros({num_rows * num_kv_heads}, q.options().dtype(torch::kInt32));
    auto o = torch::empty_like(q);
    auto o_part = torch::empty({num_rows, num_heads, splits, HEAD_DIM}, q.options().dtype(torch::kFloat32));
    auto ml_part = torch::empty({num_rows, num_heads, splits, 2}, q.options().dtype(torch::kFloat32));
    DecodeParams p{reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), k_cache.data_ptr<uint8_t>(),
                   v_cache.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(k_scale.data_ptr()),
                   reinterpret_cast<const uint8_t*>(v_scale.data_ptr()), block_tables.data_ptr<int>(),
                   q_seq.data_ptr<int>(), q_ctx.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(o.data_ptr()),
                   o_part.data_ptr<float>(), reinterpret_cast<float2*>(ml_part.data_ptr<float>()),
                   counters.data_ptr<int>(),
                   (int)q.stride(0), (int)q.stride(1), (int)o.stride(0), (int)o.stride(1), (int)block_tables.stride(0),
                   (float)(scale * 1.4426950408889634), num_kv_heads, (int)k_cache.size(1), num_heads, (int)splits};
    const dim3 grid(splits, num_kv_heads, num_rows);
    attn_decode_kernel<<<grid, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(p);
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("paged_attn_decode", &paged_attn_decode); }
