// Paged attention prefill over an fp4 KV cache, Q tile staged on smem so every decoded K / V fragment is reused.
// block = Q_ROWS query rows x 8 GQA heads = BM rows of one seq, looping over KV tiles of BN tokens:
//   S = Q K^T : warps split the tile's tokens (BN / 4 each); a K fragment is dequantized once, mma'd with all Q m-tiles
//   softmax   : row max reduced across warps through smem, P (bf16) written to smem, l kept per warp on reg
//   O += P V  : warps split head_dim (d / 4 each); a V fragment is dequantized once, mma'd with all P m-tiles, O on reg
// K / V packed bytes + scales go through a 2-stage cp.async smem ring: the next tile is in flight during this tile's
// mmas, with no registers spent on the prefetch.
// Register-trim variants (compile-time):
//   OPT_M_SMEM  : m lives only on smem (double-buffered by tile parity), not on reg
//   OPT_L_SMEM  : l folded per tile into a per-warp slot on smem, not on reg
//   OPT_SCALARS : 32-bit cache offsets, ldmatrix addresses as one per-lane base ^ step bits
//   ATTN_BN     : KV tile tokens, 64 or 32 (S on reg = BM x BN / 128)
#ifndef OPT_M_SMEM
#define OPT_M_SMEM 0
#endif
#ifndef OPT_L_SMEM
#define OPT_L_SMEM 0
#endif
#ifndef OPT_SCALARS
#define OPT_SCALARS 0
#endif
#ifndef ATTN_BN
#define ATTN_BN 64
#endif
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "fp4_common.cuh"

constexpr int HEAD_DIM = 128, GQA = 8, WARPS = 4, Q_ROWS = 8, BM = Q_ROWS * GQA, BN = ATTN_BN, KV_STAGES = 2;
constexpr int M_TILES = BM / 16, WARP_TOK = BN / WARPS, K_NT = WARP_TOK / 8, WARP_D = HEAD_DIM / WARPS;
static_assert((BN == 64 || BN == 32) && WARP_D == 32, "a warp: K_NT token n-tiles in S, 4 head-dim n-tiles in O");
#if OPT_SCALARS
typedef uint32_t off_t_;
#else
typedef size_t off_t_;
#endif

// P chunk swizzle: 8 chunks per row (BN 64) -> chunk ^ row % 8; 4 chunks per row (BN 32) -> chunk ^ (row / 2 % 4)
__device__ __forceinline__ int p_swz(int r) { return BN == 64 ? (r & 7) : ((r >> 1) & 3); }

struct AttnParams {
    const __nv_bfloat16* q; const uint8_t* k_cache; const uint8_t* v_cache; const uint8_t* k_scale;
    const uint8_t* v_scale; const int* block_tables; const int* q_seq; const int* q_ctx;
    __nv_bfloat16* o;
    int q_stride_row, q_stride_head, o_stride_row, o_stride_head, bt_stride;
    float scale_log2;
    int num_kv_heads, block_size, num_rows;
};

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ float bf16x2_sum(uint32_t v) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v));
    return f.x + f.y;
}

// A fragment of mma m16n8k16 from a 16 x 16 bf16 tile: lane supplies the address of row lane % 16, 8-col half lane / 16
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&a)[4], const void* src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(src));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_addr(uint32_t (&a)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}

// async global -> smem copies; an invalid source zero-fills the destination
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(gmem), "r"(valid ? 16 : 0));
}

__device__ __forceinline__ void cp_async8(void* smem, const void* gmem, bool valid) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(s), "l"(gmem), "r"(valid ? 8 : 0));
}

__global__ void __launch_bounds__(WARPS * 32) attn_prefill_kernel(AttnParams p) {
    __shared__ uint32_t lut[16];
    // Q [BM, d] in the permuted k order of the K fragments, P [BM, BN]: rows of 16-byte chunks, chunk ^= row % 8 so
    // the 8 row addresses of each ldmatrix phase hit 8 different bank groups
    __shared__ __align__(256) uint4 q_tile[BM][HEAD_DIM / 8];
    __shared__ __align__(256) uint4 p_tile[BM][BN / 8];
    // KV ring: per stage, K / V packed rows [BN tokens, 4 x 16-byte chunks] and their 8 scale bytes per token; the V
    // chunk is stored at chunk ^ (tok / 2 % 4) so the 4 tokens 2t (+1) a PV fragment read touches hit 4 bank groups
    __shared__ __align__(16) uint4 k_ring[KV_STAGES][BN][HEAD_DIM / 32];
    __shared__ __align__(16) uint4 v_ring[KV_STAGES][BN][HEAD_DIM / 32];
    __shared__ __align__(8) uint2 k_sc_ring[KV_STAGES][BN];
    __shared__ __align__(8) uint2 v_sc_ring[KV_STAGES][BN];
    // per row, the 4 warps' max (each KV tile), then their partial sums (at the end)
    __shared__ __align__(16) float4 row_red[BM];
#if OPT_M_SMEM
    __shared__ float row_m[2][BM];          // block row max, read at tile parity, written at the next parity
#endif
#if OPT_L_SMEM
    __shared__ __align__(16) float4 row_l[BM];   // per row, each warp's running partial sum
#endif
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, lane_grp = lane >> 2, lane_in_grp = lane & 3;
    init_lut(lut);
#if OPT_M_SMEM
    if (tid < BM) row_m[0][tid] = -INFINITY;
#endif
#if OPT_L_SMEM
    if (tid < BM) row_l[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
#endif

    // this block's rows (longest first): row r of the tile is query row row_base + r / 8, head kv_head * 8 + r % 8
    const int row_base = (gridDim.x - 1 - blockIdx.x) * Q_ROWS, kv_head = blockIdx.y;
    const int* seq_blocks = p.block_tables + (size_t)p.q_seq[row_base] * p.bt_stride;
    // causal ctx: the block's query rows are consecutive tokens of one seq, so query row i of the tile sees
    // ctx_min + i tokens (rows past num_rows are computed but never stored); this lane's rows are 16 mt + lane_grp + 8 h,
    // i.e. query row 2 mt + h
    const int ctx_min = p.q_ctx[row_base], ctx_max = ctx_min + min(Q_ROWS, p.num_rows - row_base) - 1;
    const int num_tiles = (ctx_max + BN - 1) / BN;

    // logical token -> its row in the paged cache
    auto cache_row = [&](int tok) -> off_t_ {
        return ((off_t_)seq_blocks[tok / p.block_size] * p.block_size + tok % p.block_size) * p.num_kv_heads + kv_head;
    };
    // issue one tile's K / V into a ring stage: 4 consecutive threads copy one 64-byte row (coalesced), threads
    // 0..63 copy the K scales and 64..127 the V scales; tokens past ctx_max are zero-filled
    auto load_kv = [&](int tile, int stage) {
        #pragma unroll
        for (int i = 0; i < BN * 4 / (WARPS * 32); ++i) {
            const int item = tid + WARPS * 32 * i, tok = item / 4, chunk = item % 4, abs_tok = tile * BN + tok;
            const bool valid = abs_tok < ctx_max;
            const off_t_ off = valid ? cache_row(abs_tok) * (HEAD_DIM / 2) + 16 * chunk : 0;
            cp_async16(&k_ring[stage][tok][chunk], p.k_cache + off, valid);
            cp_async16(&v_ring[stage][tok][chunk ^ ((tok >> 1) & 3)], p.v_cache + off, valid);
        }
        const int tok = tid % BN, abs_tok = tile * BN + tok;
        const bool valid = abs_tok < ctx_max;
        const off_t_ off = valid ? cache_row(abs_tok) * (HEAD_DIM / 16) : 0;
        if (tid < BN) cp_async8(&k_sc_ring[stage][tok], p.k_scale + off, valid);
        else if (tid < 2 * BN) cp_async8(&v_sc_ring[stage][tok], p.v_scale + off, valid);
        asm volatile("cp.async.commit_group;");
    };
    // pipeline prologue: the first tile's K / V in flight while Q is staged
    load_kv(0, 0);

    // stage the Q tile: item (row, mma k step j) gathers the 4-element runs d = 32 t + 4 j .. + 3 (t = 0..3), the
    // halves go to logical k {2t, 2t+1} (chunk 2j) and {2t+8, 2t+9} (chunk 2j+1), matching the K fragment byte order
    for (int item = tid; item < BM * (HEAD_DIM / 16); item += WARPS * 32) {
        const int r = item / (HEAD_DIM / 16), j = item % (HEAD_DIM / 16);
        const int q_row = row_base + r / GQA, q_head = kv_head * GQA + r % GQA;
        uint2 run[4] = {};
        if (q_row < p.num_rows) {
            const __nv_bfloat16* src = p.q + (size_t)q_row * p.q_stride_row + q_head * p.q_stride_head + 4 * j;
            #pragma unroll
            for (int t = 0; t < 4; ++t) run[t] = *reinterpret_cast<const uint2*>(src + 32 * t);
        }
        q_tile[r][(2 * j) ^ (r & 7)] = make_uint4(run[0].x, run[1].x, run[2].x, run[3].x);
        q_tile[r][(2 * j + 1) ^ (r & 7)] = make_uint4(run[0].y, run[1].y, run[2].y, run[3].y);
    }

    float acc_o[M_TILES][4][4] = {};
#if !OPT_M_SMEM
    float row_max[M_TILES][2];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) row_max[mt][0] = row_max[mt][1] = -INFINITY;
#endif
#if !OPT_L_SMEM
    float row_sum[M_TILES][2];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) row_sum[mt][0] = row_sum[mt][1] = 0.f;
#endif
#if OPT_SCALARS
    // per-lane ldmatrix bases: row lane % 16, 8-col half lane / 16, swizzle folded in; the step's chunk bits are then
    // a XOR (rows are 256 / 128 / 64-byte aligned, so the XOR stays inside the row)
    const uint32_t q_lane_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&q_tile[lane & 15][0]))
                                 | ((((lane >> 4) ^ (lane & 7)) & 15) << 4);
    const uint32_t p_lane_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&p_tile[lane & 15][0]))
                                 | ((((lane >> 4) ^ p_swz(lane & 15)) & (BN / 8 - 1)) << 4);
#endif

    // loop over the KV tiles: S = Q K^T, online softmax, O += P V
    for (int tile = 0; tile < num_tiles; ++tile) {
        const int stage = tile % KV_STAGES;
        // this tile's K / V landed (and Q / LUT on the first tile); every warp is also done with the previous tile, so
        // its stage is free for the next tile's copies, which then run under this tile's mmas
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (tile + 1 < num_tiles) load_kv(tile + 1, (tile + 1) % KV_STAGES);

        // this lane's K: token WARP_TOK warp + 8 n + lane_grp, bytes 16 lane_in_grp .. + 15, and their 2 scales
        uint4 k_words[K_NT]; uint32_t k_s[K_NT][2];
        #pragma unroll
        for (int n = 0; n < K_NT; ++n) {
            const int tok = WARP_TOK * warp + 8 * n + lane_grp;
            k_words[n] = k_ring[stage][tok][lane_in_grp];
            const uint32_t sc = reinterpret_cast<const uint16_t*>(&k_sc_ring[stage][tok])[lane_in_grp];
            k_s[n][0] = e4m3_bf16x2(sc); k_s[n][1] = e4m3_bf16x2(sc >> 8);
        }

        float s_acc[M_TILES][K_NT][4] = {};
        // loop over the head dim in mma steps: dequantize the warp's 2 K fragments once, mma with all Q m-tiles
        #pragma unroll
        for (int j = 0; j < HEAD_DIM / 16; ++j) {
            uint32_t k_frag[K_NT][2];
            #pragma unroll
            for (int n = 0; n < K_NT; ++n) {
                const uint32_t k_bytes = (&k_words[n].x)[j >> 1] >> (16 * (j & 1));
                k_frag[n][0] = dec(lut, k_bytes, k_s[n][j >> 2]);
                k_frag[n][1] = dec(lut, k_bytes >> 8, k_s[n][j >> 2]);
            }
            // loop over the Q m-tiles
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint32_t q_frag[4];
#if OPT_SCALARS
                ldmatrix_x4_addr(q_frag, (q_lane_addr + mt * 16 * HEAD_DIM * 2) ^ (j << 5));
#else
                ldmatrix_x4(q_frag, &q_tile[16 * mt + (lane & 15)][(2 * j + (lane >> 4)) ^ (lane & 7)]);
#endif
                #pragma unroll
                for (int n = 0; n < K_NT; ++n) mma_bf16(s_acc[mt][n], q_frag, k_frag[n][0], k_frag[n][1]);
            }
        }

        // mask out-of-range / future tokens (only on the diagonal tiles: a tile below every row's ctx is fully
        // visible), scale, and take the warp's row max
        const int tok_base = tile * BN + WARP_TOK * warp + 2 * lane_in_grp;
        const bool full_tile = (tile + 1) * BN <= ctx_min;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float mx = -INFINITY;
                #pragma unroll
                for (int n = 0; n < K_NT; ++n)
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        float& s = s_acc[mt][n][2 * h + c];
                        if (full_tile) s *= p.scale_log2;
                        else s = tok_base + 8 * n + c < ctx_min + 2 * mt + h ? s * p.scale_log2 : -INFINITY;
                        mx = fmaxf(mx, s);
                    }
                // reduce across the lanes sharing a row, then hand the warp's max to the other warps
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
                if (lane_in_grp == 0) reinterpret_cast<float*>(&row_red[16 * mt + lane_grp + 8 * h])[warp] = mx;
            }
        __syncthreads();

        // online softmax per row: block max, rescale O / l, P = exp(S - max) to smem
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = 16 * mt + lane_grp + 8 * h;
                const float4 warp_max = row_red[r];
#if OPT_M_SMEM
                const float old_max = row_m[tile & 1][r];
#else
                const float old_max = row_max[mt][h];
#endif
                const float new_max = fmaxf(fmaxf(old_max, fmaxf(warp_max.x, warp_max.y)),
                                            fmaxf(warp_max.z, warp_max.w));
                const float ref = new_max == -INFINITY ? 0.f : new_max;
                const float rescale = exp2f(old_max - ref);
#if OPT_M_SMEM
                if (warp == 0 && lane_in_grp == 0) row_m[(tile + 1) & 1][r] = new_max;
#else
                row_max[mt][h] = new_max;
#endif
                float p_sum = 0.f;
                #pragma unroll
                for (int n = 0; n < K_NT; ++n) {
                    const uint32_t p_pair = pack_bf16(exp2f(s_acc[mt][n][2 * h] - ref),
                                                      exp2f(s_acc[mt][n][2 * h + 1] - ref));
                    p_sum += bf16x2_sum(p_pair);
                    reinterpret_cast<uint32_t*>(&p_tile[r][(K_NT * warp + n) ^ p_swz(r)])[lane_in_grp] = p_pair;
                }
#if OPT_L_SMEM
                // fold the row's partial sum over the 4 lanes, then into the warp's slot
                p_sum += __shfl_xor_sync(0xffffffff, p_sum, 1);
                p_sum += __shfl_xor_sync(0xffffffff, p_sum, 2);
                if (lane_in_grp == 0) {
                    float& l = reinterpret_cast<float*>(&row_l[r])[warp];
                    l = l * rescale + p_sum;
                }
#else
                row_sum[mt][h] = row_sum[mt][h] * rescale + p_sum;
#endif
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc_o[mt][nt][2 * h] *= rescale; acc_o[mt][nt][2 * h + 1] *= rescale;
                }
            }
        __syncthreads();

        // loop over the tile's tokens in mma steps: O += P V on the warp's head-dim slice
        #pragma unroll
        for (int ks = 0; ks < BN / 16; ++ks) {
            // V B fragments: tokens 16 ks + {2t, 2t+1 | 2t+8, 2t+9}, head dim 32 warp + 4 lane_grp + nt (nt = n-tile)
            uint32_t v_bytes[4], v_s[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tok = 16 * ks + 2 * lane_in_grp + (i & 1) + 8 * (i >> 1);
                v_bytes[i] = reinterpret_cast<const uint16_t*>(&v_ring[stage][tok][warp ^ ((tok >> 1) & 3)])[lane_grp];
                v_s[i] = reinterpret_cast<const uint8_t*>(&v_sc_ring[stage][tok])[2 * warp + (lane_grp >> 2)];
            }
            const uint32_t v_s01 = (e4m3_bf16x2(v_s[0]) & 0xFFFF) | (e4m3_bf16x2(v_s[1]) << 16);
            const uint32_t v_s23 = (e4m3_bf16x2(v_s[2]) & 0xFFFF) | (e4m3_bf16x2(v_s[3]) << 16);
            uint32_t v_frag[4][2];
            // dequantize the warp's 4 V fragments once
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int shift = 4 * nt;
                v_frag[nt][0] = hmul2(lut[(v_bytes[0] >> shift) & 0xF] | (lut[(v_bytes[1] >> shift) & 0xF] << 16), v_s01);
                v_frag[nt][1] = hmul2(lut[(v_bytes[2] >> shift) & 0xF] | (lut[(v_bytes[3] >> shift) & 0xF] << 16), v_s23);
            }
            // loop over the P m-tiles
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint32_t p_frag[4];
#if OPT_SCALARS
                ldmatrix_x4_addr(p_frag, (p_lane_addr + mt * 16 * BN * 2) ^ (ks << 5));
#else
                ldmatrix_x4(p_frag, &p_tile[16 * mt + (lane & 15)][(2 * ks + (lane >> 4)) ^ p_swz(lane & 15)]);
#endif
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) mma_bf16(acc_o[mt][nt], p_frag, v_frag[nt][0], v_frag[nt][1]);
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");     // a block with no KV tiles still has the prologue copy

#if OPT_L_SMEM
    float4* const row_total = row_l;
#else
    // finish the row sums: across the lanes sharing a row, then across the warps through smem
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float sum = row_sum[mt][h];
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            if (lane_in_grp == 0) reinterpret_cast<float*>(&row_red[16 * mt + lane_grp + 8 * h])[warp] = sum;
        }
    float4* const row_total = row_red;
#endif
    __syncthreads();

    // normalize and store: the lane holds head dims 32 warp + 8 lane_in_grp .. + 7 of each of its rows
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int q_row = row_base + 2 * mt + h;
            if (q_row >= p.num_rows) continue;
            const float4 warp_sum = row_total[16 * mt + lane_grp + 8 * h];
            const float total = warp_sum.x + warp_sum.y + warp_sum.z + warp_sum.w;
            const float inv = total > 0.f ? 1.f / total : 0.f;
            float (&o)[4][4] = acc_o[mt];
            const uint4 out = make_uint4(pack_bf16(o[0][2 * h] * inv, o[1][2 * h] * inv),
                                         pack_bf16(o[2][2 * h] * inv, o[3][2 * h] * inv),
                                         pack_bf16(o[0][2 * h + 1] * inv, o[1][2 * h + 1] * inv),
                                         pack_bf16(o[2][2 * h + 1] * inv, o[3][2 * h + 1] * inv));
            *reinterpret_cast<uint4*>(p.o + (size_t)q_row * p.o_stride_row + (kv_head * GQA + lane_grp) * p.o_stride_head
                                      + WARP_D * warp + 8 * lane_in_grp) = out;
        }
}

// prefill: every Q_ROWS consecutive rows must be consecutive tokens of one seq (checked by the caller)
torch::Tensor paged_attn_prefill(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
                                 torch::Tensor block_tables, torch::Tensor q_seq, torch::Tensor q_ctx, double scale,
                                 torch::Tensor k_scale, torch::Tensor v_scale) {
    const int num_rows = q.size(0), num_heads = q.size(1), num_kv_heads = k_cache.size(2);
    TORCH_CHECK(q.size(2) == HEAD_DIM && num_heads / num_kv_heads == GQA, "head_dim 128, GQA 8");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.stride(2) == 1 && q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0,
                "q: bf16, unit-stride head_dim, 16-byte aligned rows");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous() && k_scale.is_contiguous() && v_scale.is_contiguous()
                && k_scale.element_size() == 1, "contiguous cache, e4m3 scales as uint8");
    TORCH_CHECK(block_tables.scalar_type() == torch::kInt32 && q_seq.scalar_type() == torch::kInt32 &&
                q_ctx.scalar_type() == torch::kInt32, "int32 tables");
    auto o = torch::empty_like(q);
    AttnParams p{reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), k_cache.data_ptr<uint8_t>(),
                 v_cache.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(k_scale.data_ptr()),
                 reinterpret_cast<const uint8_t*>(v_scale.data_ptr()), block_tables.data_ptr<int>(),
                 q_seq.data_ptr<int>(), q_ctx.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(o.data_ptr()),
                 (int)q.stride(0), (int)q.stride(1), (int)o.stride(0), (int)o.stride(1), (int)block_tables.stride(0),
                 (float)(scale * 1.4426950408889634), num_kv_heads, (int)k_cache.size(1), num_rows};
    const dim3 grid((num_rows + Q_ROWS - 1) / Q_ROWS, num_kv_heads);
    attn_prefill_kernel<<<grid, WARPS * 32, 0, at::cuda::getCurrentCUDAStream()>>>(p);
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("paged_attn_prefill", &paged_attn_prefill); }
