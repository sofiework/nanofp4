// Paged attention over an fp4 KV cache (E2M1 + e4m3 per-16 scales), Qwen3-32B: GQA 8, head_dim 128, bf16 mma.
//
// prefill (rows > 1): block = 16 query positions x 8 GQA heads of one seq = 128 rows, one kv head, 8 warps x 16 rows
//   (tiles aligned to 16 absolute positions, so a chunked-prefill chunk may start with a partial tile).
//   Each KV tile of 64 tokens is loaded cooperatively (raw fp4 global -> registers, one tile ahead), dequantized ONCE
//   per block (smem LUT) into a double-buffered bf16 smem tile, and read by every warp through ldmatrix; Q tile on
//   smem. Each warp: S = its 16 rows x the whole tile, online softmax on its own rows, O += P V, all on registers.
// decode (rows == 1): split-KV, block = (kv head, split, row), 8 warps. Each warp walks its own 16-token tiles: K / V
//   loaded straight into registers in mma-fragment order, dequantized there, S / softmax / O on its registers. Warps
//   merge (m, l, O) through smem; the last block of each (row, kv head) merges the splits from global.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "fp4_common.cuh"

constexpr int HEAD_DIM = 128, GQA = 8, KV_ROW = HEAD_DIM / 2, SC_ROW = HEAD_DIM / 16;

struct AttnParams {
    const __nv_bfloat16* q; const uint8_t* k_cache; const uint8_t* v_cache; const uint8_t* k_scale;
    const uint8_t* v_scale; const int* block_tables; const int* q_seq; const int* q_ctx; const int* tile_row0;
    const int* tile_count; __nv_bfloat16* o; float* o_part; float2* ml_part; int* counters;
    int q_stride_row, q_stride_head, o_stride_row, o_stride_head, bt_stride;
    float scale_log2;
    int num_kv_heads, block_size, num_rows, splits;
};

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ uint32_t ld_stream32(const void* p) {
    uint32_t r; asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p)); return r;
}
__device__ __forceinline__ uint32_t ld_stream16(const void* p) {
    unsigned short r; asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(r) : "l"(p)); return r;
}
__device__ __forceinline__ uint32_t ld_stream8(const void* p) {
    unsigned short r; asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=h"(r) : "l"(p)); return r;
}

// =====================================================================================================================
// prefill
constexpr int P_QP = 16, P_BM = P_QP * GQA, P_BN = 64, P_WARPS = 8, P_THREADS = P_WARPS * 32, P_TILE = P_BN * HEAD_DIM;
constexpr int P_SMEM = 6 * P_TILE * 2;       // K x2, V x2, Q: bf16, 96 KB

// query tiles: a tile starts at the first row of every seq and at every 16th absolute position (q_ctx - 1) of it.
// One block compacts the start rows into tile_row0 (block-wide prefix sum) and writes their count: no host sync.
__global__ void __launch_bounds__(1024) tile_index_kernel(const int* q_seq, const int* q_ctx, int n, int* tile_row0,
                                                          int* tile_count) {
    __shared__ int warp_sum[32];
    __shared__ int carry;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid == 0) carry = 0;
    __syncthreads();
    for (int base = 0; base < n; base += 1024) {
        const int i = base + tid;
        const bool start = i < n && (i == 0 || q_seq[i] != q_seq[i - 1] || (q_ctx[i] - 1) % P_QP == 0);
        const unsigned bits = __ballot_sync(0xffffffff, start);
        if (lane == 0) warp_sum[warp] = __popc(bits);
        __syncthreads();
        if (warp == 0) {
            int v = warp_sum[lane];
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) { const int u = __shfl_up_sync(0xffffffff, v, d); if (lane >= d) v += u; }
            warp_sum[lane] = v;                   // inclusive
        }
        __syncthreads();
        if (start) tile_row0[carry + (warp ? warp_sum[warp - 1] : 0) + __popc(bits & ((1u << lane) - 1))] = i;
        __syncthreads();
        if (tid == 0) carry += warp_sum[31];
        __syncthreads();
    }
    if (tid == 0) *tile_count = carry;
}

// bf16 element offset of 16-byte chunk c of row r in a [rows][128] bf16 tile, chunks XOR-swizzled by row % 8
__device__ __forceinline__ int swz(int r, int c) { return r * HEAD_DIM + ((c ^ (r & 7)) << 3); }

__global__ void __launch_bounds__(P_THREADS, 1) attn_prefill_kernel(const AttnParams p) {
    extern __shared__ __align__(128) __nv_bfloat16 smem[];
    __shared__ uint32_t lut[16];
    __nv_bfloat16* const K_smem = smem;
    __nv_bfloat16* const V_smem = smem + 2 * P_TILE;
    __nv_bfloat16* const Qs = smem + 4 * P_TILE;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, mi = lane >> 3;
    const int num_tiles = *p.tile_count;                 // grid.x is an upper bound
    if ((int)blockIdx.x >= num_tiles) return;
    const int tile = num_tiles - 1 - blockIdx.x, kv_head = blockIdx.y;      // longest tiles first
    const int row0 = p.tile_row0[tile], seq = p.q_seq[row0];
    int nrows = 1, ctx_max = p.q_ctx[row0];
    while (nrows < P_QP && row0 + nrows < p.num_rows && p.q_seq[row0 + nrows] == seq &&
           (p.q_ctx[row0 + nrows] - 1) % P_QP != 0)      // up to the next tile start
        ctx_max = max(ctx_max, p.q_ctx[row0 + nrows++]);
    init_lut(lut);

    // Q tile -> smem: row r = position r / 8, head r % 8
    for (int i = tid; i < P_BM * 16; i += P_THREADS) {
        const int r = i >> 4, c = i & 15, pos = r >> 3;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (pos < nrows)
            v = *reinterpret_cast<const uint4*>(p.q + (size_t)(row0 + pos) * p.q_stride_row +
                                                (size_t)(kv_head * GQA + (r & 7)) * p.q_stride_head + c * 8);
        *reinterpret_cast<uint4*>(Qs + swz(r, c)) = v;
    }
    // this lane's rows: position 2 warp (row g) and 2 warp + 1 (row g + 8), head g
    const int ctx0 = 2 * warp < nrows ? p.q_ctx[row0 + 2 * warp] : 0;
    const int ctx1 = 2 * warp + 1 < nrows ? p.q_ctx[row0 + 2 * warp + 1] : 0;
    const int ctx_lo = min(ctx0, ctx1);
    const __nv_bfloat16* const Qw = Qs + warp * 16 * HEAD_DIM;

    // cooperative KV tile load + dequant: threads 0-127 K, 128-255 V; thread = (token, half head_dim) = 32 raw bytes
    const int which = tid >> 7, tok = tid & 63, half = (tid >> 6) & 1;
    const uint8_t* const cache = which ? p.v_cache : p.k_cache;
    const uint8_t* const scl = which ? p.v_scale : p.k_scale;
    __nv_bfloat16* const kv_smem = which ? V_smem : K_smem;
    const int* const bt = p.block_tables + (size_t)seq * p.bt_stride;
    uint4 r0, r1; uint32_t rs;

    // load KV tile global -> reg
    auto load_tile = [&](int kt) {                
        const int tk = kt * P_BN + tok;
        if (tk < ctx_max) {
            const size_t slot = ((size_t)bt[tk / p.block_size] * p.block_size + tk % p.block_size) * p.num_kv_heads + kv_head;
            const uint8_t* src = cache + slot * KV_ROW + half * 32;
            r0 = ld_stream128(src); r1 = ld_stream128(src + 16);
            rs = ld_stream32(scl + slot * SC_ROW + half * 4);
        } else {
            r0 = r1 = make_uint4(0, 0, 0, 0); rs = 0;
        }
    };
    // reg -> dequant -> bf16 smem tile
    auto dequant_tile = [&](int buf) {           
        __nv_bfloat16* const base = kv_smem + buf * P_TILE;
        const uint32_t w[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {             // word i = 8 elements = one 16 B chunk; scale group i / 2
            const uint32_t s2 = e4m3_bf16x2(rs >> (8 * (i >> 1)));
            *reinterpret_cast<uint4*>(base + swz(tok, half * 8 + i)) =
                make_uint4(dec(lut, w[i], s2), dec(lut, w[i] >> 8, s2), dec(lut, w[i] >> 16, s2), dec(lut, w[i] >> 24, s2));
        }
    };

    const int n_kt = (ctx_max + P_BN - 1) / P_BN;
    float o[16][4];
    #pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    __syncthreads();                              // LUT, Q

    // pipeline prologue: 
    // tile 0 dequantized into smem buffer 0, tile 1 raw fp4 on registers
    load_tile(0);
    dequant_tile(0);
    if (n_kt > 1) load_tile(1);
    __syncthreads();
    
    // loop KV tile
    for (int kt = 0; kt < n_kt; ++kt) {
        // this tile's smem buffer (the other one is being filled with tile kt + 1)
        const __nv_bfloat16* const K_cur_tile = K_smem + (kt & 1) * P_TILE;
        const __nv_bfloat16* const V_cur_tile = V_smem + (kt & 1) * P_TILE;

        // 1. QK mma on this buffer. each warp: S [16, 64] = its Q rows x the K tile
        float s[8][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            uint32_t a[4];
            ldmatrix_x4(a, Qw + swz(lane & 15, 2 * kc + (lane >> 4)));
#pragma unroll
            for (int jp = 0; jp < 4; ++jp) {
                uint32_t b[4];
                ldmatrix_x4(b, K_cur_tile + swz(16 * jp + 8 * (mi >> 1) + (lane & 7), 2 * kc + (mi & 1)));
                mma_bf16(s[2 * jp], a, b[0], b[1]);
                mma_bf16(s[2 * jp + 1], a, b[2], b[3]);
            }
        }
        
        if (kt + 1 < n_kt) {
            // 2. dequant tile kt+1: reg -> the other smem buffer
            dequant_tile((kt + 1) & 1);

            // 3. load tile kt+2: global -> reg
            if (kt + 2 < n_kt) load_tile(kt + 2);
        }

        // 4. softmax. each warp private
        const int kv0 = kt * P_BN;
        float mx0 = m0, mx1 = m1;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                s[j][e] *= p.scale_log2; s[j][2 + e] *= p.scale_log2;
                if (kv0 + P_BN > ctx_lo) {
                    const int tk = kv0 + 8 * j + 2 * t + e;
                    if (tk >= ctx0) s[j][e] = -INFINITY;
                    if (tk >= ctx1) s[j][2 + e] = -INFINITY;
                }
                mx0 = fmaxf(mx0, s[j][e]); mx1 = fmaxf(mx1, s[j][2 + e]);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        const float b0 = mx0 == -INFINITY ? 0.f : mx0, b1 = mx1 == -INFINITY ? 0.f : mx1;
        const float al0 = exp2f(m0 - b0), al1 = exp2f(m1 - b1);
        m0 = mx0; m1 = mx1;
        l0 *= al0; l1 *= al1;
        uint32_t pa[4][4];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float p0 = exp2f(s[j][0] - b0), p1 = exp2f(s[j][1] - b0);
            const float p2 = exp2f(s[j][2] - b1), p3 = exp2f(s[j][3] - b1);
            l0 += p0 + p1; l1 += p2 + p3;
            pa[j >> 1][(j & 1) * 2] = pack_bf16(p0, p1);
            pa[j >> 1][(j & 1) * 2 + 1] = pack_bf16(p2, p3);
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) { o[n][0] *= al0; o[n][1] *= al0; o[n][2] *= al1; o[n][3] *= al1; }
        
        // 5. PV mma on this buffer. each warp: O [16, 128] += P V
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int np = 0; np < 8; ++np) {
                uint32_t b[4];
                ldmatrix_x4_trans(b, V_cur_tile + swz(16 * kk + 8 * (mi & 1) + (lane & 7), 2 * np + (mi >> 1)));
                mma_bf16(o[2 * np], pa[kk], b[0], b[1]);
                mma_bf16(o[2 * np + 1], pa[kk], b[2], b[3]);
            }
        }
        // 6. wait until tile kt+1 is in smem and this buffer is free, then the buffers swap
        __syncthreads();
    }

    // each warp: O / l -> global
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    const int head = kv_head * GQA + g;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int pos = 2 * warp + r;
        if (pos >= nrows) continue;
        const float inv = 1.f / (r ? l1 : l0);
        __nv_bfloat16* out = p.o + (size_t)(row0 + pos) * p.o_stride_row + (size_t)head * p.o_stride_head + 2 * t;
#pragma unroll
        for (int n = 0; n < 16; ++n)
            *reinterpret_cast<__nv_bfloat162*>(out + 8 * n) = __floats2bfloat162_rn(o[n][2 * r] * inv, o[n][2 * r + 1] * inv);
    }
}

// =====================================================================================================================
// decode
constexpr int D_WARPS = 8, D_THREADS = D_WARPS * 32, D_TN = 16;
constexpr int D_SMEM = D_WARPS * GQA * (HEAD_DIM + 2) * 4;    // per-warp O [8, 128] fp32 + (m, l) x 8

__global__ void __launch_bounds__(D_THREADS, 2) attn_decode_kernel(const AttnParams p) {
    extern __shared__ __align__(16) float dsm[];
    float (*const o_sm)[GQA][HEAD_DIM] = reinterpret_cast<float (*)[GQA][HEAD_DIM]>(dsm);
    float2 (*const ml_sm)[GQA] = reinterpret_cast<float2 (*)[GQA]>(dsm + D_WARPS * GQA * HEAD_DIM);
    __shared__ uint32_t lut[16];
    __shared__ int last_sm;
    const int kv_head = blockIdx.x, split = blockIdx.y, row = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    init_lut(lut);
    const int seq = p.q_seq[row], ctx = p.q_ctx[row];
    const int per = ((ctx + p.splits - 1) / p.splits + D_TN - 1) / D_TN * D_TN;
    const int beg = split * per, end = min(ctx, beg + per);
    const int* const bt = p.block_tables + (size_t)seq * p.bt_stride;
    // each warp: q row g (head 8 kv_head + g), d 32 t .. 32 t + 31 -> A fragments of the 8 k-steps
    // (k order permuted so a lane's K bytes are contiguous: logical k 2t, 2t+1 | 2t+8, 2t+9 of step c <- d 32t + 4c ..)
    uint32_t qa[8][2];
    {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(p.q + (size_t)row * p.q_stride_row +
                                                                (size_t)(kv_head * GQA + g) * p.q_stride_head + 32 * t);
#pragma unroll
        for (int c = 0; c < 8; ++c) { qa[c][0] = src[2 * c]; qa[c][1] = src[2 * c + 1]; }
    }
    __syncthreads();                              // LUT

    float o[16][4];          // O rows g (real) / g + 8 (padding); n-tile nt column g <-> d 16 g + nt
#pragma unroll
    for (int n = 0; n < 16; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    float m = -INFINITY, l = 0.f;
    const size_t hs = p.num_kv_heads;
    for (int tb = beg + warp * D_TN; tb < end; tb += D_WARPS * D_TN) {
        // KV tile [16, 128] global -> registers: K rows of tokens tb + 8j + g (bytes 16t.., scales 2t, 2t+1),
        // V rows of tokens tb + {2t, 2t+1, 2t+8, 2t+9} (bytes 8g.., scale g); a 16-token tile never crosses a block
        const size_t slot0 = ((size_t)bt[tb / p.block_size] * p.block_size + tb % p.block_size) * hs + kv_head;
        uint4 kw[2]; uint32_t ksc[2]; uint2 vw[4]; uint32_t vsc[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const size_t sl = slot0 + (8 * j + g) * hs;
            kw[j] = ld_stream128(p.k_cache + sl * KV_ROW + 16 * t);
            ksc[j] = ld_stream16(p.k_scale + sl * SC_ROW + 2 * t);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const size_t sl = slot0 + (2 * t + (u & 1) + 8 * (u >> 1)) * hs;
            vw[u] = ld_stream64(p.v_cache + sl * KV_ROW + 8 * g);
            vsc[u] = ld_stream8(p.v_scale + sl * SC_ROW + g);
        }
        // S [8, 16] = q x K^T, K dequantized on registers
        float s[2][4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
            const uint32_t s0 = e4m3_bf16x2(ksc[j]), s1 = e4m3_bf16x2(ksc[j] >> 8);
            const uint32_t w[4] = {kw[j].x, kw[j].y, kw[j].z, kw[j].w};
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint32_t bytes = w[c >> 1] >> (16 * (c & 1)), sc = c < 4 ? s0 : s1;
                const uint32_t a[4] = {qa[c][0], 0u, qa[c][1], 0u};
                mma_bf16(s[j], a, dec(lut, bytes, sc), dec(lut, bytes >> 8, sc));
            }
        }
        // online softmax, row g
        float mx = m;
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                s[j][e] *= p.scale_log2;
                if (tb + 8 * j + 2 * t + e >= end) s[j][e] = -INFINITY;
                mx = fmaxf(mx, s[j][e]);
            }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1)); mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        const float base = mx == -INFINITY ? 0.f : mx;
        const float al = exp2f(m - base);
        m = mx; l *= al;
        const float p00 = exp2f(s[0][0] - base), p01 = exp2f(s[0][1] - base);
        const float p10 = exp2f(s[1][0] - base), p11 = exp2f(s[1][1] - base);
        l += p00 + p01 + p10 + p11;
        const uint32_t pa[4] = {pack_bf16(p00, p01), 0u, pack_bf16(p10, p11), 0u};
        // O [8, 128] += P V, V B fragments (tokens 2t, 2t+1 | 2t+8, 2t+9 at d 16 g + nt) built on registers
        const uint32_t sv01 = (e4m3_bf16x2(vsc[0]) & 0xFFFF) | (e4m3_bf16x2(vsc[1]) << 16);
        const uint32_t sv23 = (e4m3_bf16x2(vsc[2]) & 0xFFFF) | (e4m3_bf16x2(vsc[3]) << 16);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int sh = 4 * (nt & 7);
            const uint32_t v0 = (nt < 8 ? vw[0].x : vw[0].y) >> sh, v1 = (nt < 8 ? vw[1].x : vw[1].y) >> sh;
            const uint32_t v2 = (nt < 8 ? vw[2].x : vw[2].y) >> sh, v3 = (nt < 8 ? vw[3].x : vw[3].y) >> sh;
            o[nt][0] *= al; o[nt][1] *= al;
            mma_bf16(o[nt], pa, hmul2(lut[v0 & 0xF] | (lut[v1 & 0xF] << 16), sv01),
                     hmul2(lut[v2 & 0xF] | (lut[v3 & 0xF] << 16), sv23));
        }
    }

    // merge the warps' (m, l, O) through smem: row g's O sits at d 32 t + nt and 32 t + 16 + nt
    l += __shfl_xor_sync(0xffffffff, l, 1); l += __shfl_xor_sync(0xffffffff, l, 2);
    if (t == 0) ml_sm[warp][g] = make_float2(m, l);
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) { o_sm[warp][g][32 * t + nt] = o[nt][0]; o_sm[warp][g][32 * t + 16 + nt] = o[nt][1]; }
    __syncthreads();
    const int head0 = kv_head * GQA;
    const size_t grp = (size_t)row * p.num_kv_heads + kv_head;       // (row, kv head)
    if (tid < 128) {                                                  // 8 rows x 16 threads x 8 d
        const int r = tid >> 4, d0 = (tid & 15) * 8;
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < D_WARPS; ++w) M = fmaxf(M, ml_sm[w][r].x);
        float L = 0.f, acc[8] = {};
#pragma unroll
        for (int w = 0; w < D_WARPS; ++w) {
            const float2 ml = ml_sm[w][r];
            const float f = ml.x == -INFINITY ? 0.f : exp2f(ml.x - M);
            L += ml.y * f;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] += o_sm[w][r][d0 + i] * f;
        }
        if (p.splits == 1) {
            __nv_bfloat16* const out = p.o + (size_t)row * p.o_stride_row + (size_t)(head0 + r) * p.o_stride_head + d0;
            const float inv = 1.f / L;
#pragma unroll
            for (int i = 0; i < 8; i += 2)
                *reinterpret_cast<__nv_bfloat162*>(out + i) = __floats2bfloat162_rn(acc[i] * inv, acc[i + 1] * inv);
        } else {                                                      // this split's partial -> global
            float* const part = p.o_part + ((grp * p.splits + split) * GQA + r) * HEAD_DIM + d0;
            __stcg(reinterpret_cast<float4*>(part), make_float4(acc[0], acc[1], acc[2], acc[3]));
            __stcg(reinterpret_cast<float4*>(part + 4), make_float4(acc[4], acc[5], acc[6], acc[7]));
            if ((tid & 15) == 0) __stcg(p.ml_part + (grp * p.splits + split) * GQA + r, make_float2(M, L));
            __threadfence();
        }
    }
    if (p.splits == 1) return;
    __syncthreads();
    if (tid == 0) {                               // the counter only elects the last block
        const int prev = atomicAdd(p.counters + grp, 1);
        last_sm = prev == p.splits - 1;
        if (last_sm) p.counters[grp] = 0;         // re-arm for the next launch / graph replay
    }
    __syncthreads();
    if (!last_sm) return;
    __threadfence();
    // last block: out = sum_s O_s 2^(m_s - M) / sum_s l_s 2^(m_s - M); 256 threads = 8 rows x 32 x 4 d,
    // every load of a batch of 16 splits issued before any is used
    constexpr int DPT = 4, MB = 16;
    const int r = tid >> 5, d0 = (tid & 31) * DPT;
    const float2* const mlp = p.ml_part + grp * p.splits * GQA + r;
    const float* const op = p.o_part + (grp * p.splits * GQA + r) * HEAD_DIM + d0;
    float MM = -INFINITY, LL = 0.f, acc[DPT] = {};
    for (int s0 = 0; s0 < p.splits; s0 += MB) {
        float2 ml[MB]; float4 v[MB];
#pragma unroll
        for (int i = 0; i < MB; ++i) {
            const bool ok = s0 + i < p.splits;
            ml[i] = ok ? __ldcg(mlp + (size_t)(s0 + i) * GQA) : make_float2(-INFINITY, 0.f);
            v[i] = ok ? __ldcg(reinterpret_cast<const float4*>(op + (size_t)(s0 + i) * GQA * HEAD_DIM)) : make_float4(0, 0, 0, 0);
        }
        float bm = MM;
#pragma unroll
        for (int i = 0; i < MB; ++i) bm = fmaxf(bm, ml[i].x);
        const float fo = MM == -INFINITY ? 0.f : exp2f(MM - bm);
        LL *= fo;
#pragma unroll
        for (int k = 0; k < DPT; ++k) acc[k] *= fo;
#pragma unroll
        for (int i = 0; i < MB; ++i) {
            const float f = ml[i].x == -INFINITY ? 0.f : exp2f(ml[i].x - bm);
            LL += ml[i].y * f;
            acc[0] += v[i].x * f; acc[1] += v[i].y * f; acc[2] += v[i].z * f; acc[3] += v[i].w * f;
        }
        MM = bm;
    }
    __nv_bfloat16* const out = p.o + (size_t)row * p.o_stride_row + (size_t)(head0 + r) * p.o_stride_head + d0;
    const float inv = 1.f / LL;
    *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(acc[0] * inv, acc[1] * inv);
    *reinterpret_cast<__nv_bfloat162*>(out + 2) = __floats2bfloat162_rn(acc[2] * inv, acc[3] * inv);
}

// =====================================================================================================================
// rows > 1: prefill (rows of a seq consecutive, causal q_ctx); rows == 1: split-KV decode (one query token per seq)
torch::Tensor paged_attn(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor block_tables,
                         torch::Tensor q_seq, torch::Tensor q_ctx, double scale, torch::Tensor k_scale,
                         torch::Tensor v_scale, int64_t rows, int64_t splits) {
    const int num_rows = q.size(0), num_heads = q.size(1), num_kv_heads = k_cache.size(2);
    TORCH_CHECK(q.size(2) == HEAD_DIM && num_heads / num_kv_heads == GQA, "head_dim 128, GQA 8");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.stride(2) == 1 && q.stride(1) % 8 == 0 && q.stride(0) % 8 == 0,
                "q: bf16, unit-stride head_dim, 16-byte aligned rows");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous() && k_scale.is_contiguous() && v_scale.is_contiguous()
                && k_scale.element_size() == 1, "contiguous cache, e4m3 scales as uint8");
    TORCH_CHECK(block_tables.scalar_type() == torch::kInt32 && q_seq.scalar_type() == torch::kInt32 &&
                q_ctx.scalar_type() == torch::kInt32, "int32 tables");
    TORCH_CHECK(k_cache.size(1) % D_TN == 0 && k_cache.size(1) % P_BN == 0, "block_size: multiple of 64");
    TORCH_CHECK(splits >= 1, "splits >= 1");
    auto o = torch::empty_like(q);
    AttnParams p{};
    p.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()); p.k_cache = k_cache.data_ptr<uint8_t>();
    p.v_cache = v_cache.data_ptr<uint8_t>(); p.k_scale = reinterpret_cast<const uint8_t*>(k_scale.data_ptr());
    p.v_scale = reinterpret_cast<const uint8_t*>(v_scale.data_ptr()); p.block_tables = block_tables.data_ptr<int>();
    p.q_seq = q_seq.data_ptr<int>(); p.q_ctx = q_ctx.data_ptr<int>(); p.o = reinterpret_cast<__nv_bfloat16*>(o.data_ptr());
    p.q_stride_row = q.stride(0); p.q_stride_head = q.stride(1); p.o_stride_row = o.stride(0); p.o_stride_head = o.stride(1);
    p.bt_stride = block_tables.stride(0); p.scale_log2 = (float)(scale * 1.4426950408889634);
    p.num_kv_heads = num_kv_heads; p.block_size = k_cache.size(1); p.num_rows = num_rows;
    auto stream = at::cuda::getCurrentCUDAStream();
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(attn_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, P_SMEM);
        cudaFuncSetAttribute(attn_decode_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, D_SMEM);
        attr = true;
    }
    if (rows > 1) {
        // tiles <= ceil(rows / 16) + one partial tile per seq (block_tables has a row per seq)
        const int max_tiles = (num_rows + P_QP - 1) / P_QP + (int)block_tables.size(0);
        auto tiles = torch::empty({max_tiles + 1}, q_seq.options());
        p.tile_row0 = tiles.data_ptr<int>(); p.tile_count = tiles.data_ptr<int>() + max_tiles; p.splits = 1;
        tile_index_kernel<<<1, 1024, 0, stream>>>(p.q_seq, p.q_ctx, num_rows, tiles.data_ptr<int>(),
                                                  tiles.data_ptr<int>() + max_tiles);
        attn_prefill_kernel<<<dim3(max_tiles, num_kv_heads), P_THREADS, P_SMEM, stream>>>(p);
        return o;
    }
    torch::Tensor o_part, ml_part;
    static torch::Tensor counters;
    p.splits = splits;
    if (splits > 1) {
        const int groups = num_rows * num_kv_heads;
        o_part = torch::empty({groups, splits, GQA, HEAD_DIM}, q.options().dtype(torch::kFloat32));
        ml_part = torch::empty({groups, splits, GQA, 2}, q.options().dtype(torch::kFloat32));
        if (!counters.defined() || counters.numel() < groups || counters.device() != q.device())
            counters = torch::zeros({std::max(groups, 4096)}, q.options().dtype(torch::kInt32));
        p.o_part = o_part.data_ptr<float>(); p.ml_part = reinterpret_cast<float2*>(ml_part.data_ptr<float>());
        p.counters = counters.data_ptr<int>();
    }
    attn_decode_kernel<<<dim3(num_kv_heads, splits, num_rows), D_THREADS, D_SMEM, stream>>>(p);
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("paged_attn", &paged_attn); }
