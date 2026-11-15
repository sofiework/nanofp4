// fp4 operands (NVFP4 weight / fp4 KV, e4m3 per-16 scales) loaded from global STRAIGHT INTO REGISTERS and decoded
// into the mma.sync m16n8k16 fragment in place: no dequantised tile is ever written to shared memory. Shared memory
// holds only the 16-entry LUT (u32 per entry, 16 banks, conflict-free) and operands that need no dequant (x tiles,
// the end-of-block warp merge, the GEMM epilogue), all laid out bank-conflict-free.
//
// The contraction (k) order inside each mma is permuted so a lane's nibbles are whole, contiguous bytes; the bf16
// operand on the other side (x / Q) is read in the same permuted order (a dot product doesn't care):
//   lane (g = lane / 4, t = lane % 4) owns a contiguous run of bytes of one fp4 row; mma j takes bytes 2j, 2j + 1:
//   logical k {2t, 2t+1} <- byte 2j (real k +4j, +4j+1), logical k {2t+8, 2t+9} <- byte 2j+1 (real k +4j+2, +4j+3)
//
//   gemm_prefill : y[M, N] = x[M, K] W[N, K]^T, M > 1. W is the mma A operand (16 weight rows per warp), decoded
//                  from global into A fragments; 8 warps split N, so no two warps decode the same weight. x tiles
//                  go cp.async -> smem (XOR swizzle) -> LDS.128 B fragments, shared by all warps. Block tile
//                  128 tokens x 128 features, BK 64, 3 stages; each decoded A fragment feeds 16 token tiles.
//   attn         : paged attention, fp4 KV. Block = ROWS query rows x 8 GQA heads (one m16 tile); its 4 warps split
//                  the KV token range (each warp its own tokens, own online softmax), so each KV element is decoded
//                  by exactly one warp; warps merge (O, m, l) through smem at the end. K is the B operand of S = QK^T
//                  (head dim permuted as above, Q read to match); V is the B operand of O = PV with the head dim
//                  permuted so a lane's d values are contiguous bytes (d = 16 * col + n_tile, undone at the store).
//                  ROWS 2, 1 split: prefill.  ROWS 1, gridDim.z splits + merge kernel: split-KV decode.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

// ---------------------------------------------------------------- common
__device__ __forceinline__ float e2m1(int c) {
    const float m[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (c & 8) ? -m[c & 7] : m[c & 7];
}

__device__ __forceinline__ void init_lut(uint32_t* lut) {
    if (threadIdx.x < 16) lut[threadIdx.x] = __bfloat16_as_ushort(__float2bfloat16(e2m1(threadIdx.x)));
}

__device__ __forceinline__ uint32_t e4m3_bf16x2(uint32_t b) {         // e4m3 is exact in bf16
    __nv_fp8_e4m3 f; f.__x = (__nv_fp8_storage_t)(b & 0xFF);
    uint32_t u = __bfloat16_as_ushort(__float2bfloat16(float(f)));
    return u | (u << 16);
}

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

// one byte (two nibbles, k even / odd) -> bf16x2, times the bf16x2 scale
__device__ __forceinline__ uint32_t dec(const uint32_t* lut, uint32_t byte, uint32_t s2) {
    return hmul2(lut[byte & 0xF] | (lut[(byte >> 4) & 0xF] << 16), s2);
}

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 ld_stream128(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 ld_stream64(const void* p) {
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}

// ---------------------------------------------------------------- prefill GEMM
constexpr int GB_M = 128, GB_N = 128, GB_K = 64, G_WARPS = 8, G_STAGES = 3;
constexpr int G_STAGE_BYTES = GB_M * GB_K * 2;                       // 16 KB of bf16 x per stage
constexpr int G_LDY = GB_N + 8;                                      // epilogue row stride (bf16), conflict-free

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(gmem), "r"(valid ? 16 : 0));
}

__global__ void __launch_bounds__(G_WARPS * 32, 2)
gemm_prefill_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                    const float* __restrict__ wg, __nv_bfloat16* __restrict__ y, int M, int N, int K) {
    extern __shared__ __align__(16) uint8_t smem[];                  // G_STAGES x [128 tok][128 B], swizzled
    __shared__ uint32_t lut[16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    init_lut(lut);
    const int m0 = blockIdx.x * GB_M, nb = blockIdx.y * GB_N, n0 = nb + warp * 16;
    const int KB = K / 2, KG = K / 16, nk = K / GB_K;

    // x tile [128 tok][64 k]: 16-B piece p of row r lands in slot p ^ (r & 7)
    auto load_x = [&](int stage, int c) {
#pragma unroll
        for (int i = 0; i < GB_M * 8 / (G_WARPS * 32); ++i) {
            const int idx = tid + i * G_WARPS * 32, r = idx >> 3, p = idx & 7;
            const bool ok = m0 + r < M;
            const __nv_bfloat16* src = x + (size_t)(ok ? m0 + r : 0) * K + c * GB_K + p * 8;
            cp_async16(smem + stage * G_STAGE_BYTES + r * 128 + ((p ^ (r & 7)) << 4), src, ok);
        }
    };
#pragma unroll
    for (int s = 0; s < G_STAGES - 1; ++s) {
        if (s < nk) load_x(s, s);
        asm volatile("cp.async.commit_group;");
    }

    // this lane's weight bytes: rows n0 + g and n0 + g + 8, bytes 8t .. 8t + 7 of each 32-byte (64 k) chunk
    const uint8_t* w0 = w + (size_t)(n0 + g) * KB + 8 * t;
    const uint8_t* w1 = w0 + (size_t)8 * KB;
    const uint8_t* s0p = ws + (size_t)(n0 + g) * KG + t;                // lane's 16 k = one scale group
    const uint8_t* s1p = s0p + (size_t)8 * KG;
    uint2 wa = ld_stream64(w0), wb = ld_stream64(w1);
    uint32_t sa = s0p[0], sb = s1p[0];

    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
    __syncthreads();                                                 // lut

    for (int c = 0; c < nk; ++c) {
        asm volatile("cp.async.wait_group %0;" :: "n"(G_STAGES - 2));
        __syncthreads();
        if (c + G_STAGES - 1 < nk) load_x((c + G_STAGES - 1) % G_STAGES, c + G_STAGES - 1);
        asm volatile("cp.async.commit_group;");
        uint2 na = wa, nbw = wb;
        uint32_t nsa = sa, nsb = sb;
        if (c + 1 < nk) {                                            // register prefetch of the next weight chunk
            na = ld_stream64(w0 + (c + 1) * 32); nbw = ld_stream64(w1 + (c + 1) * 32);
            nsa = s0p[(c + 1) * 4]; nsb = s1p[(c + 1) * 4];
        }
        const uint8_t* xs = smem + (c % G_STAGES) * G_STAGE_BYTES;
        const uint32_t sc0 = e4m3_bf16x2(sa), sc1 = e4m3_bf16x2(sb);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t ra = h ? wa.y : wa.x, rb = h ? wb.y : wb.x;  // bytes 4h .. 4h + 3 = mmas 2h, 2h + 1
            const uint32_t A0[4] = {dec(lut, ra & 0xFF, sc0), dec(lut, rb & 0xFF, sc1),
                                    dec(lut, (ra >> 8) & 0xFF, sc0), dec(lut, (rb >> 8) & 0xFF, sc1)};
            const uint32_t A1[4] = {dec(lut, (ra >> 16) & 0xFF, sc0), dec(lut, (rb >> 16) & 0xFF, sc1),
                                    dec(lut, ra >> 24, sc0), dec(lut, rb >> 24, sc1)};
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                // token nt * 8 + g, piece 2t + h = real k 16t + 8h .. + 7 (mma 2h: .x .y, mma 2h + 1: .z .w)
                const uint4 xb = *reinterpret_cast<const uint4*>(xs + (nt * 8 + g) * 128 + (((2 * t + h) ^ g) << 4));
                mma_bf16(acc[nt], A0, xb.x, xb.y);
                mma_bf16(acc[nt], A1, xb.z, xb.w);
            }
        }
        wa = na; wb = nbw; sa = nsa; sb = nsb;
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    // epilogue: D[feature][token] -> smem [token][feature] (stride 136) -> coalesced 16-B stores
    __nv_bfloat16* ys = reinterpret_cast<__nv_bfloat16*>(smem);
    const float gs0 = wg[n0 + g], gs1 = wg[n0 + g + 8];
    const int f = warp * 16 + g;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int tok = nt * 8 + 2 * t;
        ys[tok * G_LDY + f] = __float2bfloat16(acc[nt][0] * gs0);
        ys[(tok + 1) * G_LDY + f] = __float2bfloat16(acc[nt][1] * gs0);
        ys[tok * G_LDY + f + 8] = __float2bfloat16(acc[nt][2] * gs1);
        ys[(tok + 1) * G_LDY + f + 8] = __float2bfloat16(acc[nt][3] * gs1);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < GB_M * 16 / (G_WARPS * 32); ++i) {
        const int idx = tid + i * G_WARPS * 32, r = idx >> 4, cc = idx & 15;
        if (m0 + r < M)
            *reinterpret_cast<uint4*>(y + (size_t)(m0 + r) * N + nb + cc * 8) =
                *reinterpret_cast<const uint4*>(ys + r * G_LDY + cc * 8);
    }
}

// ---------------------------------------------------------------- attention
constexpr int D = 128, GQA = 8, A_WARPS = 4, LDO = 136;              // LDO: warp-merge row stride (fp32)

struct AttnParams {
    const __nv_bfloat16* q; const uint8_t* k; const uint8_t* v; const uint8_t* ks; const uint8_t* vs;
    const int* bt; const int* q_seq; const int* q_ctx;
    __nv_bfloat16* o; float* o_part; float2* ml;                     // o_part [splits, nq, H, D], ml [splits, nq, H]
    int sqn, sqh, son, soh, sbt;
    float scale_log2;                                                // softmax scale * log2(e)
    int kvh, block, nq, H, splits;
};

template <int ROWS>
__global__ void __launch_bounds__(A_WARPS * 32) attn_kernel(AttnParams p) {
    __shared__ uint32_t lut[16];
    __shared__ float sm_m[A_WARPS][16], sm_l[A_WARPS][16], row_w[A_WARPS][16], row_inv[16];
    __shared__ __align__(16) float sm_o[A_WARPS][16][LDO];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    init_lut(lut);

    // longest rows first (causal prefill): reverse block order
    const int row0 = (gridDim.x - 1 - blockIdx.x) * ROWS, kvh_i = blockIdx.y, split = blockIdx.z;
    const bool valid1 = ROWS == 2 && row0 + 1 < p.nq;                // m16 rows 8..15 = second query row
    const int seq = p.q_seq[row0];
    const int ctx0 = p.q_ctx[row0], ctx1 = valid1 ? p.q_ctx[row0 + 1] : 0;
    const int row_max = max(ctx0, ctx1);
    int t_begin = 0, t_end = row_max;
    if (p.splits > 1) {
        const int chunk = (row_max + p.splits - 1) / p.splits;
        t_begin = min(row_max, split * chunk);
        t_end = min(row_max, t_begin + chunk);
    }
    const int steps = (t_end - t_begin + 15) / 16;
    const int s_begin = warp * steps / A_WARPS, s_end = (warp + 1) * steps / A_WARPS;
    const int head = kvh_i * GQA + g;
    const int* bt = p.bt + (size_t)seq * p.sbt;

    // Q A fragments: row g / g + 8, real d 32t .. 32t + 31 (u32 i = d 32t + 2i, + 1)
    uint32_t qa[16], qb[16];
    {
        const uint4* q0 = reinterpret_cast<const uint4*>(p.q + (size_t)row0 * p.sqn + head * p.sqh + 32 * t);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 v = q0[i];
            qa[4 * i] = v.x; qa[4 * i + 1] = v.y; qa[4 * i + 2] = v.z; qa[4 * i + 3] = v.w;
        }
        if (valid1) {
            const uint4* q1 = reinterpret_cast<const uint4*>(p.q + (size_t)(row0 + 1) * p.sqn + head * p.sqh + 32 * t);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 v = q1[i];
                qb[4 * i] = v.x; qb[4 * i + 1] = v.y; qb[4 * i + 2] = v.z; qb[4 * i + 3] = v.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) qb[i] = 0u;
        }
    }
    __syncthreads();                                                 // lut

    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;        // l: this lane's partial row sums
    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;

    auto kv_row = [&](int tok) -> size_t {
        const int phys = bt[tok / p.block];
        return ((size_t)phys * p.block + tok % p.block) * p.kvh + kvh_i;
    };

    for (int s = s_begin; s < s_end; ++s) {
        const int tok0 = t_begin + s * 16;
        // K: tokens tok0 + 8 nt + g, this lane's 16 bytes (d 32t .. 32t + 31) + its 2 scale groups
        uint4 kb[2]; uint32_t ksc[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int tok = tok0 + 8 * nt + g;
            if (tok < t_end) {
                const size_t r = kv_row(tok);
                kb[nt] = ld_stream128(p.k + r * (D / 2) + 16 * t);
                ksc[nt] = *reinterpret_cast<const uint16_t*>(p.ks + r * (D / 16) + 2 * t);
            } else {
                kb[nt] = make_uint4(0, 0, 0, 0); ksc[nt] = 0;
            }
        }
        // V: tokens tok0 + {2t, 2t+1, 2t+8, 2t+9}, bytes 8g .. 8g + 7 (d 16g .. 16g + 15) + that scale group
        uint2 vb[4]; uint32_t vsc[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = tok0 + 2 * t + (i & 1) + 8 * (i >> 1);
            if (tok < t_end) {
                const size_t r = kv_row(tok);
                vb[i] = ld_stream64(p.v + r * (D / 2) + 8 * g);
                vsc[i] = p.vs[r * (D / 16) + g];
            } else {
                vb[i] = make_uint2(0, 0); vsc[i] = 0;
            }
        }

        // S = Q K^T, 2 n8 token tiles
        float sacc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t kr[4] = {kb[nt].x, kb[nt].y, kb[nt].z, kb[nt].w};
            const uint32_t s2[2] = {e4m3_bf16x2(ksc[nt]), e4m3_bf16x2(ksc[nt] >> 8)};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t a[4] = {qa[2 * j], qb[2 * j], qa[2 * j + 1], qb[2 * j + 1]};
                const uint32_t b16 = kr[j >> 1] >> (16 * (j & 1));      // bytes 2j, 2j + 1
                mma_bf16(sacc[nt], a, dec(lut, b16 & 0xFF, s2[j >> 2]), dec(lut, (b16 >> 8) & 0xFF, s2[j >> 2]));
            }
        }

        // causal / range mask, online softmax (log2 domain)
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int tok = tok0 + 8 * nt + 2 * t + c;
                const bool in = tok < t_end;
                sacc[nt][c] = in && tok < ctx0 ? sacc[nt][c] * p.scale_log2 : -INFINITY;
                sacc[nt][2 + c] = in && tok < ctx1 ? sacc[nt][2 + c] * p.scale_log2 : -INFINITY;
                mx0 = fmaxf(mx0, sacc[nt][c]); mx1 = fmaxf(mx1, sacc[nt][2 + c]);
            }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffff, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffff, mx1, 2));
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float mu0 = mn0 == -INFINITY ? 0.f : mn0, mu1 = mn1 == -INFINITY ? 0.f : mn1;
        const float al0 = exp2f(m0 - mu0), al1 = exp2f(m1 - mu1);
        m0 = mn0; m1 = mn1;
        uint32_t pa[4];                                              // P as the A fragment (rows g / g + 8)
        float ps0 = 0.f, ps1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t p0 = pack_bf16(exp2f(sacc[nt][0] - mu0), exp2f(sacc[nt][1] - mu0));
            const uint32_t p1 = pack_bf16(exp2f(sacc[nt][2] - mu1), exp2f(sacc[nt][3] - mu1));
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p0));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p1));
            ps0 += f0.x + f0.y; ps1 += f1.x + f1.y;                  // row sums of the rounded P
            pa[2 * nt] = p0; pa[2 * nt + 1] = p1;                    // {a0, a1} tokens 2t.., {a2, a3} 2t + 8..
        }
        l0 = l0 * al0 + ps0; l1 = l1 * al1 + ps1;

        // O = O * alpha + P V, 16 n8 d tiles; tile nt col g = d 16g + nt
        const uint32_t vs01 = (e4m3_bf16x2(vsc[0]) & 0xFFFF) | (e4m3_bf16x2(vsc[1]) << 16);
        const uint32_t vs23 = (e4m3_bf16x2(vsc[2]) & 0xFFFF) | (e4m3_bf16x2(vsc[3]) << 16);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int sh = 4 * (nt & 7);
            const uint32_t c0 = ((nt < 8 ? vb[0].x : vb[0].y) >> sh) & 0xF, c1 = ((nt < 8 ? vb[1].x : vb[1].y) >> sh) & 0xF;
            const uint32_t c2 = ((nt < 8 ? vb[2].x : vb[2].y) >> sh) & 0xF, c3 = ((nt < 8 ? vb[3].x : vb[3].y) >> sh) & 0xF;
            o[nt][0] *= al0; o[nt][1] *= al0; o[nt][2] *= al1; o[nt][3] *= al1;
            const uint32_t a[4] = {pa[0], pa[1], pa[2], pa[3]};
            mma_bf16(o[nt], a, hmul2(lut[c0] | (lut[c1] << 16), vs01), hmul2(lut[c2] | (lut[c3] << 16), vs23));
        }
    }

    // warp merge: (m, l, O) of the 4 warps -> one; O kept in the logical (n_tile, col) order, stride 136
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    if (t == 0) { sm_m[warp][g] = m0; sm_m[warp][g + 8] = m1; sm_l[warp][g] = l0; sm_l[warp][g + 8] = l1; }
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        *reinterpret_cast<float2*>(&sm_o[warp][g][nt * 8 + 2 * t]) = make_float2(o[nt][0], o[nt][1]);
        *reinterpret_cast<float2*>(&sm_o[warp][g + 8][nt * 8 + 2 * t]) = make_float2(o[nt][2], o[nt][3]);
    }
    __syncthreads();
    if (tid < 16) {
        float mx = -INFINITY;
#pragma unroll
        for (int w = 0; w < A_WARPS; ++w) mx = fmaxf(mx, sm_m[w][tid]);
        const float mu = mx == -INFINITY ? 0.f : mx;
        float l = 0.f;
#pragma unroll
        for (int w = 0; w < A_WARPS; ++w) { row_w[w][tid] = exp2f(sm_m[w][tid] - mu); l += row_w[w][tid] * sm_l[w][tid]; }
        row_inv[tid] = l;
        if (p.splits > 1) {
            const int r = tid, qi = row0 + r / 8;
            if (r < 8 || valid1)
                p.ml[((size_t)split * p.nq + qi) * p.H + kvh_i * GQA + r % 8] = make_float2(mx, l);
        }
    }
    __syncthreads();
    for (int e = tid; e < 16 * D; e += A_WARPS * 32) {
        const int r = e / D, li = e % D;                             // logical index, consecutive -> no conflict
        if (r >= 8 && !valid1) continue;
        float acc = 0.f;
#pragma unroll
        for (int w = 0; w < A_WARPS; ++w) acc += row_w[w][r] * sm_o[w][r][li];
        const int d = 16 * (li % 8) + li / 8, qi = row0 + r / 8, hd = kvh_i * GQA + r % 8;
        if (p.splits > 1)
            p.o_part[(((size_t)split * p.nq + qi) * p.H + hd) * D + d] = acc;
        else
            p.o[(size_t)qi * p.son + hd * p.soh + d] = __float2bfloat16(acc / row_inv[r]);
    }
}

// split-KV merge: one block per (row, head), one thread per d
__global__ void merge_kernel(AttnParams p) {
    const int idx = blockIdx.x, qi = idx / p.H, hd = idx % p.H, d = threadIdx.x;
    float mx = -INFINITY;
    for (int s = 0; s < p.splits; ++s) mx = fmaxf(mx, p.ml[(size_t)s * p.nq * p.H + idx].x);
    float l = 0.f, acc = 0.f;
    for (int s = 0; s < p.splits; ++s) {
        const float2 ml = p.ml[(size_t)s * p.nq * p.H + idx];
        if (ml.y > 0.f) {
            const float w = exp2f(ml.x - mx);
            l += w * ml.y;
            acc += w * p.o_part[((size_t)s * p.nq * p.H + idx) * D + d];
        }
    }
    p.o[(size_t)qi * p.son + hd * p.soh + d] = __float2bfloat16(acc / l);
}

// ---------------------------------------------------------------- bindings
torch::Tensor gemm_prefill(torch::Tensor x, torch::Tensor w, torch::Tensor ws, torch::Tensor wg) {
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2, "x: contiguous bf16 [M, K]");
    TORCH_CHECK(w.scalar_type() == torch::kUInt8 && ws.scalar_type() == torch::kUInt8 && w.is_contiguous() &&
                ws.is_contiguous() && wg.scalar_type() == torch::kFloat32 && wg.is_contiguous(), "w / ws u8, wg fp32");
    const int M = x.size(0), K = x.size(1), N = w.size(0);
    TORCH_CHECK(w.size(1) * 2 == K && ws.size(1) == K / 16 && N % GB_N == 0 && K % GB_K == 0, "shape");
    auto y = torch::empty({M, N}, x.options());
    static bool attr = false;
    const int smem = G_STAGES * G_STAGE_BYTES;
    if (!attr) {
        cudaFuncSetAttribute(gemm_prefill_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    gemm_prefill_kernel<<<dim3((M + GB_M - 1) / GB_M, N / GB_N), G_WARPS * 32, smem,
                          at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w.data_ptr<uint8_t>(), ws.data_ptr<uint8_t>(),
        wg.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), M, N, K);
    return y;
}

torch::Tensor paged_attn(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor block_tables,
                         torch::Tensor q_seq, torch::Tensor q_ctx, double scale, torch::Tensor k_scale,
                         torch::Tensor v_scale, int64_t rows, int64_t splits) {
    const int Nq = q.size(0), H = q.size(1), KVH = k_cache.size(2);
    TORCH_CHECK(q.size(2) == D && H / KVH == GQA, "head_dim 128, GQA 8");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.stride(2) == 1, "q: bf16, unit-stride head_dim");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous() && k_scale.is_contiguous() && v_scale.is_contiguous(),
                "contiguous cache");
    TORCH_CHECK(block_tables.scalar_type() == torch::kInt32 && q_seq.scalar_type() == torch::kInt32 &&
                q_ctx.scalar_type() == torch::kInt32, "int32 tables");
    TORCH_CHECK((rows == 1 || rows == 2) && (rows == 1 || splits == 1), "rows 2 (prefill, no split) or 1");
    auto o = torch::empty_like(q);
    torch::Tensor o_part, ml;
    if (splits > 1) {
        o_part = torch::empty({splits, Nq, H, D}, q.options().dtype(torch::kFloat32));
        ml = torch::empty({splits, Nq, H, 2}, q.options().dtype(torch::kFloat32));
    }
    AttnParams p{reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), k_cache.data_ptr<uint8_t>(),
                 v_cache.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(k_scale.data_ptr()),
                 reinterpret_cast<const uint8_t*>(v_scale.data_ptr()), block_tables.data_ptr<int>(),
                 q_seq.data_ptr<int>(), q_ctx.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(o.data_ptr()),
                 splits > 1 ? o_part.data_ptr<float>() : nullptr,
                 splits > 1 ? reinterpret_cast<float2*>(ml.data_ptr<float>()) : nullptr,
                 (int)q.stride(0), (int)q.stride(1), (int)o.stride(0), (int)o.stride(1), (int)block_tables.stride(0),
                 (float)(scale * 1.4426950408889634), KVH, (int)k_cache.size(1), Nq, H, (int)splits};
    auto stream = at::cuda::getCurrentCUDAStream();
    const dim3 grid((Nq + rows - 1) / rows, KVH, splits);
    if (rows == 2) attn_kernel<2><<<grid, A_WARPS * 32, 0, stream>>>(p);
    else attn_kernel<1><<<grid, A_WARPS * 32, 0, stream>>>(p);
    if (splits > 1) merge_kernel<<<Nq * H, D, 0, stream>>>(p);
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm_prefill", &gemm_prefill);
    m.def("paged_attn", &paged_attn);
}
