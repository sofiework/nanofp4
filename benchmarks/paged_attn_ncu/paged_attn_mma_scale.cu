// Paged-KV prefill attention read, fp4 KV + e4m3 per-16 scales, KV kept in registers: each warp loads its
// K / V fragments straight from global, decodes the E2M1 nibbles through a 16-entry smem LUT, and applies the
// scale with an MMA against a diagonal scale matrix -- no dequantised KV is written back to smem.
//   MODE 1 (scale S / P): S += (Q_c Kraw_c^T) diag(sk_c)        O_c += (P diag(sv_c)) Vraw_c
//   MODE 2 (scale KV)   : K_c = diag(sk_c) Kraw_c                V_c^T = Vraw_c^T diag(sv_c), then Q K^T, P V
// c = one 16-wide D chunk (one scale). Within a chunk the d order is permuted so a lane's nibbles come from whole
// bytes; Q is read with the same permutation and O is un-permuted at the store.
// Tile: BN 32, 4 warps, D 128; BM 32 (4 rows x G 8: 2 row tiles x 2 column halves of O) or BM 64 (8 rows:
// 4 row tiles, each warp all of O -- warps split BM only).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

constexpr int D = 128, G = 8, BN = 32, MMA_M = 16, NW = 4, NT = NW * 32;
constexpr int NCH = D / 16, BN_fragments = BN / 8, LDQ = D + 8;   // scale chunks per row

struct Params {
    const __nv_bfloat16* q; const uint8_t* k; const uint8_t* v; const uint8_t* ks; const uint8_t* vs;
    const int* bt; const int* q_seq; const int* q_ctx; __nv_bfloat16* o;
    int stride_qn, stride_qh, stride_on, stride_oh, stride_bt;
    float scale;
    int kvh, block, nq;
};

__device__ __forceinline__ float e2m1_decode(uint32_t code) {
    uint32_t exp = (code >> 1) & 3;
    uint32_t mantissa = code & 1;
    float mag = exp == 0 ? 0.5f * mantissa : (float)(1 << exp) * 0.5f * (1.0f + 0.5f * mantissa);
    return code & 8 ? -mag : mag; // sign bit
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(uint32_t*)&v;
}

// two nibbles -> bf16x2 through the LUT (raw E2M1 values, exact in bf16)
__device__ __forceinline__ uint32_t dec2(const uint32_t* lut, uint32_t lo, uint32_t hi) {
    return lut[lo & 0xF] | (lut[hi & 0xF] << 16);
}

// e4m3 scale (byte `b` of `word`) -> bf16 bits
__device__ __forceinline__ uint32_t scale_bits(uint32_t word, int b) {
    float s = __half2float(__half(__nv_cvt_fp8_to_halfraw((word >> (8 * b)) & 0xFF, __NV_E4M3)));
    return __bfloat16_as_ushort(__float2bfloat16(s));
}

// one bf16x2 register of a diagonal-matrix fragment: lane (g, t) holds k-slots 2t, 2t+1 of row / col g
__device__ __forceinline__ uint32_t diag2(uint32_t sbits, int g, int t) {
    return g == 2 * t ? sbits : g == 2 * t + 1 ? sbits << 16 : 0u;
}

// D[16x8] += A[16x16] * B[16x8], bf16 in, fp32 acc
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int64_t kv_row(const Params& p, const int* bt, int h, int tok) {
    return ((int64_t)bt[tok / p.block] * p.block + tok % p.block) * p.kvh + h;
}

// byte g of chunk (2 * pair + odd) out of a 16-byte load of that chunk pair
__device__ __forceinline__ uint32_t byte_g(const uint4& r, bool odd, bool hiw, int sh) {
    return (odd ? (hiw ? r.w : r.z) : (hiw ? r.y : r.x)) >> sh;
}

template <int MODE, int ROWS>
__global__ void __launch_bounds__(NT) paged_attn_mma_kernel(Params p) {
    constexpr int BM = ROWS * G, MT = BM / MMA_M, WM = NW / MT, COLS = D / WM;   // warps per row tile, O cols per warp
    constexpr int WCH = COLS / 16, O_fragments = COLS / 8;                         // scale chunks of the warp's O cols
    static_assert(NW % MT == 0, "BM 32 or 64");
    __shared__ __align__(16) __nv_bfloat16 q_smem[BM * LDQ];
    __shared__ uint32_t lut[16];                     // E2M1 code -> bf16 bits, 16 banks, conflict-free

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int g = lane / 4, t = lane % 4;
    const int warp_row_idx = warp / WM, warp_col_idx = warp % WM;   // 16-row tile of BM, COLS slice of D
    const int sh = 8 * (g & 3);                      // byte g of a chunk: word g / 4, shift
    const bool hiw = g >= 4;

    const int row0 = blockIdx.x * ROWS, kv_head_index = blockIdx.y;
    const int* bt = p.bt + (int64_t)p.q_seq[row0] * p.stride_bt;

    // per-row ctx; walk to the longest
    int row_max = 0, ctx[2], qi[2], head[2];         // lane's rows g, g + 8
    #pragma unroll
    for (int i = 0; i < ROWS; i++)
        if (row0 + i < p.nq) row_max = max(row_max, p.q_ctx[row0 + i]);
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        int mrow = warp_row_idx * MMA_M + g + 8 * r;
        qi[r] = row0 + mrow / G;
        head[r] = mrow % G;
        bool valid = qi[r] < p.nq;
        ctx[r] = valid ? p.q_ctx[qi[r]] : 1;         // pad row: ctx 1
        if (!valid) qi[r] = -1;
    }

    // load q tile - global to smem, pad rows 0
    for (int i = tid; i < BM * D; i += NT) {
        int r = i / D, d = i % D, row = row0 + r / G;
        q_smem[r * LDQ + d] = row < p.nq
            ? p.q[(int64_t)row * p.stride_qn + (kv_head_index * G + r % G) * p.stride_qh + d] : __float2bfloat16(0.f);
    }
    if (tid < 16) lut[tid] = __bfloat16_as_ushort(__float2bfloat16(e2m1_decode(tid)));
    __syncthreads();                                 // q + lut; nothing else goes through smem

    const __nv_bfloat16* qt = &q_smem[warp_row_idx * MMA_M * LDQ];
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float o[O_fragments][4] = {};                    // o[2cc] / o[2cc+1]: chunk cc, d 16c+2n / 16c+2n+1

    // loop KV tiles of [0, row_max), each tile [BN, d]
    for (int tok0 = 0; tok0 < row_max; tok0 += BN) {
        // n-side tokens tok0 + 8j + g (diagonal rows / cols, MODE 1 K rows): their scales
        int64_t n_row[BN_fragments]; bool n_ok[BN_fragments];
        uint2 ksw[BN_fragments], vsw[BN_fragments];
        #pragma unroll
        for (int j = 0; j < BN_fragments; j++) {
            int tok = tok0 + 8 * j + g;
            n_ok[j] = tok < row_max;
            n_row[j] = n_ok[j] ? kv_row(p, bt, kv_head_index, tok) : 0;
            ksw[j] = n_ok[j] ? *(const uint2*)(p.ks + n_row[j] * NCH) : make_uint2(0, 0);
            const uint8_t* vsp = p.vs + n_row[j] * NCH + WCH * warp_col_idx;
            vsw[j] = !n_ok[j] ? make_uint2(0, 0) : WCH == 8 ? *(const uint2*)vsp : make_uint2(*(const uint32_t*)vsp, 0);
        }
        // k-side tokens tok0 + 16hh + {2t, 2t+1, 2t+8, 2t+9} (MMA k index): V rows, MODE 2 K rows
        int64_t k_row[8]; bool k_ok[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            int tok = tok0 + 16 * (i / 4) + 2 * t + (i & 1) + 8 * ((i >> 1) & 1);
            k_ok[i] = tok < row_max;
            k_row[i] = k_ok[i] ? kv_row(p, bt, kv_head_index, tok) : 0;
        }

        // S = q KT
        float s[BN_fragments][4] = {};
        #pragma unroll
        for (int pair = 0; pair < NCH / 2; pair++) {         // chunks 2 pair, 2 pair + 1 = 16 bytes of a K row
            if constexpr (MODE == 1) {
                uint4 kr[BN_fragments];
                #pragma unroll
                for (int j = 0; j < BN_fragments; j++)
                    kr[j] = n_ok[j] ? *(const uint4*)(p.k + n_row[j] * (D / 2) + 16 * pair) : make_uint4(0, 0, 0, 0);
                #pragma unroll
                for (int cc = 0; cc < 2; cc++) {
                    const int c = 2 * pair + cc;
                    // q fragment: k-slots 2t, 2t+1 / 2t+8, 2t+9 <- d 16c+4t+{0,1} / {2,3}
                    uint2 q0 = *(const uint2*)&qt[g * LDQ + 16 * c + 4 * t];
                    uint2 q1 = *(const uint2*)&qt[(g + 8) * LDQ + 16 * c + 4 * t];
                    uint32_t q_frag[4] = {q0.x, q1.x, q0.y, q1.y};
                    // S_c = q_c Kraw_c^T: lane's K bytes 2t, 2t+1 of chunk c
                    float sc[BN_fragments][4] = {};
                    #pragma unroll
                    for (int j = 0; j < BN_fragments; j++) {
                        uint32_t w = cc ? (t < 2 ? kr[j].z : kr[j].w) : (t < 2 ? kr[j].x : kr[j].y);
                        uint32_t b = w >> (16 * (t & 1));
                        mma_bf16(sc[j], q_frag, dec2(lut, b, b >> 4), dec2(lut, b >> 8, b >> 12));
                    }
                    // S += S_c diag(sk_c): S_c -> bf16 A fragment, one diagonal B block per 8-token n tile
                    uint32_t sa[BN / 16][4];
                    #pragma unroll
                    for (int kk = 0; kk < BN / 16; kk++) {
                        sa[kk][0] = pack_bf16(sc[2 * kk][0], sc[2 * kk][1]);
                        sa[kk][1] = pack_bf16(sc[2 * kk][2], sc[2 * kk][3]);
                        sa[kk][2] = pack_bf16(sc[2 * kk + 1][0], sc[2 * kk + 1][1]);
                        sa[kk][3] = pack_bf16(sc[2 * kk + 1][2], sc[2 * kk + 1][3]);
                    }
                    #pragma unroll
                    for (int j = 0; j < BN_fragments; j++) {
                        uint32_t dg = diag2(scale_bits(c < 4 ? ksw[j].x : ksw[j].y, c & 3), g, t);
                        mma_bf16(s[j], sa[j / 2], j & 1 ? 0u : dg, j & 1 ? dg : 0u);
                    }
                }
            } else {
                uint4 kr[8];
                #pragma unroll
                for (int i = 0; i < 8; i++)
                    kr[i] = k_ok[i] ? *(const uint4*)(p.k + k_row[i] * (D / 2) + 16 * pair) : make_uint4(0, 0, 0, 0);
                #pragma unroll
                for (int cc = 0; cc < 2; cc++) {
                    const int c = 2 * pair + cc;
                    // K_c = diag(sk_c) Kraw_c per 16 tokens: Kraw_c as B (k = token, n = d 16c+2n / 16c+2n+1),
                    // the fp32 result lands in the B-fragment layout of q KT
                    uint32_t kb0[BN_fragments], kb1[BN_fragments];
                    #pragma unroll
                    for (int hh = 0; hh < BN / 16; hh++) {
                        uint32_t by[4];
                        #pragma unroll
                        for (int x = 0; x < 4; x++) by[x] = byte_g(kr[4 * hh + x], cc, hiw, sh);
                        uint32_t da[4] = {diag2(scale_bits(c < 4 ? ksw[2 * hh].x : ksw[2 * hh].y, c & 3), g, t), 0u, 0u,
                                          diag2(scale_bits(c < 4 ? ksw[2 * hh + 1].x : ksw[2 * hh + 1].y, c & 3), g, t)};
                        float c0[4] = {}, c1[4] = {};
                        mma_bf16(c0, da, dec2(lut, by[0], by[1]), dec2(lut, by[2], by[3]));
                        mma_bf16(c1, da, dec2(lut, by[0] >> 4, by[1] >> 4), dec2(lut, by[2] >> 4, by[3] >> 4));
                        kb0[2 * hh] = pack_bf16(c0[0], c0[1]);     kb1[2 * hh] = pack_bf16(c1[0], c1[1]);
                        kb0[2 * hh + 1] = pack_bf16(c0[2], c0[3]); kb1[2 * hh + 1] = pack_bf16(c1[2], c1[3]);
                    }
                    // q fragment: k-slots 2t, 2t+1 / 2t+8, 2t+9 <- d 16c+4t+{0,2} / {1,3}
                    uint2 q0 = *(const uint2*)&qt[g * LDQ + 16 * c + 4 * t];
                    uint2 q1 = *(const uint2*)&qt[(g + 8) * LDQ + 16 * c + 4 * t];
                    uint32_t q_frag[4] = {__byte_perm(q0.x, q0.y, 0x5410), __byte_perm(q1.x, q1.y, 0x5410),
                                          __byte_perm(q0.x, q0.y, 0x7632), __byte_perm(q1.x, q1.y, 0x7632)};
                    #pragma unroll
                    for (int j = 0; j < BN_fragments; j++) mma_bf16(s[j], q_frag, kb0[j], kb1[j]);
                }
            }
        }

        // online softmax - get per tile rowmax
        float m_tile[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int j = 0; j < BN_fragments; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                float v = s[j][e] * p.scale;
                if (tok0 + 8 * j + 2 * t + (e & 1) >= ctx[e / 2]) v = -INFINITY;   // causal mask
                s[j][e] = v;
                m_tile[e / 2] = fmaxf(m_tile[e / 2], v);
            }

        // delta = exp(m - m_new)
        float delta[2], rs[2] = {0.f, 0.f};
        #pragma unroll
        for (int r = 0; r < 2; r++) { // reduce over 4 lanes
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffff, m_tile[r], 1));
            m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffff, m_tile[r], 2));
            float m_new = fmaxf(m[r], m_tile[r]);
            delta[r] = __expf(m[r] - m_new);
            m[r] = m_new;
        }

        // P = exp(S - m) in bf16 in reg
        uint32_t pa[BN_fragments][2];
        #pragma unroll
        for (int j = 0; j < BN_fragments; j++)
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                __nv_bfloat162 pb = __floats2bfloat162_rn(__expf(s[j][2 * r] - m[r]), __expf(s[j][2 * r + 1] - m[r]));
                rs[r] += __low2float(pb) + __high2float(pb);   // row sum of rounded P
                pa[j][r] = *(uint32_t*)&pb;
            }
        // l = l * delta + rowsum
        #pragma unroll
        for (int r = 0; r < 2; r++) { // reduce over 4 lanes
            rs[r] += __shfl_xor_sync(0xffffffff, rs[r], 1);
            rs[r] += __shfl_xor_sync(0xffffffff, rs[r], 2);
            l[r] = l[r] * delta[r] + rs[r];
        }

        // O = O * delta + P V
        #pragma unroll
        for (int jo = 0; jo < O_fragments; jo++) { // rescale
            o[jo][0] *= delta[0]; o[jo][1] *= delta[0];
            o[jo][2] *= delta[1]; o[jo][3] *= delta[1];
        }
        uint32_t p_frag[BN / 16][4];
        #pragma unroll
        for (int kk = 0; kk < BN / 16; kk++) {
            p_frag[kk][0] = pa[2 * kk][0]; p_frag[kk][1] = pa[2 * kk][1];
            p_frag[kk][2] = pa[2 * kk + 1][0]; p_frag[kk][3] = pa[2 * kk + 1][1];
        }
        #pragma unroll
        for (int cc = 0; cc < WCH; cc++) {
            // lane's V bytes: byte g of the warp's chunk pair, k-side tokens
            uint4 vr[8];
            #pragma unroll
            for (int i = 0; i < 8; i++)
                vr[i] = k_ok[i] ? *(const uint4*)(p.v + k_row[i] * (D / 2) + 8 * WCH * warp_col_idx + 16 * (cc / 2))
                                : make_uint4(0, 0, 0, 0);
            if constexpr (MODE == 1) {
                // P_c = P diag(sv_c) -> bf16 A fragment
                float pc[BN_fragments][4] = {};
                #pragma unroll
                for (int j = 0; j < BN_fragments; j++) {
                    uint32_t dg = diag2(scale_bits(cc < 4 ? vsw[j].x : vsw[j].y, cc & 3), g, t);
                    mma_bf16(pc[j], p_frag[j / 2], j & 1 ? 0u : dg, j & 1 ? dg : 0u);
                }
                #pragma unroll
                for (int kk = 0; kk < BN / 16; kk++) {
                    uint32_t pca[4] = {pack_bf16(pc[2 * kk][0], pc[2 * kk][1]), pack_bf16(pc[2 * kk][2], pc[2 * kk][3]),
                                       pack_bf16(pc[2 * kk + 1][0], pc[2 * kk + 1][1]),
                                       pack_bf16(pc[2 * kk + 1][2], pc[2 * kk + 1][3])};
                    uint32_t by[4];
                    #pragma unroll
                    for (int x = 0; x < 4; x++) by[x] = byte_g(vr[4 * kk + x], cc & 1, hiw, sh);
                    // O_c += P_c Vraw_c: lo nibble -> d 16c+2g, hi -> 16c+2g+1
                    mma_bf16(o[2 * cc], pca, dec2(lut, by[0], by[1]), dec2(lut, by[2], by[3]));
                    mma_bf16(o[2 * cc + 1], pca, dec2(lut, by[0] >> 4, by[1] >> 4), dec2(lut, by[2] >> 4, by[3] >> 4));
                }
            } else {
                #pragma unroll
                for (int kk = 0; kk < BN / 16; kk++) {
                    // V_c^T = Vraw_c^T diag(sv_c) per 16 tokens: Vraw_c^T as A (m = d 16c+2g / 16c+2g+1, k = token),
                    // the fp32 result lands in the B-fragment layout of P V
                    uint32_t by[4];
                    #pragma unroll
                    for (int x = 0; x < 4; x++) by[x] = byte_g(vr[4 * kk + x], cc & 1, hiw, sh);
                    uint32_t va[4] = {dec2(lut, by[0], by[1]), dec2(lut, by[0] >> 4, by[1] >> 4),
                                      dec2(lut, by[2], by[3]), dec2(lut, by[2] >> 4, by[3] >> 4)};
                    float c0[4] = {}, c1[4] = {};
                    mma_bf16(c0, va, diag2(scale_bits(cc < 4 ? vsw[2 * kk].x : vsw[2 * kk].y, cc & 3), g, t), 0u);
                    mma_bf16(c1, va, 0u, diag2(scale_bits(cc < 4 ? vsw[2 * kk + 1].x : vsw[2 * kk + 1].y, cc & 3), g, t));
                    mma_bf16(o[2 * cc], p_frag[kk], pack_bf16(c0[0], c0[1]), pack_bf16(c1[0], c1[1]));
                    mma_bf16(o[2 * cc + 1], p_frag[kk], pack_bf16(c0[2], c0[3]), pack_bf16(c1[2], c1[3]));
                }
            }
        }
    }

    // O / l, wb to global in bf16: o[2cc][n] is d 16c+4t+{0,2}, o[2cc+1] is d 16c+4t+{1,3}
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        if (qi[r] < 0) continue;                     // pad row
        float inv = 1.f / l[r];
        __nv_bfloat16* orow = p.o + (int64_t)qi[r] * p.stride_on + (kv_head_index * G + head[r]) * p.stride_oh;
        #pragma unroll
        for (int cc = 0; cc < WCH; cc++)
            *(uint2*)&orow[warp_col_idx * COLS + 16 * cc + 4 * t] =
                make_uint2(pack_bf16(o[2 * cc][2 * r] * inv, o[2 * cc + 1][2 * r] * inv),
                           pack_bf16(o[2 * cc][2 * r + 1] * inv, o[2 * cc + 1][2 * r + 1] * inv));
    }
}

torch::Tensor paged_attn(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
                         torch::Tensor block_tables, torch::Tensor q_seq, torch::Tensor q_ctx, double scale,
                         torch::Tensor k_scale, torch::Tensor v_scale, int64_t mode, int64_t rows) {
    const int Nq = q.size(0), H = q.size(1), KVH = k_cache.size(2);
    TORCH_CHECK(q.size(2) == D && H / KVH == G, "head_dim 128, GQA group 8 only");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.stride(2) == 1, "q: bf16, unit-stride head_dim");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), "contiguous cache");
    TORCH_CHECK(k_scale.element_size() == 1 && k_scale.is_contiguous() && v_scale.is_contiguous(), "e4m3 scales");
    TORCH_CHECK(mode == 1 || mode == 2, "mode 1 (scale S / P) or 2 (scale KV)");
    TORCH_CHECK(rows == 4 || rows == 8, "rows 4 (BM 32) or 8 (BM 64)");
    { // each group of rows must be one seq (host sync, as paged_attn_minimal.cu)
        auto pad = q_seq.new_full({(Nq + rows - 1) / rows * rows - Nq}, -1);
        auto grp = torch::cat({q_seq, pad}).view({-1, rows});
        auto last = std::get<0>(grp.max(1));
        TORCH_CHECK((grp == last.unsqueeze(1)).logical_or(grp == -1).all().item<bool>(),
                    "each group of rows must belong to one seq");
    }
    auto o = torch::empty_like(q);
    Params p{(const __nv_bfloat16*)q.data_ptr(), (const uint8_t*)k_cache.data_ptr(), (const uint8_t*)v_cache.data_ptr(),
             (const uint8_t*)k_scale.data_ptr(), (const uint8_t*)v_scale.data_ptr(), block_tables.data_ptr<int>(),
             q_seq.data_ptr<int>(), q_ctx.data_ptr<int>(), (__nv_bfloat16*)o.data_ptr(), (int)q.stride(0),
             (int)q.stride(1), (int)o.stride(0), (int)o.stride(1), (int)block_tables.stride(0), (float)scale, KVH,
             (int)k_cache.size(1), Nq};
    dim3 grid((Nq + rows - 1) / rows, KVH);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (rows == 4) {
        if (mode == 1) paged_attn_mma_kernel<1, 4><<<grid, NT, 0, stream>>>(p);
        else paged_attn_mma_kernel<2, 4><<<grid, NT, 0, stream>>>(p);
    } else {
        if (mode == 1) paged_attn_mma_kernel<1, 8><<<grid, NT, 0, stream>>>(p);
        else paged_attn_mma_kernel<2, 8><<<grid, NT, 0, stream>>>(p);
    }
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("paged_attn", &paged_attn, py::arg("q"), py::arg("k_cache"), py::arg("v_cache"),
          py::arg("block_tables"), py::arg("q_seq"), py::arg("q_ctx"), py::arg("scale"),
          py::arg("k_scale"), py::arg("v_scale"), py::arg("mode"), py::arg("rows") = 4);
}
