// Split-KV decode for paged_attn_minimal.cu: the context of each query row is cut into `splits` contiguous
// token ranges, one block per (row, kv head, split) -- gridDim.z = splits. Each block runs the same tile loop
// as paged_attn_minimal.cu (fp4 KV, smem LUT dequant, bf16 MMA, online softmax) over its range and writes an
// unnormalised partial O plus its row max m and row sum l; the splits are merged
//   m = max_i m_i,  l = sum_i l_i exp(m_i - m),  O = sum_i O_i exp(m_i - m) / l
// either by a second kernel (fused 0) or by the last block of each (row, kv head) to finish (fused 1): every
// block bumps a per-(row, kv head) counter after its partial is written, the one that sees splits - 1 merges
// and resets the counter to 0 for the next launch.
// Decode only: one query row per block (BM = G 8 padded to 16), BN 32, 4 warps, D 128, e4m3 scales.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

constexpr int D = 128, G = 8, BN = 32, MMA_M = 16, NW = 4, NT = NW * 32;
constexpr int BM_VALID = G, BM = MMA_M, WM = NW, cols_per_warp = D / WM;   // 1 row tile, 4 column splits of O
constexpr int BN_fragments = BN / 8, O_fragments = cols_per_warp / 8;
constexpr int LDQ = D + 8, LDK = D + 8, LDV = BN + 8;          // pad smem
constexpr int MAX_FUSED_SPLITS = 64;

struct Params {
    const __nv_bfloat16* q; const uint8_t* k; const uint8_t* v; const uint8_t* ks; const uint8_t* vs;
    const int* bt; const int* q_seq; const int* q_ctx; __nv_bfloat16* o;
    float* o_part; float2* ml_part;                // [splits, nq, H, D] / [splits, nq, H]
    int* counter;                                  // [nq, kvh] arrivals, fused merge only (0 between launches)
    int stride_qn, stride_qh, stride_on, stride_oh, stride_bt;
    float scale;
    int kvh, block, nq, splits, fused;
};

__device__ __forceinline__ float e2m1_decode(uint32_t code) {
    uint32_t exp = (code >> 1) & 3;
    uint32_t mantissa = code & 1;
    float mag = exp == 0 ? 0.5f * mantissa : (float)(1 << exp) * 0.5f * (1.0f + 0.5f * mantissa);
    return code & 8 ? -mag : mag; // sign bit
}

__device__ __forceinline__ float load_scale(const uint8_t* p) {   // e4m3 via uint8 view
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(*p, __NV_E4M3)));
}

__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *(uint32_t*)&v;
}

// D[16x8] += A[16x16] * B[16x8], bf16 in, fp32 acc
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// load one [BN, D] K/V tile of tokens [tok0, tok0 + BN) < end - global to smem, dequant to bf16 via the smem LUT
__device__ __forceinline__ void load_kv_tile(const Params& p, const int* bt, int h, int tok0, int end,
                                             const float* lut, __nv_bfloat16* k_smem, __nv_bfloat16* vt_smem) {
    constexpr int PER = 32, CH = D / PER;           // values per 16B load, 16B chunks per token
    for (int i = threadIdx.x; i < BN * CH; i += NT) {
        int n = i / CH, c = i % CH, tok = tok0 + n;
        float kf[PER], vf[PER];
        if (tok < end) {
            // logical token -> physical slot
            int64_t row = ((int64_t)bt[tok / p.block] * p.block + tok % p.block) * p.kvh + h;
            uint4 kr = *(const uint4*)(p.k + row * (D / 2) + c * 16);
            uint4 vr = *(const uint4*)(p.v + row * (D / 2) + c * 16);
            const uint8_t* kb = (const uint8_t*)&kr;
            const uint8_t* vb = (const uint8_t*)&vr;
            const int64_t s_off = row * (D / 16) + c * 2;   // 2 scales per chunk
            float ks0 = load_scale(p.ks + s_off), ks1 = load_scale(p.ks + s_off + 1);
            float vs0 = load_scale(p.vs + s_off), vs1 = load_scale(p.vs + s_off + 1);
            #pragma unroll
            for (int j = 0; j < 16; j++) {          // byte -> 2 nibs
                float ksj = j < 8 ? ks0 : ks1, vsj = j < 8 ? vs0 : vs1;
                kf[2 * j] = lut[kb[j] & 0xF] * ksj;
                kf[2 * j + 1] = lut[kb[j] >> 4] * ksj;
                vf[2 * j] = lut[vb[j] & 0xF] * vsj;
                vf[2 * j + 1] = lut[vb[j] >> 4] * vsj;
            }
        } else { // past the range -> 0
            #pragma unroll
            for (int j = 0; j < PER; j++) kf[j] = vf[j] = 0.f;
        }
        // K row-major [token][d]
        #pragma unroll
        for (int j = 0; j < PER; j += 2)
            *(uint32_t*)&k_smem[n * LDK + c * PER + j] = pack_bf16(kf[j], kf[j + 1]);
        // V transposed [d][token]
        #pragma unroll
        for (int j = 0; j < PER; j++)
            vt_smem[(c * PER + j) * LDV + n] = __float2bfloat16(vf[j]);
    }
}

__global__ void __launch_bounds__(NT) paged_attn_split_kernel(Params p) {
    __shared__ __align__(16) __nv_bfloat16 q_smem[BM * LDQ];
    __shared__ __align__(16) __nv_bfloat16 k_smem[BN * LDK];
    __shared__ __align__(16) __nv_bfloat16 vt_smem[D * LDV];
    __shared__ float lut[16];                        // E2M1 code -> value, 16 fp32 = 16 banks, conflict-free
    __shared__ float w_smem[G * MAX_FUSED_SPLITS];   // fused merge: exp(m_i - m) / l per (head, split)
    __shared__ int is_last;

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int g = lane / 4, t = lane % 4;
    const int warp_col_idx = warp;                   // cols_per_warp slice of D

    const int qrow = blockIdx.x, kv_head_index = blockIdx.y, split = blockIdx.z;
    const int* bt = p.bt + (int64_t)p.q_seq[qrow] * p.stride_bt;
    const int ctx = p.q_ctx[qrow];

    // this block's token range [t_begin, t_end) of [0, ctx)
    const int chunk = (ctx + p.splits - 1) / p.splits;
    const int t_begin = split * chunk, t_end = min(ctx, t_begin + chunk);

    // load q tile (lane's rows: g = head g, g + 8 = pad) - global to smem, pad rows 0
    for (int i = tid; i < BM * D; i += NT) {
        int r = i / D, d = i % D;
        q_smem[r * LDQ + d] = r < BM_VALID
            ? p.q[(int64_t)qrow * p.stride_qn + (kv_head_index * G + r) * p.stride_qh + d] : __float2bfloat16(0.f);
    }

    if (tid < 16) lut[tid] = e2m1_decode(tid);       // visible after the loop's first __syncthreads

    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float o[O_fragments][4] = {};

    // loop KV tiles of [t_begin, t_end), each tile [BN, d]
    for (int tok0 = t_begin; tok0 < t_end; tok0 += BN) {
        __syncthreads();
        load_kv_tile(p, bt, kv_head_index, tok0, t_end, lut, k_smem, vt_smem);
        __syncthreads();

        // S = q KT
        float s[BN_fragments][4] = {};
        #pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
            uint32_t q_frag[4] = {*(uint32_t*)&q_smem[g * LDQ + kk + 2 * t], *(uint32_t*)&q_smem[(g + 8) * LDQ + kk + 2 * t],
                                  *(uint32_t*)&q_smem[g * LDQ + kk + 2 * t + 8], *(uint32_t*)&q_smem[(g + 8) * LDQ + kk + 2 * t + 8]};
            #pragma unroll
            for (int j = 0; j < BN_fragments; j++) {
                const __nv_bfloat16* kr = &k_smem[(8 * j + g) * LDK + kk + 2 * t];
                mma_bf16(s[j], q_frag, *(const uint32_t*)kr, *(const uint32_t*)(kr + 8)); // acc in fp32
            }
        }

        // online softmax - get per tile rowmax; tokens past the range masked
        float m_tile[2] = {-INFINITY, -INFINITY};
        #pragma unroll
        for (int j = 0; j < BN_fragments; j++)
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                float v = s[j][e] * p.scale;
                if (tok0 + 8 * j + 2 * t + (e & 1) >= t_end) v = -INFINITY;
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
        #pragma unroll
        for (int ks = 0; ks < BN / 16; ks++) {
            uint32_t p_frag[4] = {pa[2 * ks][0], pa[2 * ks][1], pa[2 * ks + 1][0], pa[2 * ks + 1][1]};
            #pragma unroll
            for (int jo = 0; jo < O_fragments; jo++) {
                const __nv_bfloat16* vr = &vt_smem[(warp_col_idx * cols_per_warp + 8 * jo + g) * LDV + 16 * ks + 2 * t];
                mma_bf16(o[jo], p_frag, *(const uint32_t*)vr, *(const uint32_t*)(vr + 8)); // acc in fp32
            }
        }
    }

    // row g only (g + 8 is pad)
    const int hg = kv_head_index * G + g, H = p.kvh * G;
    if (p.splits == 1) { // O / l, wb to global in bf16
        float inv = 1.f / l[0];
        __nv_bfloat16* orow = p.o + (int64_t)qrow * p.stride_on + hg * p.stride_oh;
        #pragma unroll
        for (int jo = 0; jo < O_fragments; jo++)
            *(uint32_t*)&orow[warp_col_idx * cols_per_warp + 8 * jo + 2 * t] = pack_bf16(o[jo][0] * inv, o[jo][1] * inv);
        return;
    }
    // partial: unnormalised O, m, l (empty range: m -inf, l 0, O 0)
    const int64_t pi = ((int64_t)split * p.nq + qrow) * H + hg;
    float* op = p.o_part + pi * D;
    #pragma unroll
    for (int jo = 0; jo < O_fragments; jo++)
        *(float2*)&op[warp_col_idx * cols_per_warp + 8 * jo + 2 * t] = make_float2(o[jo][0], o[jo][1]);
    if (warp == 0 && t == 0) p.ml_part[pi] = make_float2(m[0], l[0]);
    if (!p.fused) return;

    // last block of this (row, kv head) merges its G heads
    __syncthreads();                                 // all partial writes of this block issued
    if (tid == 0) {
        __threadfence();                             // ... and visible before the arrival is counted
        int* cnt = p.counter + qrow * p.kvh + kv_head_index;
        is_last = atomicAdd(cnt, 1) == p.splits - 1;
        if (is_last) *cnt = 0;                       // reset for the next launch
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    const int64_t stride = (int64_t)p.nq * H, base = (int64_t)qrow * H + kv_head_index * G;
    if (tid < G) {                                   // per head: m, l -> merge weights
        float mx = -INFINITY, lsum = 0.f;
        for (int sp = 0; sp < p.splits; sp++) mx = fmaxf(mx, __ldcg(&p.ml_part[sp * stride + base + tid]).x);
        for (int sp = 0; sp < p.splits; sp++) {
            float2 ml = __ldcg(&p.ml_part[sp * stride + base + tid]);
            float w = ml.y > 0.f ? __expf(ml.x - mx) : 0.f;
            w_smem[tid * MAX_FUSED_SPLITS + sp] = w;
            lsum += ml.y * w;
        }
        float inv = 1.f / lsum;
        for (int sp = 0; sp < p.splits; sp++) w_smem[tid * MAX_FUSED_SPLITS + sp] *= inv;
    }
    __syncthreads();
    #pragma unroll
    for (int hh = 0; hh < G; hh++) {                 // thread = one d of each head
        float acc = 0.f;
        #pragma unroll 8
        for (int sp = 0; sp < p.splits; sp++)
            acc += w_smem[hh * MAX_FUSED_SPLITS + sp] * __ldcg(&p.o_part[(sp * stride + base + hh) * D + tid]);
        p.o[(int64_t)qrow * p.stride_on + (kv_head_index * G + hh) * p.stride_oh + tid] = __float2bfloat16(acc);
    }
}

// merge the splits of one (row, head): one thread per d
__global__ void __launch_bounds__(D) combine_kernel(Params p) {
    const int H = p.kvh * G, qrow = blockIdx.x / H, hg = blockIdx.x % H, d = threadIdx.x;
    const int64_t stride = (int64_t)p.nq * H;
    float mx = -INFINITY;
    for (int s = 0; s < p.splits; s++) mx = fmaxf(mx, p.ml_part[s * stride + blockIdx.x].x);
    float l = 0.f, acc = 0.f;
    for (int s = 0; s < p.splits; s++) {
        float2 ml = p.ml_part[s * stride + blockIdx.x];
        float w = ml.y > 0.f ? __expf(ml.x - mx) : 0.f;
        l += ml.y * w;
        acc += w * p.o_part[(s * stride + blockIdx.x) * D + d];
    }
    p.o[(int64_t)qrow * p.stride_on + hg * p.stride_oh + d] = __float2bfloat16(acc / l);
}

torch::Tensor paged_attn(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
                         torch::Tensor block_tables, torch::Tensor q_seq, torch::Tensor q_ctx, double scale,
                         torch::Tensor k_scale, torch::Tensor v_scale, int64_t splits, bool fused) {
    const int Nq = q.size(0), H = q.size(1), KVH = k_cache.size(2);
    TORCH_CHECK(q.size(2) == D && H / KVH == G, "head_dim 128, GQA group 8 only");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.stride(2) == 1, "q: bf16, unit-stride head_dim");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), "contiguous cache");
    TORCH_CHECK(k_scale.element_size() == 1 && k_scale.is_contiguous() && v_scale.is_contiguous(), "e4m3 scales");
    TORCH_CHECK(splits >= 1 && (!fused || splits <= MAX_FUSED_SPLITS), "splits >= 1, fused <= 64");
    static torch::Tensor counter;                    // persistent, zero between launches
    if (fused && splits > 1 && (!counter.defined() || counter.numel() < Nq * KVH || counter.device() != q.device()))
        counter = torch::zeros({Nq * KVH}, q.options().dtype(torch::kInt32));
    auto o = torch::empty_like(q);
    torch::Tensor o_part, ml_part;
    if (splits > 1) {
        o_part = torch::empty({splits, Nq, H, D}, q.options().dtype(torch::kFloat32));
        ml_part = torch::empty({splits, Nq, H, 2}, q.options().dtype(torch::kFloat32));
    }
    Params p{(const __nv_bfloat16*)q.data_ptr(), (const uint8_t*)k_cache.data_ptr(), (const uint8_t*)v_cache.data_ptr(),
             (const uint8_t*)k_scale.data_ptr(), (const uint8_t*)v_scale.data_ptr(), block_tables.data_ptr<int>(),
             q_seq.data_ptr<int>(), q_ctx.data_ptr<int>(), (__nv_bfloat16*)o.data_ptr(),
             splits > 1 ? o_part.data_ptr<float>() : nullptr,
             splits > 1 ? (float2*)ml_part.data_ptr<float>() : nullptr,
             fused && splits > 1 ? counter.data_ptr<int>() : nullptr,
             (int)q.stride(0), (int)q.stride(1), (int)o.stride(0), (int)o.stride(1), (int)block_tables.stride(0),
             (float)scale, KVH, (int)k_cache.size(1), Nq, (int)splits, fused && splits > 1};
    auto stream = at::cuda::getCurrentCUDAStream();
    paged_attn_split_kernel<<<dim3(Nq, KVH, splits), NT, 0, stream>>>(p);
    if (splits > 1 && !fused) combine_kernel<<<Nq * H, D, 0, stream>>>(p);
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("paged_attn", &paged_attn, py::arg("q"), py::arg("k_cache"), py::arg("v_cache"),
          py::arg("block_tables"), py::arg("q_seq"), py::arg("q_ctx"), py::arg("scale"),
          py::arg("k_scale"), py::arg("v_scale"), py::arg("splits") = 1, py::arg("fused") = false);
}
