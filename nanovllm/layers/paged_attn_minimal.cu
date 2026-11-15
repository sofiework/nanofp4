// Minimal paged-KV attention read: fp4 / bf16 KV cache, bf16 MMA, online softmax.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

constexpr int BN = 32;        // k / v tile [BN, D]
constexpr int MMA_M = 16;     // rows per MMA

__device__ __forceinline__ float e2m1_decode(uint32_t code) {
    uint32_t exp = (code >> 1) & 3;
    uint32_t mantissa = code & 1;
    float mag = exp == 0 ? 0.5f * mantissa : (float)(1 << exp) * 0.5f * (1.0f + 0.5f * mantissa);
    return code & 8 ? -mag : mag; // sign bit
}

__device__ __forceinline__ float load_scale(const uint8_t* p) {   // e4m3 via uint8 view
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(*p, __NV_E4M3)));
}
__device__ __forceinline__ float load_scale(const float* p) { return *p; }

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

template <typename S>
struct Params {
    const __nv_bfloat16* q; const void* k; const void* v; const S* ks; const S* vs;
    const int* bt; const int* q_seq; const int* q_ctx; __nv_bfloat16* o;
    int stride_qn, stride_qh, stride_on, stride_oh, stride_bt;
    float scale;
    int kvh, block, nq;
};

// load one [BN, D] K/V tile - global to smem, dequant to bf16 (fp4: E2M1 code -> value via the smem LUT)
template <int D, int LDK, int LDV, int NT, bool FP4, typename S>
__device__ __forceinline__ void load_kv_tile(const Params<S>& p, const int* bt, int h, int tok0, int ctx,
                                             const float* lut, __nv_bfloat16* k_smem, __nv_bfloat16* vt_smem) {
    constexpr int PER = FP4 ? 32 : 8;           // values per 16B load
    constexpr int CH = D / PER;                 // 16B chunks per token
    for (int i = threadIdx.x; i < BN * CH; i += NT) {
        int n = i / CH, c = i % CH, tok = tok0 + n;
        float kf[PER], vf[PER];
        if (tok < ctx) {
            // logical token -> physical slot
            int64_t row = ((int64_t)bt[tok / p.block] * p.block + tok % p.block) * p.kvh + h;
            if constexpr (FP4) {
                uint4 kr = *(const uint4*)((const uint8_t*)p.k + row * (D / 2) + c * 16);
                uint4 vr = *(const uint4*)((const uint8_t*)p.v + row * (D / 2) + c * 16);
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
            } else {
                uint4 kr = *(const uint4*)((const __nv_bfloat16*)p.k + row * D + c * 8);
                uint4 vr = *(const uint4*)((const __nv_bfloat16*)p.v + row * D + c * 8);
                const __nv_bfloat16* kb = (const __nv_bfloat16*)&kr;
                const __nv_bfloat16* vb = (const __nv_bfloat16*)&vr;
                #pragma unroll
                for (int j = 0; j < 8; j++) { kf[j] = __bfloat162float(kb[j]); vf[j] = __bfloat162float(vb[j]); }
            }
        } else { // past ctx -> 0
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

template <int D, int G, int ROWS, int NW, bool FP4, typename S>
__global__ void __launch_bounds__(NW * 32) paged_attn_kernel(Params<S> p) {
    constexpr int NT = NW * 32;                      // NW warps: MT row tiles x WM column splits
    constexpr int BM_VALID = ROWS * G, BM = BM_VALID < MMA_M ? MMA_M : BM_VALID;   // q tile [BM, D]: valid rows, padded
    constexpr int MT = BM / MMA_M, WM = NW / MT, cols_per_warp = D / WM;   // row tiles, warps per tile, cols per warp
    constexpr int BN_fragments = BN / 8, O_fragments = cols_per_warp / 8;                       // n-tiles of S, of O
    constexpr int LDQ = D + 8, LDK = D + 8, LDV = BN + 8;         // pad smem
    
    static_assert(BM % MMA_M == 0 && NW % MT == 0, "BM must be 16 / 32 / 64");
    __shared__ __align__(16) __nv_bfloat16 q_smem[BM * LDQ];
    __shared__ __align__(16) __nv_bfloat16 k_smem[BN * LDK];
    __shared__ __align__(16) __nv_bfloat16 vt_smem[D * LDV];
    __shared__ float lut[16];                        // E2M1 code -> value, 16 fp32 = 16 banks, conflict-free

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int g = lane / 4, t = lane % 4;
    const int warp_row_idx = warp / WM, warp_col_idx = warp % WM;   // 16-row tile of BM, cols_per_warp slice of D

    const int row0 = blockIdx.x * ROWS, kv_head_index = blockIdx.y;
    const int seq_index = p.q_seq[row0];
    const int* bt = p.bt + (int64_t)seq_index * p.stride_bt;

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
        bool valid = mrow < BM_VALID && qi[r] < p.nq;
        ctx[r] = valid ? p.q_ctx[qi[r]] : 1;         // pad row: ctx 1
        if (!valid) qi[r] = -1;
    }

    // load q tile - global to smem, pad rows 0
    for (int i = tid; i < BM * D; i += NT) {
        int r = i / D, d = i % D, row = row0 + r / G;
        q_smem[r * LDQ + d] = r < BM_VALID && row < p.nq
            ? p.q[(int64_t)row * p.stride_qn + (kv_head_index * G + r % G) * p.stride_qh + d] : __float2bfloat16(0.f);
    }

    if (tid < 16) lut[tid] = e2m1_decode(tid);       // visible after the loop's first __syncthreads

    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float o[O_fragments][4] = {};

    // loop KV tiles of [0, row_max), each tile [BN, d]
    for (int tok0 = 0; tok0 < row_max; tok0 += BN) { 
        __syncthreads();
        load_kv_tile<D, LDK, LDV, NT, FP4, S>(p, bt, kv_head_index, tok0, row_max, lut, k_smem, vt_smem);
        __syncthreads();

        // S = q KT
        float s[BN_fragments][4] = {};
        const __nv_bfloat16* qt = &q_smem[warp_row_idx * MMA_M * LDQ];
        #pragma unroll
        for (int kk = 0; kk < D; kk += 16) {
            // load q tile fragment - smem to reg
            uint32_t q_frag[4] = {*(uint32_t*)&qt[g * LDQ + kk + 2 * t], *(uint32_t*)&qt[(g + 8) * LDQ + kk + 2 * t],
                             *(uint32_t*)&qt[g * LDQ + kk + 2 * t + 8], *(uint32_t*)&qt[(g + 8) * LDQ + kk + 2 * t + 8]};
            // load k tile fragment - smem to reg
            #pragma unroll
            for (int j = 0; j < BN_fragments; j++) {
                const __nv_bfloat16* kr = &k_smem[(8 * j + g) * LDK + kk + 2 * t];
                
                mma_bf16(s[j], q_frag, *(const uint32_t*)kr, *(const uint32_t*)(kr + 8)); // acc in fp32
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

    // O / l, wb to global in bf16
    #pragma unroll
    for (int r = 0; r < 2; r++) {
        if (qi[r] < 0) continue;                     // pad row
        float inv = 1.f / l[r];
        __nv_bfloat16* orow = p.o + (int64_t)qi[r] * p.stride_on + (kv_head_index * G + head[r]) * p.stride_oh;
        #pragma unroll
        for (int jo = 0; jo < O_fragments; jo++)
            *(uint32_t*)&orow[warp_col_idx * cols_per_warp + 8 * jo + 2 * t] = pack_bf16(o[jo][2 * r] * inv, o[jo][2 * r + 1] * inv);
    }
}

template <int D, int G, int ROWS, bool FP4, typename S, int NW = 4>
void launch(const Params<S>& p) {
    dim3 grid((p.nq + ROWS - 1) / ROWS, p.kvh);
    paged_attn_kernel<D, G, ROWS, NW, FP4, S><<<grid, NW * 32, 0, at::cuda::getCurrentCUDAStream()>>>(p);
}

template <bool FP4, typename S>
void dispatch(const Params<S>& p, int G, int rows, int warps) {
    TORCH_CHECK(warps == 4 || (warps == 2 && rows == 4), "warps: 4, or 2 with rows 4 (BM 32 split 2 x 1)");
    if (rows > 1) {
        TORCH_CHECK(G == 8, "rows > 1 needs G == 8");
        switch (rows) {
            case 2: launch<128, 8, 2, FP4, S>(p); break;   // BM 16
            case 4: if (warps == 2) launch<128, 8, 4, FP4, S, 2>(p);   // BM 32, warps 2 x 1
                    else launch<128, 8, 4, FP4, S>(p); break;              // BM 32, warps 2 x 2
            case 8: launch<128, 8, 8, FP4, S>(p); break;   // BM 64
            default: TORCH_CHECK(false, "rows must be 1, 2, 4 or 8");
        }
        return;
    }
    switch (G) {
        case 1: launch<128, 1, 1, FP4, S>(p); break;
        case 2: launch<128, 2, 1, FP4, S>(p); break;
        case 4: launch<128, 4, 1, FP4, S>(p); break;
        case 8: launch<128, 8, 1, FP4, S>(p); break;
        case 16: launch<128, 16, 1, FP4, S>(p); break;
        default: TORCH_CHECK(false, "unsupported GQA group ", G);
    }
}

template <typename S>
Params<S> make_params(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, const void* ks,
                      const void* vs, torch::Tensor bt, torch::Tensor q_seq, torch::Tensor q_ctx,
                      torch::Tensor o, double scale) {
    return {(const __nv_bfloat16*)q.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), (const S*)ks,
            (const S*)vs, bt.data_ptr<int>(), q_seq.data_ptr<int>(), q_ctx.data_ptr<int>(),
            (__nv_bfloat16*)o.data_ptr(), (int)q.stride(0), (int)q.stride(1), (int)o.stride(0),
            (int)o.stride(1), (int)bt.stride(0), (float)scale, (int)k_cache.size(2), (int)k_cache.size(1),
            (int)q.size(0)};
}

torch::Tensor paged_attn(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
                         torch::Tensor block_tables, torch::Tensor q_seq, torch::Tensor q_ctx, double scale,
                         std::string fmt, c10::optional<torch::Tensor> k_scale,
                         c10::optional<torch::Tensor> v_scale, int64_t rows, int64_t warps) {
    const int Nq = q.size(0), H = q.size(1), D = q.size(2), KVH = k_cache.size(2);
    TORCH_CHECK(D == 128, "minimal kernel: head_dim 128 only");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && q.stride(2) == 1, "q: bf16, unit-stride head_dim");
    TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), "contiguous cache");
    auto o = torch::empty_like(q);
    const int G = H / KVH;
    if (rows > 1) { // each group of rows must be one seq (host sync)
        auto pad = q_seq.new_full({(Nq + rows - 1) / rows * rows - Nq}, -1);
        auto grp = torch::cat({q_seq, pad}).view({-1, rows});
        auto last = std::get<0>(grp.max(1));
        TORCH_CHECK((grp == last.unsqueeze(1)).logical_or(grp == -1).all().item<bool>(),
                    "rows > 1: each group of rows must belong to one seq");
    }
    if (fmt == "fp4") {
        TORCH_CHECK(k_scale && v_scale && k_scale->is_contiguous() && v_scale->is_contiguous(), "fp4 scales");
        if (k_scale->scalar_type() == torch::kFloat32)
            dispatch<true, float>(make_params<float>(q, k_cache, v_cache, k_scale->data_ptr(),
                                  v_scale->data_ptr(), block_tables, q_seq, q_ctx, o, scale), G, rows, warps);
        else
            dispatch<true, uint8_t>(make_params<uint8_t>(q, k_cache, v_cache, k_scale->data_ptr(),
                                    v_scale->data_ptr(), block_tables, q_seq, q_ctx, o, scale), G, rows, warps);
    } else {
        TORCH_CHECK(fmt.empty() && k_cache.scalar_type() == torch::kBFloat16, "fmt '' needs a bf16 cache");
        dispatch<false, float>(make_params<float>(q, k_cache, v_cache, nullptr, nullptr, block_tables,
                               q_seq, q_ctx, o, scale), G, rows, warps);
    }
    return o;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("paged_attn", &paged_attn, py::arg("q"), py::arg("k_cache"), py::arg("v_cache"),
          py::arg("block_tables"), py::arg("q_seq"), py::arg("q_ctx"), py::arg("scale"),
          py::arg("fmt") = "", py::arg("k_scale") = py::none(), py::arg("v_scale") = py::none(),
          py::arg("rows") = 1, py::arg("warps") = 4);
}
