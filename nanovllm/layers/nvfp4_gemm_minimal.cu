// Minimal NVFP4 weight-only GEMM: bf16 x, packed E2M1 weight, bf16 WMMA.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <mma.h>
using namespace nvcuda;

constexpr int BK = 64;

__device__ __forceinline__ float e2m1_decode(uint32_t code) {
    uint32_t exp = (code >> 1) & 3;
    uint32_t mantissa = code & 1;
    float mag = exp == 0 ? 0.5f * mantissa : (float)(1 << exp) * 0.5f * (1.0f + 0.5f * mantissa);
    return code & 8 ? -mag : mag; // sign bit
}

__device__ __forceinline__ float load_scale(const uint8_t* p) {   // e4m3 via uint8 view
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(*p, __NV_E4M3)));
}
__device__ __forceinline__ float load_scale(const __half* p) { return __half2float(*p); }

template <int BM, int BN, int NW, typename S>
__global__ void nvfp4_gemm_kernel(
    const __nv_bfloat16* X, const uint8_t* W, const S* WS, const float* WG, void* Y,
    int M, int N, int K,
    int x_stride_m, int x_stride_k, int w_stride_n, int w_stride_k,
    int s_stride_n, int s_stride_k, int y_stride_m, int y_stride_n,
    int group_size) {

    constexpr int FR = (BM / 16) * (BN / 16) / NW;     // num of 16x16 fragments per warp
    __shared__ __align__(32) __nv_bfloat16 x_smem[BM][BK];
    __shared__ __align__(32) __nv_bfloat16 w_smem[BK][BN];
    __shared__ __align__(32) float out[NW][256];

    const int tid = threadIdx.x, warpid = tid / 32, lane = tid % 32;
    const int m_start = blockIdx.y * BM; // M_tile index
    const int n_start = blockIdx.x * BN; // N_tile index
    const bool split = gridDim.z > 1;

    // of a split
    const int tiles = ((K + BK - 1) / BK + gridDim.z - 1) / gridDim.z;
    const int k_start = blockIdx.z * tiles * BK;    // global x col idx
    const int k_end = min(k_start + tiles * BK, K); // global x row idx

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[FR];
    for (int f = 0; f < FR; f++) wmma::fill_fragment(acc[f], 0.f);

    for (int k0 = k_start; k0 < k_end; k0 += BK) { // loop tiles
        // cooperatively load x tile - global to smem
        for (int i = tid; i < BM * BK; i += NW * 32) { 
            int r = i / BK, c = i % BK, m = m_start + r, k = k0 + c;
            x_smem[r][c] = (m < M && k < k_end) ? X[m * x_stride_m + k * x_stride_k] : __float2bfloat16(0.f);
        }

        // cooperatively load weight tile + dequantize
        for (int i = tid; i < BK * BN / 2; i += NW * 32) {
            int c = i / (BK / 2); 
            int kb = i % (BK / 2);
            int n = n_start + c;
            int k = k0 + 2 * kb;
            
            // load scale and dequant
            float lo = 0.f, hi = 0.f;
            if (n < N && k < k_end) {
                uint32_t b = W[n * w_stride_n + (k / 2) * w_stride_k];
                float s = load_scale(WS + n * s_stride_n + (k / group_size) * s_stride_k);

                lo = e2m1_decode(b & 0xF) * s; // nib -> fp32, scale -> fp32
                hi = e2m1_decode(b >> 4) * s;
            }
            // load to smem in fp16
            w_smem[2 * kb][c] = __float2bfloat16(lo);
            w_smem[2 * kb + 1][c] = __float2bfloat16(hi);
        }
        __syncthreads();

        for (int f = 0; f < FR; f++) { // loop fragments in a warp
            int t = warpid + f * NW; //  CTA level flat idx
            int tm = t / (BN / 16);
            int tn = t % (BN / 16);

            for (int kk = 0; kk < BK; kk += 16) { // loop
                // declare reg
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> b;
                // load smem to reg
                wmma::load_matrix_sync(a, &x_smem[tm * 16][kk], BK);
                wmma::load_matrix_sync(b, &w_smem[kk][tn * 16], BN);
                wmma::mma_sync(acc[f], a, b, acc[f]); // acc in fp32
            }
        }
        __syncthreads();
    }

    // global scale in fp32; split-K atomic-adds into zeroed fp32 Y
    for (int f = 0; f < FR; f++) {
        int t = warpid + f * NW, tm = t / (BN / 16), tn = t % (BN / 16);
        wmma::store_matrix_sync(out[warpid], acc[f], 16, wmma::mem_row_major);
        __syncwarp();

        for (int e = lane; e < 256; e += 32) {
            int m = m_start + tm * 16 + e / 16, n = n_start + tn * 16 + e % 16;
            if (m >= M || n >= N) {
                continue;
            }

            float v = out[warpid][e] * WG[n]; // apply global scale
            
            // wb to global
            if (split) { // when splitK, atomicAdd in fp32
                atomicAdd((float*)Y + m * y_stride_m + n * y_stride_n, v);
            }
            else { // fp32 to fp16
                ((__half*)Y)[m * y_stride_m + n * y_stride_n] = __float2half(v);
            }
        }
        __syncwarp();
    }
}

template <int BM, int BN, int NW, typename S>
void launch(torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor g, torch::Tensor y,
            int split_k, int group_size) {
    int M = x.size(0), K = x.size(1), N = w.size(0);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, split_k);
    nvfp4_gemm_kernel<BM, BN, NW, S><<<grid, NW * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), w.data_ptr<uint8_t>(), (const S*)s.data_ptr(),
        g.data_ptr<float>(), y.data_ptr(), M, N, K, x.stride(0), x.stride(1), w.stride(0),
        w.stride(1), s.stride(0), s.stride(1), y.stride(0), y.stride(1), group_size);
}

template <typename S>
void dispatch(torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor g, torch::Tensor y,
              int split_k, int block_m, int group_size) {
    if (block_m == 16) launch<16, 64, 4, S>(x, w, s, g, y, split_k, group_size);
    else if (block_m == 64) launch<64, 128, 4, S>(x, w, s, g, y, split_k, group_size);
    else launch<128, 128, 8, S>(x, w, s, g, y, split_k, group_size);
}

void nvfp4_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor g, torch::Tensor y,
                int64_t split_k, int64_t block_m, int64_t group_size) {
    TORCH_CHECK(BK % group_size == 0, "BK vs group_size");
    x = x.to(torch::kBFloat16);
    g = g.to(torch::kFloat32).contiguous();
    if (s.scalar_type() == torch::kUInt8) dispatch<uint8_t>(x, w, s, g, y, split_k, block_m, group_size);
    else dispatch<__half>(x, w, s.to(torch::kFloat16), g, y, split_k, block_m, group_size);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("nvfp4_gemm", &nvfp4_gemm); }
