// Naive NVFP4 weight-only GEMM -- chapter 0 of the optimization story.
//
// One thread per output element. No shared memory, no tensor cores, no split-K, no tiling:
// every thread walks the whole K dimension itself, pulling x and the packed weight straight
// from global memory and dequantizing scalar-by-scalar into an fp32 accumulator.
//
//   Y[m][n] = sum_k  x[m][k] * e2m1(W[n][k/2] nibble) * scale[n][k/group] * global_scale[n]
//
// Deliberately kept honest about the cost: the packed byte is re-read once per nibble and the
// group scale is re-read every k, because that is what "no optimization" looks like.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

__device__ __forceinline__ float e2m1_decode(uint32_t code) {
    uint32_t exp = (code >> 1) & 3, mant = code & 1;
    float mag = exp == 0 ? 0.5f * mant : (float)(1 << exp) * 0.5f * (1.0f + 0.5f * mant);
    return code & 8 ? -mag : mag;
}

__device__ __forceinline__ float load_scale(const uint8_t* p) {   // e4m3 via uint8 view
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(*p, __NV_E4M3)));
}
__device__ __forceinline__ float load_scale(const __half* p) { return __half2float(*p); }

template <typename S>
__global__ void naive_nvfp4_gemm_kernel(
    const __nv_bfloat16* X, const uint8_t* W, const S* WS, const float* WG, __half* Y,
    int M, int N, int K,
    int x_stride_m, int x_stride_k, int w_stride_n, int w_stride_k,
    int s_stride_n, int s_stride_k, int y_stride_m, int y_stride_n,
    int group_size) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;   // output column
    const int m = blockIdx.y * blockDim.y + threadIdx.y;   // output row
    if (m >= M || n >= N) return;

    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
        uint32_t byte = W[n * w_stride_n + (k >> 1) * w_stride_k];
        uint32_t code = (k & 1) ? (byte >> 4) : (byte & 0xF);          // odd k = high nibble
        float s = load_scale(WS + n * s_stride_n + (k / group_size) * s_stride_k);
        float xv = __bfloat162float(X[m * x_stride_m + k * x_stride_k]);
        acc += xv * e2m1_decode(code) * s;
    }
    Y[m * y_stride_m + n * y_stride_n] = __float2half(acc * WG[n]);
}

template <typename S>
void launch(torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor g, torch::Tensor y,
            int bx, int by, int group_size) {
    int M = x.size(0), K = x.size(1), N = w.size(0);
    dim3 block(bx, by);
    dim3 grid((N + bx - 1) / bx, (M + by - 1) / by);       // x = N (columns), y = M (rows)
    naive_nvfp4_gemm_kernel<S><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), w.data_ptr<uint8_t>(), (const S*)s.data_ptr(),
        g.data_ptr<float>(), (__half*)y.data_ptr(), M, N, K, x.stride(0), x.stride(1),
        w.stride(0), w.stride(1), s.stride(0), s.stride(1), y.stride(0), y.stride(1), group_size);
}

void naive_gemm(torch::Tensor x, torch::Tensor w, torch::Tensor s, torch::Tensor g, torch::Tensor y,
                int64_t bx, int64_t by, int64_t group_size) {
    x = x.to(torch::kBFloat16);
    g = g.to(torch::kFloat32).contiguous();
    if (s.scalar_type() == torch::kUInt8) launch<uint8_t>(x, w, s, g, y, bx, by, group_size);
    else launch<__half>(x, w, s.to(torch::kFloat16), g, y, bx, by, group_size);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("naive_gemm", &naive_gemm); }
