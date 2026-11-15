// Decode (M = 1) NVFP4 GEMV y = x W^T with register dequant straight into the mma.sync A fragment.
// W: uint8 [N, K/2] (low nibble = even k), e4m3 scale [N, K/16], fp32 global scale [N]; x bf16 [K]; y bf16 [N].
//
// Each warp owns 16 weight rows (the mma M dim); x is the B operand (n8, only column 0 real, lanes g == 0).
// Per 128-k chunk a lane (g = lane / 4, t = lane % 4) loads 16 contiguous bytes of rows g and g + 8
// (ld.global.nc.L1::no_allocate, 128-bit), i.e. real k [32t, 32t + 32) of the chunk. The k order inside an
// mma is permuted -- the dot product doesn't care, x is read in the same order:
//   mma j (0..7) of the chunk, A reg {row, k 2t..2t+1} <- byte 2j  (real k 32t + 4j + 0, 1)
//                              A reg {row, k 2t+8..9}  <- byte 2j+1 (real k 32t + 4j + 2, 3)
// so one mma never straddles a scale group: bytes 0..7 are group 2t, bytes 8..15 group 2t + 1.
// Nibble -> bf16 through a 16-entry smem LUT (u32 per entry, 16 banks, conflict-free), times the e4m3 scale
// (exact in bf16) with __hmul2. Nothing else goes through shared memory and the loop has no barrier.
// KS warps of a block split K for the same 16 rows (smem reduce at the end); U chunks are loaded before
// any is decoded, so a warp keeps U x 1 KB of weight in flight.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

__device__ __forceinline__ uint4 ld_stream(const void* p) {
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t e4m3x1_to_bf16x2(uint32_t b) {
    __nv_fp8_e4m3 f; f.__x = (__nv_fp8_storage_t)b;
    __nv_bfloat16 h = __float2bfloat16(float(f));
    uint32_t u = __bfloat16_as_ushort(h);
    return u | (u << 16);
}

__device__ __forceinline__ uint32_t dec(const uint32_t* lut, uint32_t byte, uint32_t s2) {
    uint32_t v = lut[byte & 0xF] | (lut[(byte >> 4) & 0xF] << 16);
    __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&v), *reinterpret_cast<__nv_bfloat162*>(&s2));
    return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float e2m1(int c) {
    const float m[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (c & 8) ? -m[c & 7] : m[c & 7];
}

template <int KS, int U>
__global__ void __launch_bounds__(128) gemv_fp4_mma(const __nv_bfloat16* __restrict__ x,
                                                    const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                    const float* __restrict__ wg, __nv_bfloat16* __restrict__ y,
                                                    int N, int K) {
    constexpr int RG = 4 / KS;                       // 16-row groups per block
    __shared__ uint32_t lut[16];
    __shared__ float red[4][16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    if (tid < 16) lut[tid] = __bfloat16_as_ushort(__float2bfloat16(e2m1(tid)));
    __syncthreads();

    const int rg = warp / KS, ks = warp % KS;
    const int row0 = (blockIdx.x * RG + rg) * 16;    // host asserts N % (16 * RG) == 0
    const int KB = K / 2, KG = K / 16, per = K / 128 / KS, c_begin = ks * per, c_end = c_begin + per;
    const uint8_t* w0 = w + (size_t)(row0 + g) * KB + 16 * t;
    const uint8_t* w1 = w0 + (size_t)8 * KB;
    const uint8_t* s0p = ws + (size_t)(row0 + g) * KG + 2 * t;
    const uint8_t* s1p = s0p + (size_t)8 * KG;
    const __nv_bfloat16* xp = x + 32 * t;

    float c[4] = {0.f, 0.f, 0.f, 0.f};
    for (int cb = c_begin; cb < c_end; cb += U) {
        uint4 wa[U], wb[U];
        uint32_t sa[U], sb[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (cb + u < c_end) {
                wa[u] = ld_stream(w0 + (size_t)(cb + u) * 64);
                wb[u] = ld_stream(w1 + (size_t)(cb + u) * 64);
                sa[u] = *reinterpret_cast<const uint16_t*>(s0p + (cb + u) * 8);
                sb[u] = *reinterpret_cast<const uint16_t*>(s1p + (cb + u) * 8);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (cb + u < c_end) {
                uint32_t xv[16];
                if (g == 0) {
                    const uint4* xq = reinterpret_cast<const uint4*>(xp + (cb + u) * 128);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint4 v = __ldg(xq + i);
                        xv[4 * i] = v.x; xv[4 * i + 1] = v.y; xv[4 * i + 2] = v.z; xv[4 * i + 3] = v.w;
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 16; ++i) xv[i] = 0u;
                }
                const uint32_t sc0[2] = {e4m3x1_to_bf16x2(sa[u] & 0xFF), e4m3x1_to_bf16x2(sa[u] >> 8)};
                const uint32_t sc1[2] = {e4m3x1_to_bf16x2(sb[u] & 0xFF), e4m3x1_to_bf16x2(sb[u] >> 8)};
                const uint32_t ra[4] = {wa[u].x, wa[u].y, wa[u].z, wa[u].w};
                const uint32_t rb[4] = {wb[u].x, wb[u].y, wb[u].z, wb[u].w};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t wa16 = ra[j >> 1] >> (16 * (j & 1));      // bytes 2j, 2j+1 of row g
                    const uint32_t wb16 = rb[j >> 1] >> (16 * (j & 1));      // ... of row g + 8
                    const uint32_t s0 = sc0[j >> 2], s1 = sc1[j >> 2];
                    uint32_t a[4] = {dec(lut, wa16 & 0xFF, s0), dec(lut, wb16 & 0xFF, s1),
                                     dec(lut, (wa16 >> 8) & 0xFF, s0), dec(lut, (wb16 >> 8) & 0xFF, s1)};
                    mma_bf16(c, a, xv[2 * j], xv[2 * j + 1]);
                }
            }
        }
    }
    // column 0 of D: lanes t == 0 hold rows g (c[0]) and g + 8 (c[2])
    if (KS == 1) {
        if (t == 0) {
            y[row0 + g] = __float2bfloat16(c[0] * wg[row0 + g]);
            y[row0 + g + 8] = __float2bfloat16(c[2] * wg[row0 + g + 8]);
        }
    } else {
        if (t == 0) { red[warp][g] = c[0]; red[warp][g + 8] = c[2]; }
        __syncthreads();
        if (ks == 0 && lane < 16) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < KS; ++i) s += red[warp + i][lane];
            y[row0 + lane] = __float2bfloat16(s * wg[row0 + lane]);
        }
    }
}

template <int KS, int U>
static void launch(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& ws, const torch::Tensor& wg,
                   torch::Tensor& y, int N, int K) {
    constexpr int RG = 4 / KS;
    TORCH_CHECK(N % (16 * RG) == 0 && (K / 128) % KS == 0, "N / K not divisible for KS");
    gemv_fp4_mma<KS, U><<<N / (16 * RG), 128, 0, c10::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w.data_ptr<uint8_t>(), ws.data_ptr<uint8_t>(),
        wg.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), N, K);
}

torch::Tensor gemv(torch::Tensor x, torch::Tensor w, torch::Tensor ws, torch::Tensor wg, int64_t ks, int64_t u) {
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.numel() == x.size(-1), "x: bf16 [1, K]");
    TORCH_CHECK(w.scalar_type() == torch::kUInt8 && ws.scalar_type() == torch::kUInt8 && w.is_contiguous() &&
                ws.is_contiguous(), "w / ws: contiguous uint8 (scale as a uint8 view of e4m3)");
    const int N = w.size(0), K = w.size(1) * 2;
    TORCH_CHECK(K % 128 == 0 && ws.size(1) == K / 16, "K % 128, scale shape");
    auto y = torch::empty({1, N}, x.options());
#define L(A, B) if (ks == A && u == B) { launch<A, B>(x, w, ws, wg, y, N, K); return y; }
    L(1, 2) L(1, 4) L(1, 8) L(2, 2) L(2, 4) L(4, 2) L(4, 4)
#undef L
    TORCH_CHECK(false, "unsupported (ks, u)");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("gemv", &gemv); }
