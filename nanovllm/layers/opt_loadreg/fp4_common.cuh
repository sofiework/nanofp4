// Shared helpers for the fp4 register-dequant kernels (gemm.cu, attn.cu).
//
// fp4 operands (NVFP4 weight / fp4 KV, e4m3 per-16 scales) are loaded from global STRAIGHT INTO REGISTERS and decoded
// into the mma.sync m16n8k16 fragment in place: no dequantised tile is ever written to shared memory. Shared memory
// holds only the 16-entry LUT (u32 per entry, 16 banks, conflict-free) and operands that need no dequant.
//
// The contraction (k) order inside each mma is permuted so a lane's nibbles are whole, contiguous bytes; the bf16
// operand on the other side is read in the same permuted order (a dot product doesn't care):
//   lane (g = lane / 4, t = lane % 4) owns a contiguous run of bytes of one fp4 row; mma j takes bytes 2j, 2j + 1:
//   logical k {2t, 2t+1} <- byte 2j (real k +4j, +4j+1), logical k {2t+8, 2t+9} <- byte 2j+1 (real k +4j+2, +4j+3)
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>

__device__ __forceinline__ void init_lut(uint32_t* lut) {           // E2M1 code -> bf16 bits
    if (threadIdx.x < 16) {
        const float m[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
        const int c = threadIdx.x;
        lut[c] = __bfloat16_as_ushort(__float2bfloat16((c & 8) ? -m[c & 7] : m[c & 7]));
    }
}

__device__ __forceinline__ uint32_t e4m3_bf16x2(uint32_t b) {         // low byte, e4m3 -> bf16 (exact), both halves
    __nv_fp8_e4m3 f; f.__x = (__nv_fp8_storage_t)(b & 0xFF);
    const uint32_t u = __bfloat16_as_ushort(__float2bfloat16(float(f)));
    return u | (u << 16);
}

__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

// low byte (two nibbles: k even, k odd) -> bf16x2, times the bf16x2 scale
__device__ __forceinline__ uint32_t dec(const uint32_t* lut, uint32_t byte, uint32_t s2) {
    return hmul2(lut[byte & 0xF] | (lut[(byte >> 4) & 0xF] << 16), s2);
}

// D[16x8] += A[16x16] B[16x8], bf16 in, fp32 acc
__device__ __forceinline__ void mma_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// streaming loads: read once, don't allocate in L1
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
