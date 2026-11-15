// variant of opt_loadreg/gemm.cu: decode GEMV with register double buffering (prefetch the next chunk group while
// computing this one), GEMV_DB_CHUNKS chunks per group.
// NVFP4 weight-only linear: fp4 weights are loaded straight into registers and dequantized into mma fragments.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "fp4_common.cuh"

// ---------------------------------------------------------------- decode GEMV (M <= 8)
#ifndef GEMV_DB_CHUNKS
#define GEMV_DB_CHUNKS 1
#endif
constexpr int GEMV_WARPS = 4, GEMV_SPLIT_K = 4, GEMV_CHUNKS_IN_FLIGHT = GEMV_DB_CHUNKS, GEMV_MIN_WARPS = 2048, GEMV_MAX_M = 8;

// each warp owns 16 weight rows; K_SPLITS warps of a block split K for the same rows; up to 8 tokens ride in
// the mma's 8 B columns
template <int K_SPLITS>
__global__ void __launch_bounds__(GEMV_WARPS * 32) gemv_kernel(const __nv_bfloat16* __restrict__ x,
                                                   const uint8_t* __restrict__ w_packed,
                                                   const uint8_t* __restrict__ w_scale,
                                                   const float* __restrict__ global_scale,
                                                   __nv_bfloat16* __restrict__ y, int M, int N, int K) {
    constexpr int ROW_GROUPS = GEMV_WARPS / K_SPLITS;
    __shared__ uint32_t lut[16];
    __shared__ float split_sums[GEMV_WARPS][16][GEMV_MAX_M];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, lane_grp = lane >> 2, lane_in_grp = lane & 3;
    init_lut(lut);
    __syncthreads();

    // this warp's rows and K range, and this lane's weight / scale pointers
    const int k_split = warp % K_SPLITS, row_base = (blockIdx.x * ROW_GROUPS + warp / K_SPLITS) * 16;
    const int row_bytes = K / 2, row_scales = K / 16, chunks_per_split = K / 128 / K_SPLITS;
    const int chunk_begin = k_split * chunks_per_split, chunk_end = chunk_begin + chunks_per_split;
    const uint8_t* w_top = w_packed + (size_t)(row_base + lane_grp) * row_bytes + 16 * lane_in_grp;
    const uint8_t* w_bot = w_top + (size_t)8 * row_bytes;
    const uint8_t* scale_top = w_scale + (size_t)(row_base + lane_grp) * row_scales + 2 * lane_in_grp;
    const uint8_t* scale_bot = scale_top + (size_t)8 * row_scales;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    // issue the weight / scale loads of one group of GEMV_CHUNKS_IN_FLIGHT chunks
    auto load_group = [&](int chunk, uint4 (&wq_top)[GEMV_CHUNKS_IN_FLIGHT], uint4 (&wq_bot)[GEMV_CHUNKS_IN_FLIGHT],
                          uint32_t (&sc_top)[GEMV_CHUNKS_IN_FLIGHT], uint32_t (&sc_bot)[GEMV_CHUNKS_IN_FLIGHT]) {
        #pragma unroll
        for (int u = 0; u < GEMV_CHUNKS_IN_FLIGHT; ++u)
            if (chunk + u < chunk_end) {
                wq_top[u] = ld_stream128(w_top + (size_t)(chunk + u) * 64);
                wq_bot[u] = ld_stream128(w_bot + (size_t)(chunk + u) * 64);
                sc_top[u] = *reinterpret_cast<const uint16_t*>(scale_top + (chunk + u) * 8);
                sc_bot[u] = *reinterpret_cast<const uint16_t*>(scale_bot + (chunk + u) * 8);
            }
    };
    // double buffering: the first chunk group in registers
    uint4 wq_top[GEMV_CHUNKS_IN_FLIGHT], wq_bot[GEMV_CHUNKS_IN_FLIGHT];
    uint32_t sc_top[GEMV_CHUNKS_IN_FLIGHT], sc_bot[GEMV_CHUNKS_IN_FLIGHT];
    load_group(chunk_begin, wq_top, wq_bot, sc_top, sc_bot);

    // loop over this warp's K chunk groups: prefetch the next group, then dequantize and multiply this one
    for (int chunk = chunk_begin; chunk < chunk_end; chunk += GEMV_CHUNKS_IN_FLIGHT) {
        // issue the next group's weight / scale loads now; they land while this group is computed below
        uint4 next_wq_top[GEMV_CHUNKS_IN_FLIGHT], next_wq_bot[GEMV_CHUNKS_IN_FLIGHT];
        uint32_t next_sc_top[GEMV_CHUNKS_IN_FLIGHT], next_sc_bot[GEMV_CHUNKS_IN_FLIGHT];
        if (chunk + GEMV_CHUNKS_IN_FLIGHT < chunk_end)
            load_group(chunk + GEMV_CHUNKS_IN_FLIGHT, next_wq_top, next_wq_bot, next_sc_top, next_sc_bot);
        // then compute each loaded chunk
        #pragma unroll
        for (int u = 0; u < GEMV_CHUNKS_IN_FLIGHT; ++u)
            if (chunk + u < chunk_end) {
                // x is the B operand: lane group i carries token i, groups past the last token stay zero
                uint32_t x_frag[16] = {};
                if (lane_grp < M) {
                    const uint4* x_vec = reinterpret_cast<const uint4*>(
                        x + (size_t)lane_grp * K + (chunk + u) * 128 + 32 * lane_in_grp);
                    // unpack the x vectors into fragment registers
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint4 v = __ldg(x_vec + i);
                        x_frag[4 * i] = v.x; x_frag[4 * i + 1] = v.y; x_frag[4 * i + 2] = v.z; x_frag[4 * i + 3] = v.w;
                    }
                }
                const uint32_t s_top[2] = {e4m3_bf16x2(sc_top[u]), e4m3_bf16x2(sc_top[u] >> 8)};
                const uint32_t s_bot[2] = {e4m3_bf16x2(sc_bot[u]), e4m3_bf16x2(sc_bot[u] >> 8)};
                const uint32_t words_top[4] = {wq_top[u].x, wq_top[u].y, wq_top[u].z, wq_top[u].w};
                const uint32_t words_bot[4] = {wq_bot[u].x, wq_bot[u].y, wq_bot[u].z, wq_bot[u].w};
                // loop over the chunk's mma steps: dequantize weight bytes into an A fragment, multiply with x
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t bytes_top = words_top[j >> 1] >> (16 * (j & 1));
                    const uint32_t bytes_bot = words_bot[j >> 1] >> (16 * (j & 1));
                    const uint32_t a_frag[4] = {dec(lut, bytes_top, s_top[j >> 2]), dec(lut, bytes_bot, s_bot[j >> 2]),
                                                dec(lut, bytes_top >> 8, s_top[j >> 2]),
                                                dec(lut, bytes_bot >> 8, s_bot[j >> 2])};
                    mma_bf16(acc, a_frag, x_frag[2 * j], x_frag[2 * j + 1]);
                }
            }
        // swap buffers: the prefetched group becomes the current one
        #pragma unroll
        for (int u = 0; u < GEMV_CHUNKS_IN_FLIGHT; ++u) {
            wq_top[u] = next_wq_top[u]; wq_bot[u] = next_wq_bot[u]; sc_top[u] = next_sc_top[u]; sc_bot[u] = next_sc_bot[u];
        }
    }
    // write the outputs (one per weight row and token): directly, or after summing the K-split warps through smem
    if (K_SPLITS == 1) {
        const float gscale_top = global_scale[row_base + lane_grp], gscale_bot = global_scale[row_base + lane_grp + 8];
        // each lane holds two tokens of its two rows
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int tok = 2 * lane_in_grp + c;
            if (tok < M) {
                y[(size_t)tok * N + row_base + lane_grp] = __float2bfloat16(acc[c] * gscale_top);
                y[(size_t)tok * N + row_base + lane_grp + 8] = __float2bfloat16(acc[2 + c] * gscale_bot);
            }
        }
    } else {
        *reinterpret_cast<float2*>(&split_sums[warp][lane_grp][2 * lane_in_grp]) = make_float2(acc[0], acc[1]);
        *reinterpret_cast<float2*>(&split_sums[warp][lane_grp + 8][2 * lane_in_grp]) = make_float2(acc[2], acc[3]);
        __syncthreads();
        if (k_split == 0) {
            // loop over the block's (row, token) outputs: add up the partial sums of the warps that share these rows
            for (int e = lane; e < 16 * GEMV_MAX_M; e += 32) {
                const int row = e / GEMV_MAX_M, tok = e % GEMV_MAX_M;
                if (tok >= M) continue;
                float sum = 0.f;
                #pragma unroll
                for (int i = 0; i < K_SPLITS; ++i) sum += split_sums[warp + i][row][tok];
                y[(size_t)tok * N + row_base + row] = __float2bfloat16(sum * global_scale[row_base + row]);
            }
        }
    }
}

// ---------------------------------------------------------------- prefill GEMM (M > 1)
constexpr int TILE_TOKENS = 128, TILE_FEATURES = 128, CHUNK_K = 64, GEMM_WARPS = 8, GEMM_STAGES = 3;
constexpr int X_STAGE_BYTES = TILE_TOKENS * CHUNK_K * 2;
constexpr int Y_STRIDE = TILE_FEATURES + 8;

// async 16-byte global -> smem copy, zero-filled past the last row
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(gmem), "r"(valid ? 16 : 0));
}

// block = 128 tokens x 128 features; warps split the features, so each weight is dequantized by one warp only
__global__ void __launch_bounds__(GEMM_WARPS * 32, 2)
gemm_kernel(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ w_packed,
            const uint8_t* __restrict__ w_scale, const float* __restrict__ global_scale,
            __nv_bfloat16* __restrict__ y, int M, int N, int K) {
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ uint32_t lut[16];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, lane_grp = lane >> 2, lane_in_grp = lane & 3;
    init_lut(lut);
    const int tok_base = blockIdx.x * TILE_TOKENS, block_feat = blockIdx.y * TILE_FEATURES;
    const int warp_feat = block_feat + warp * 16;
    const int row_bytes = K / 2, row_scales = K / 16, num_chunks = K / CHUNK_K;

    // copy one x tile into a smem stage, swizzled
    auto load_x = [&](int stage, int chunk) {
        // each thread copies a few 16-byte pieces of the tile
        #pragma unroll
        for (int i = 0; i < TILE_TOKENS * 8 / (GEMM_WARPS * 32); ++i) {
            const int copy_idx = tid + i * GEMM_WARPS * 32, tok = copy_idx >> 3, piece = copy_idx & 7;
            const bool in_range = tok_base + tok < M;
            cp_async16(smem + stage * X_STAGE_BYTES + tok * 128 + ((piece ^ (tok & 7)) << 4),
                       x + (size_t)(in_range ? tok_base + tok : 0) * K + chunk * CHUNK_K + piece * 8, in_range);
        }
    };
    // start loading the first x tiles of the pipeline
    #pragma unroll
    for (int stage = 0; stage < GEMM_STAGES - 1; ++stage) {
        if (stage < num_chunks) load_x(stage, stage);
        asm volatile("cp.async.commit_group;");
    }

    // this lane's weight / scale pointers, and the first weight chunk in registers
    const uint8_t* w_top = w_packed + (size_t)(warp_feat + lane_grp) * row_bytes + 8 * lane_in_grp;
    const uint8_t* w_bot = w_top + (size_t)8 * row_bytes;
    const uint8_t* scale_top = w_scale + (size_t)(warp_feat + lane_grp) * row_scales + lane_in_grp;
    const uint8_t* scale_bot = scale_top + (size_t)8 * row_scales;

    // fetch weight0, scale0 - prefetch for double buffering
    uint2 wq_top = ld_stream64(w_top), wq_bot = ld_stream64(w_bot);
    uint32_t sc_top = scale_top[0], sc_bot = scale_bot[0];

    // dequantize 4 weight bytes of each row (half a chunk) into two A fragments
    auto dequant_half = [&](uint32_t words_top, uint32_t words_bot, uint32_t s_top, uint32_t s_bot,
                            uint32_t (&a_frag0)[4], uint32_t (&a_frag1)[4]) {
        a_frag0[0] = dec(lut, words_top, s_top);       a_frag0[1] = dec(lut, words_bot, s_bot);
        a_frag0[2] = dec(lut, words_top >> 8, s_top);  a_frag0[3] = dec(lut, words_bot >> 8, s_bot);
        a_frag1[0] = dec(lut, words_top >> 16, s_top); a_frag1[1] = dec(lut, words_bot >> 16, s_bot);
        a_frag1[2] = dec(lut, words_top >> 24, s_top); a_frag1[3] = dec(lut, words_bot >> 24, s_bot);
    };

    float acc[16][4] = {};
    __syncthreads();

    // dequant pipeline prologue: the first half of chunk 0
    uint32_t a_frag0[4], a_frag1[4];
    dequant_half(wq_top.x, wq_bot.x, e4m3_bf16x2(sc_top), e4m3_bf16x2(sc_bot), a_frag0, a_frag1);

    // loop over the K chunks: keep the pipelines moving, dequantize this chunk's weights, multiply with x
    for (int chunk = 0; chunk < num_chunks; ++chunk) {
        // wait for this chunk's x tile, then start loading a later one into the freed stage
        asm volatile("cp.async.wait_group %0;" :: "n"(GEMM_STAGES - 2));
        __syncthreads();
        if (chunk + GEMM_STAGES - 1 < num_chunks) load_x((chunk + GEMM_STAGES - 1) % GEMM_STAGES, chunk + GEMM_STAGES - 1);
        asm volatile("cp.async.commit_group;");

        // double buffering: prefetch the next weight chunk into registers while this one is computed
        uint2 next_wq_top = wq_top, next_wq_bot = wq_bot;
        uint32_t next_sc_top = sc_top, next_sc_bot = sc_bot;
        if (chunk + 1 < num_chunks) {
            // issue the next chunk's weight / scale loads
            next_wq_top = ld_stream64(w_top + (chunk + 1) * 32); next_wq_bot = ld_stream64(w_bot + (chunk + 1) * 32);
            next_sc_top = scale_top[(chunk + 1) * 4]; next_sc_bot = scale_bot[(chunk + 1) * 4];
        }
        const uint8_t* x_tile = smem + (chunk % GEMM_STAGES) * X_STAGE_BYTES;
        const uint32_t s_top = e4m3_bf16x2(sc_top), s_bot = e4m3_bf16x2(sc_bot);

        // loop over the two halves of the chunk's weight bytes: dequantize the next half while this half's mmas run
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            // the next half: this chunk's second half, or the first half of the prefetched next chunk
            uint32_t next_a_frag0[4], next_a_frag1[4];
            if (half == 0) dequant_half(wq_top.y, wq_bot.y, s_top, s_bot, next_a_frag0, next_a_frag1);
            else dequant_half(next_wq_top.x, next_wq_bot.x, e4m3_bf16x2(next_sc_top), e4m3_bf16x2(next_sc_bot),
                              next_a_frag0, next_a_frag1);

            // loop over the token tiles: reuse the dequantized fragments, x fragments read from smem
            #pragma unroll
            for (int tok_tile = 0; tok_tile < 16; ++tok_tile) {
                const uint4 x_frag = *reinterpret_cast<const uint4*>(
                    x_tile + (tok_tile * 8 + lane_grp) * 128 + (((2 * lane_in_grp + half) ^ lane_grp) << 4));
                mma_bf16(acc[tok_tile], a_frag0, x_frag.x, x_frag.y);
                mma_bf16(acc[tok_tile], a_frag1, x_frag.z, x_frag.w);
            }
            // swap fragments: the next half becomes the current one
            #pragma unroll
            for (int i = 0; i < 4; ++i) { a_frag0[i] = next_a_frag0[i]; a_frag1[i] = next_a_frag1[i]; }
        }
        // swap buffers: the prefetched chunk becomes the current one
        wq_top = next_wq_top; wq_bot = next_wq_bot; sc_top = next_sc_top; sc_bot = next_sc_bot;
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();

    // transpose the accumulators through smem into [token][feature] order
    __nv_bfloat16* y_tile = reinterpret_cast<__nv_bfloat16*>(smem);
    const float gscale_top = global_scale[warp_feat + lane_grp], gscale_bot = global_scale[warp_feat + lane_grp + 8];
    const int feat = warp * 16 + lane_grp;

    // loop over the token tiles, writing this lane's outputs
    #pragma unroll
    for (int tok_tile = 0; tok_tile < 16; ++tok_tile) {
        const int tok = tok_tile * 8 + 2 * lane_in_grp;
        y_tile[tok * Y_STRIDE + feat] = __float2bfloat16(acc[tok_tile][0] * gscale_top);
        y_tile[(tok + 1) * Y_STRIDE + feat] = __float2bfloat16(acc[tok_tile][1] * gscale_top);
        y_tile[tok * Y_STRIDE + feat + 8] = __float2bfloat16(acc[tok_tile][2] * gscale_bot);
        y_tile[(tok + 1) * Y_STRIDE + feat + 8] = __float2bfloat16(acc[tok_tile][3] * gscale_bot);
    }
    __syncthreads();
    
    // coalesced store of the output tile, each thread a few 16-byte vectors
    #pragma unroll
    for (int i = 0; i < TILE_TOKENS * 16 / (GEMM_WARPS * 32); ++i) {
        const int copy_idx = tid + i * GEMM_WARPS * 32, tok = copy_idx >> 4, vec = copy_idx & 15;
        if (tok_base + tok < M)
            *reinterpret_cast<uint4*>(y + (size_t)(tok_base + tok) * N + block_feat + vec * 8) =
                *reinterpret_cast<const uint4*>(y_tile + tok * Y_STRIDE + vec * 8);
    }
}

// ---------------------------------------------------------------- binding
// y = x W^T: GEMV for up to 8 tokens, GEMM otherwise
torch::Tensor linear(torch::Tensor x, torch::Tensor w_packed, torch::Tensor w_scale, torch::Tensor global_scale) {
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && x.is_contiguous() && x.dim() == 2, "x: contiguous bf16 [M, K]");
    TORCH_CHECK(w_packed.scalar_type() == torch::kUInt8 && w_scale.scalar_type() == torch::kUInt8 &&
                w_packed.is_contiguous() && w_scale.is_contiguous() && global_scale.scalar_type() == torch::kFloat32 &&
                global_scale.is_contiguous(), "w_packed / w_scale: contiguous uint8 (e4m3 view), global_scale: fp32");
    const int M = x.size(0), K = x.size(1), N = w_packed.size(0);
    TORCH_CHECK(w_packed.size(1) * 2 == K && w_scale.size(1) == K / 16 && K % 128 == 0 && N % TILE_FEATURES == 0,
                "shape");
    auto y = torch::empty({M, N}, x.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    auto x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    auto y_ptr = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    auto w_ptr = w_packed.data_ptr<uint8_t>();
    auto s_ptr = w_scale.data_ptr<uint8_t>();
    auto g_ptr = global_scale.data_ptr<float>();
    if (M <= GEMV_MAX_M) {
        // no K split when there are already enough warps to fill the GPU
        if (N / 16 >= GEMV_MIN_WARPS)
            gemv_kernel<1><<<N / (16 * GEMV_WARPS), GEMV_WARPS * 32, 0, stream>>>(x_ptr, w_ptr, s_ptr, g_ptr, y_ptr, M, N, K);
        else {
            TORCH_CHECK((K / 128) % GEMV_SPLIT_K == 0, "K must split evenly into GEMV_SPLIT_K parts");
            gemv_kernel<GEMV_SPLIT_K><<<N / (16 * GEMV_WARPS / GEMV_SPLIT_K), GEMV_WARPS * 32, 0, stream>>>(
                x_ptr, w_ptr, s_ptr, g_ptr, y_ptr, M, N, K);
        }
        return y;
    }
    const int smem = GEMM_STAGES * X_STAGE_BYTES;
    static bool smem_attr_set = false;
    if (!smem_attr_set) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        smem_attr_set = true;
    }
    gemm_kernel<<<dim3((M + TILE_TOKENS - 1) / TILE_TOKENS, N / TILE_FEATURES), GEMM_WARPS * 32, smem, stream>>>(
        x_ptr, w_ptr, s_ptr, g_ptr, y_ptr, M, N, K);
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("linear", &linear); }
