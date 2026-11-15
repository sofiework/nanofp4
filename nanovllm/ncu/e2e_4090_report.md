# e2e Qwen3-32B on RTX 4090 — fastest Triton kernels (2026-11-03)

Setup per `nanovllm/layers/opt_paged.md`: Qwen3-32B NVFP4 weights (AngelSlim/Qwen3-32B_nvfp4) + fp4 KV + e4m3
scale, CUDA-graph decode.

- attention — `benchmarks/paged_attn_ncu/paged_attn_triton_fast.py`: LUT E2M1 decode fused in the tile loop
  - prefill BM32 BN32 4 warps
  - decode BM16 BN64 4 warps, split-KV 32 + merge kernel
- GEMM decode split-K / tile set by estimate, no sweep (`benchmarks/paged_attn_ncu/gemm_decode_cfg.py`):
  BM16 × BN64 × BK64, 4 warps, 3 stages, split-K ≈ 4 programs / SM
  - qkv 4 (640 programs), o 8 (640), gate_up 1 (800), down 8 (640)
  - prefill GEMM keeps `nvfp4_gemm.py`'s own tiles

## Prefill — 32 requests × 2048 tokens, max_num_batched_tokens 2048, util 0.9

| metric | now | previous |
|---|---|---|
| TTFT, single 2048-token request | 2102 ms | — |
| TTFT mean / p50 | 34765 / 34752 ms | — |
| TTFT last (all 32 done) | 67455 ms | — |
| prefill throughput | **972 tok/s** | ~800 tok/s |

## Decode — batch 1, util 0.95; per ctx a (ctx − 64)-token prompt, then 64 decode steps ending at ctx

| ctx | ITL mean | ITL p50 | ITL min / max | prompt TTFT |
|---|---|---|---|---|
| 1024 | **76.73 ms** | 76.72 | 76.63 / 77.07 | 1125 ms |
| 4096 | **77.14 ms** | 77.11 | 76.98 / 77.77 | 4945 ms |
| 16384 | **78.57 ms** | 78.53 | 78.38 / 80.03 | 20383 ms |
| previous | 80 ms | — | — | — |

Max context: 106 KV blocks × 256 ≈ **27K tokens** at util 0.95 (previous ~16K).

## What improved

- **Attention no longer scales with ctx.** 1024 → 16384 adds only 1.8 ms of ITL, matching the kernel bench:
  split-KV takes 7 → 30 µs × 64 layers, vs 35 → 536 µs (≈ 34 ms at 16K) without splitting.
- **Prefill +22% (972 vs ~800 tok/s)** from the LUT decode at BM32/BN32. Attention is ~83 ms of each ~2.1 s
  2048-token chunk.
- **Context up to ~27K tokens** fits at util 0.95.

## What still needs optimizing

- **Decode is bound by the weight GEMMs.**
  - Each token streams ~17.8 GB (14.5 GB fp4 weights + 1.8 GB scales + 1.45 GB bf16 lm_head); at 77 ms that's
    ~230 GB/s, ~23% of the 4090's ~1 TB/s.
  - The decode GEMMs (arithmetic E2M1 decode, untuned tiles) are the next lever: a tile / split-K sweep, plus the
    LUT or e4m3 hardware-convert decode there.
- **Prefill is also GEMM-dominated.** A 2048-token chunk is ~131 TFLOP in ~2.1 s, ≈ 62 TFLOPS. Attention is ~4%.
- **Caveat:** flash-attn isn't installed on the 4090, so the engine's KV-less warmup prefill runs on a torch SDPA
  stand-in. It only affects the memory peak that sizes the KV cache, never a timed request.

Files, all in `benchmarks/paged_attn_ncu/`:
- `paged_attn_triton_fast.py`, `gemm_decode_cfg.py`, `bench_e2e_4090.py`, `check_fast.py`
- logs and JSON in `results/e2e_4090/`
