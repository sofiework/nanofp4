# NVFP4 KV cache — benchmark record (RTX 4090)

All numbers below come from two harnesses in this repo:

- `bench_paged_attn.py` — kernel microbenchmark of `nanovllm/layers/paged_attn.py`
- `bench_fp4_4090.py` — end-to-end engine benchmark (Qwen3-32B NVFP4 weights + NVFP4 KV)

Measured on the rental 4090 (sm_89). Correctness for every configuration below is covered by
`tests/test_paged_attn.py` (fp4 store bit-exact vs the torch reference, fp4 read vs dequant-SDPA
1.4e-7, head_dim 128/80, decode + varlen + GQA + non-contiguous block tables).

---

## 1. Setup

### Hardware / software
| item | value |
|---|---|
| GPU | RTX 4090, sm_89, 24 GB (23.52 GiB usable), peak DRAM BW **1008 GB/s** |
| kernels | Triton, `nanovllm/layers/paged_attn.py` (read + store) |
| clocks | warm (bench warms up 1.0 s before timing; an idle 4090 idles at 210 MHz vs 3105 MHz boost ≈ 2× slow if measured cold) |
| timing | CUDA events, median of 5–50 iterations, one `synchronize` per iteration |

### KV format (`fmt="fp4"`)
| item | value |
|---|---|
| element | E2M1 (NVFP4), 2 codes / byte |
| scale | one per 16 contiguous head_dim elements, amax/6 |
| scale dtype | fp32 → **fp8 e4m3** (clamped to [2⁻⁹, 448]; store kernel rounds the scale to e4m3 *before* encoding, so encoder and reader agree) |
| levels | single-level (no global second-level scale — that exists only on the weight side) |
| pool layout | `[2, layers, blocks, block_size, kv_heads, head_dim/2]` + scale `[…, head_dim/16]` |
| block size | 256 tokens |

### Attention read kernel
| item | value |
|---|---|
| grid | **(num_query_rows, num_kv_heads)** — one program per GQA group; the G = H/KVH query heads sharing a KV head ride in one `tl.dot`, so K/V is read once instead of G times |
| q tile | `[G_PAD=16, D]` (16 = `tl.dot` minimum M; G = 8 for Qwen3-32B) |
| token tile | `BLOCK_N = 32`, `num_stages = 2` (BLOCK_N=64 / 3 stages overflows the 100 KB smem limit) |
| math | q/K/V dequantized to fp32 in-loop, `tl.dot(..., input_precision="ieee")`, online softmax; in/out bf16 |
| dequant | arithmetic E2M1 decode (`nvfp4_gemm._e2m1_decode`), no LUT gather |
| paths covered | decode (1 query row/seq) and verify/prefill (many query rows/seq) — same kernel |

### Store kernel
Fixed grid `(num_tokens, num_kv_heads)` with `slot == -1` skipped in-kernel (no host-side boolean mask
→ no sync → the decode step stays **CUDA-graph capturable**).

### Model shape used for the microbenchmark
Qwen3-32B, TP1: **H = 64 query heads, KVH = 8 KV heads (G = 8), head_dim = 128, 64 layers**, paged
block 256 tokens.

### Metric definitions (important)
```
KV_BYTES = 2 * (D/2 + (D/16) * sizeof(scale))     # K+V, per (token, kv head)
         = 144 B  with e4m3 scale     |  192 B  with fp32 scale
BW_touch = sum(q_ctx) * H   * KV_BYTES / t        # logical/effective KV throughput
BW_uniq  = num_seqs * ctx * KVH * KV_BYTES / t    # distinct KV bytes = DRAM-side traffic
```
`BW_touch` counts the KV bytes **once per query head**. Before the GQA-packed grid this *was* the
traffic the programs issued; with the packed grid the kernel issues only `BW_uniq` (1/G = 1/8 of it),
so **`BW_touch` is now an effective-throughput figure, not achieved DRAM bandwidth.** Both are
reported below.

---

## 2. Kernel microbenchmark (`bench_paged_attn.py`)

Three kernel versions, same shapes, warm + A/B interleaved:

- **A** — per-query-head grid `(Nq, H)`, fp32 scale
- **B** — GQA-packed grid `(Nq, KVH)`, fp32 scale
- **C** — GQA-packed grid, **fp8 e4m3 scale** (current)

Times are the recorded medians; bandwidths and ratios are computed from them.

| shape | A `(Nq,H)` fp32 | B `(Nq,KVH)` fp32 | C `(Nq,KVH)` e4m3 | A→B | B→C | A→C |
|---|---|---|---|---|---|---|
| decode B=1, ctx=1k, Nq=1 | 650 µs | 539 µs | **295 µs** | 1.21× | 1.93× | 2.2× |
| decode B=8, ctx=4k, Nq=8 | 28.4 ms | 2.15 ms | **1.036 ms** | 13.2× | 1.92× | 27.4× |
| decode B=32, ctx=1k, Nq=32 | 30.4 ms | 1.13 ms | — | 26.9× | — | — |
| decode B=32, ctx=4k, Nq=32 | 122 ms | 4.22 ms | **1.643 ms** | 28.9× | 2.45× | 74× |
| prefill B=1, Nq=2048, ctx=2k | 2.12 s | 63 ms | **26.0 ms** | 33.7× | 2.42× | 81.5× |

B→C ratios use the fp32 baseline re-measured in the same session (570 µs / 1985 µs / 4024 µs / 62.9 ms).

### Bandwidth for the current kernel (C)
| shape | time | BW_touch (effective) | BW_uniq (DRAM) |
|---|---|---|---|
| decode B=1, ctx=1k | 295 µs | 32.0 GB/s | 4.0 GB/s |
| decode B=8, ctx=4k | 1.036 ms | 291 GB/s | 36.4 GB/s |
| decode B=32, ctx=4k | 1.643 ms | 735 GB/s | 91.9 GB/s |
| prefill Nq=2048, ctx=2k | 26.0 ms | 744 GB/s | 0.09 GB/s (KV fits in L2) |

Version A ran at **12–19 GB/s BW_touch** on every shape (spill-bound, K/V read G = 8 times);
version B at **23 GB/s (B=1) → 187–409 GB/s (batched/prefill)**.

**The 759 GB/s figure** (= 75% of the 4090's 1008 GB/s peak) is the maximum `BW_touch` observed
across the full 10-shape sweep (`B ∈ {1,8,32} × ctx ∈ {1k,4k,16k}` + prefill); the exact shape was
not logged, and the two largest cells recorded here compute to 735 and 744 GB/s. It is an
**effective** rate — the DRAM-side rate on those shapes is ~92 GB/s, because the GQA packing turns
7/8 of that traffic into register reuse. Re-run `python bench_paged_attn.py` to pin the exact cell.

### Where the kernel is *not* fast
At **B=1 decode the grid has only Nq·KVH = 8 programs** on 128 SMs → 32 GB/s effective, ~4 GB/s DRAM.
Batch and prefill shapes are the ones that reach 700+ GB/s effective. Split-KV (flash-decoding) is the
open lever for bs=1.

---

## 3. Memory / context accounting (Qwen3-32B, 64 layers × 8 KV heads × 128 head_dim)

| KV format | bytes per (token, kv head), K+V | KB / token | MB / 256-token block | ctx per GB |
|---|---|---|---|---|
| bf16 | 512 | 256 | 67.1 | 4.0k tok |
| NVFP4 + fp32 scale | 192 | 96 | 25.17 | 10.7k tok |
| **NVFP4 + e4m3 scale** | 144 | **72** | **18.87** | **14.2k tok** |

- e4m3 scale vs fp32 scale: −25% bytes → **+33% context** at any fixed memory budget.
- vs bf16: 0.5625 vs 2 bytes/element → **3.56× context** at equal memory.
- Measured in the engine at util 0.90: KV blocks **41 → 57** (+39%) = **14,592 tokens** of context.

Whole-model VRAM at that point (weights are NVFP4 with fp8 weight-scale): packed weights 14.53 GB +
weight scales 1.82 GB + embed 1.45 GB + lm_head 1.45 GB = **19.26 GB**, leaving the KV pool + CUDA
graph pool inside 23.52 GiB.

---

## 4. End-to-end (`bench_fp4_4090.py`, no_spec)

### Config
| item | value |
|---|---|
| model | `AngelSlim/Qwen3-32B_nvfp4` (packed NVFP4 checkpoint, weight-only dequant to fp16 in-GEMM) |
| weight scale | fp8 e4m3 (`weight_scale_fp8=True`) |
| KV | `kv_quant_target="fp4"`, e4m3 block scale |
| batch size | **1** (one sequence at a time; `max_num_seqs=8` only bounds graph capture) |
| context | `max_model_len=2048`, prompts are 4 chat-templated instructions (~30–40 tokens), `max_tokens=512` → decode runs at ctx ≈ 40–550 |
| chunking | `max_num_batched_tokens=256` |
| memory | `gpu_memory_utilization=0.90` |
| execution | `enforce_eager=False` → **CUDA-graph decode**; no speculative decoding |
| sampling | temperature 0.6, seed 0 |
| metric | decode tokens / decode wall time; ITL from per-token stamps; mean over the 4 prompts |

### Results (mean of 4 prompts)
| kernel version | tok/s | ITL p50 | ITL p99 | TTFT | KV block | KV blocks |
|---|---|---|---|---|---|---|
| A — per-q-head grid, fp32 scale | 10.31 | 100.8 ms | 113.1 ms | 456.6 ms | 25.17 MB | 41 |
| B — GQA-packed grid, fp32 scale | 12.05 | 82.9 ms | — | 207–265 ms (steady) | 25.17 MB | 41 |
| **C — GQA-packed grid, e4m3 scale** | **12.77** | **78.3 ms** | **82.4 ms** | not re-logged | **18.87 MB** | **57** |

A → C: **+24% decode throughput, −22% ITL p50, +39% KV capacity.**

Note the e2e gain is small next to the 27–81× kernel numbers because this bench is **bs=1 at short
context**, i.e. the 32 GB/s corner of §2; the batched shapes where the kernel gains 13–29× are not
exercised here. At bs=1 the decode step is dominated by the weight GEMV, not by paged attention.

---

## 5. Caveats / provenance

- The kernel numbers (§2) and the e2e numbers (§4 rows B, C) were measured on branch `quant`.
- Row A of §4 (10.31 tok/s) is the same branch before the grid change.
- Branch `kernel-opt-fp4-decode` carries a different set of optimizations (weight relayout, tiled
  prefill GEMM) and reports higher absolute decode (14.5–16.6 tok/s) with a per-q-head paged kernel;
  the two branches are not merged, so do not mix numbers across them.
- `BW_touch` vs `BW_uniq`: see §1. Quote 759 GB/s as *effective* KV throughput, not as achieved
  memory bandwidth.
