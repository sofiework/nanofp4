# KV Cache Quantization – KL Divergence Benchmark

## Request (verbatim from the user, 2026-12-02)

Goal: Measure how KV cache quantization affects model output quality, keeping weights fixed.

Setup

- Model: Qwen3-32B, NVFP4 weights (identical across all configs)
- KV configs: bf16 (reference), FP8, NVFP4
- Reference sequences: 10 sequences of about 16K tokens (1K prompt + 15K continuation, sampled once
  from the bf16-KV config at temp ≈ 0.6, or natural long text). Use a mix of domains, e.g. code,
  long documents, reasoning traces.

Procedure (teacher forcing)

- For each config, run token-by-token decode over the reference sequence. At every step, feed the
  reference token as input, never a sampled token.
- At each position t, record log_softmax(logits) over the full vocab.
- Compute per-token KL(P_bf16 ‖ Q_x) for x ∈ {FP8, NVFP4}.

Results

- Summary table: mean, median, p99, max KL, and top-1 agreement. Columns: bf16 vs FP8, bf16 vs NVFP4.
- Position plot: 1K-token buckets on the x-axis (16 buckets) and mean KL on the y-axis (log scale).
  One line for FP8 and one for NVFP4, with error bars showing variance across the 10 sequences.

## Plan (proposed, not yet approved)

### What the branch has today (read from the code)

- NVFP4 weights: `weight_quant="nvfp4", weight_scale_fp8=True` — same as `bench_fp4_4090.py`.
- NVFP4 KV: real path — `store_kv_quant` (E2M1 codes + per-16 e4m3 scale) + `paged_attn` read.
- FP8 KV: **no real kernel on this branch** — `store_kv_quant` asserts `fmt == "fp4"` (fp8 KV was
  removed in the 2026-08-12 rewrite). `utils/kv_quant.fake_quant_kv("fp8")` (e4m3, per-(token,head)
  scale) still exists.
- `ModelRunner.allocate_kv_cache` mounts one KV format for the whole model.

### Method

1. **Pure decode from position 0** (no prefill). Every token, prompt included, goes in as a 1-token
   decode step, so every attention read comes from the stored (quantized) cache. This also avoids the
   fresh-prefill path, which attends on fake-quant k/v with an fp32 scale rather than the e4m3 scale
   that is actually stored.
2. **All three configs in lockstep inside one process.** Load the weights once and allocate three KV
   pools: bf16, FP8 (fake-quant e4m3 values in a bf16 pool), and NVFP4 (real uint8 + e4m3 pool). At
   each step t, feed reference token x_t to all three, take the three logit rows, and compute
   `log_softmax`, KL(P_bf16‖Q_fp8), KL(P_bf16‖Q_fp4), and top-1 agreement in fp32 on the GPU. Store
   only the per-token scalars, never full-vocab log-probs: those would be 16K × 152K per sequence per
   config, about 50 GB for the bf16 reference alone.
3. **Batch B sequences per step**: one decode batch per config, with a CUDA graph per pool.
   KV memory per sequence at 16K tokens: bf16 4 GB + FP8 (bf16 storage) 4 GB + NVFP4 1.1 GB ≈ 9 GB;
   weights ≈ 19 GB → B≈7 on RTX PRO 6000 Blackwell 96 GB, all 10 on H200 141 GB.
4. Standalone driver that reuses `ModelRunner`'s model, loader and kernels. No engine or scheduler
   changes; `nvfp4_gemm.py` / `paged_attn.py` are not touched.
5. Set `NVFP4_SPLIT_K=1` so the decode GEMM is deterministic. Otherwise atomic-order noise
   (~1–2 fp16 ulp) would show up as KL > 0 even between identical configs. Sanity check: bf16 vs
   bf16 (a second bf16 pool) must give KL == 0.

### Reference sequences (10 × 16,384 tokens, Qwen3 tokenizer)

- 4 × code: long real source files / concatenated repo files.
- 3 × long documents: e.g. PG-19 books and long Wikipedia articles.
- 3 × reasoning traces: 1K-token math/logic prompt + 15K continuation, sampled once from the
  bf16-KV config (thinking mode, temp 0.6), then frozen to disk.

Saved as token ids (`refs/*.json`) so all configs see byte-identical inputs.

### Outputs (`benchmarks/results/kv_kl/`)

- `per_token.npz`: KL_fp8, KL_fp4, top1_fp8, top1_fp4 per (sequence, position).
- `summary.md`: the table (mean / median / p99 / max KL, top-1 agreement; columns bf16 vs FP8,
  bf16 vs NVFP4).
- `kl_by_position.png`: 16 × 1K buckets, log-y mean KL, FP8 and NVFP4 lines, error bars = spread
  across the 10 sequences.

### Files

- `benchmarks/kv_kl/make_refs.py`: builds and freezes the 10 reference sequences.
- `benchmarks/kv_kl/bench_kv_kl.py`: lockstep teacher-forced decode + KL.
- `benchmarks/kv_kl/plot_kv_kl.py`: summary table + position plot.

### Where it runs

PACE-ICE: ≥48 GB GPU with sm_89+ for the e4m3 scale. Edit on 3060 → commit → push → pull on ice → run;
results copied back to 3060. The 3060 (8 GB) cannot hold 32B.

### Open decisions (user)

1. FP8 KV: fake-quant on a bf16 pool (numerically equal to a real e4m3 per-token-head store), or
   restore a real fp8 store/read kernel first?
2. Branch: `quant_cuda` (current HEAD, superset of `quant`) or `quant`?
3. Reasoning traces: sample them from bf16 KV (as specified), or use natural text only?
