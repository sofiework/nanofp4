# KV cache quantization: KL vs bf16 KV

Qwen3-32B with NVFP4 weights (identical across configs); KV in bf16 (reference P), FP8, or NVFP4.
Teacher-forced: every reference token, prompt included, is fed as a 1-token decode step, so every
attention read comes from the stored cache. Per position: KL(P_bf16 || Q_x) over the full vocab,
top-1 agreement, and NLL of the next reference token.
10 sequences x 16384 tokens = 163840 positions per config.

![method](../../../diagram/kv_kl_flow.png)

## Results

Each column is one quantization step measured against its own full-precision reference:
- **NVFP4 weights**: KL(bf16 weights || NVFP4 weights), both with bf16 KV (the baseline, see below).
- **FP8 KV / NVFP4 KV**: KL(bf16 KV || quantized KV), both with NVFP4 weights.

| metric | NVFP4 weights (bf16 KV) | FP8 KV | NVFP4 KV |
|---|---|---|---|
| mean KL | 6.781e-02 | 6.517e-03 | 4.519e-02 |
| mean KL vs weights | 1.00x | 0.10x | 0.67x |
| median KL | 3.355e-03 | 2.792e-04 | 3.104e-03 |
| p99 KL | 1.064e+00 | 7.501e-02 | 5.912e-01 |
| max KL | 1.324e+01 | 2.645e+01 | 2.449e+01 |
| top-1 agreement | 93.05% | 97.99% | 94.04% |

Mean KL per domain:

| domain | n | NVFP4 weights | FP8 KV | NVFP4 KV |
|---|---|---|---|---|
| code | 4 | 4.225e-02 | 5.716e-03 | 3.075e-02 |
| doc | 3 | 1.420e-01 | 1.089e-02 | 8.578e-02 |
| reasoning | 3 | 2.769e-02 | 3.215e-03 | 2.384e-02 |

Mean NLL of the next reference token (nats; last position excluded):

| bf16 weights, bf16 KV | NVFP4 weights, bf16 KV | NVFP4 weights, FP8 KV | NVFP4 weights, NVFP4 KV |
|---|---|---|---|
| 0.7032 | 0.7436 | 0.7483 | 0.7779 |

(The weight run measured 0.7438 for NVFP4 weights + bf16 KV, matching the KV run's 0.7436.)

Per sequence (mean KL):

| sequence | domain | NVFP4 weights | FP8 KV | NVFP4 KV |
|---|---|---|---|---|
| code_numpy_lib | code | 6.576e-02 | 6.353e-03 | 4.588e-02 |
| code_transformers_gen | code | 3.000e-02 | 3.827e-03 | 2.442e-02 |
| doc_moby_dick | doc | 1.089e-01 | 1.065e-02 | 7.876e-02 |
| doc_pride_and_prejudice | doc | 1.198e-01 | 1.029e-02 | 8.180e-02 |
| reason_logic | reasoning | 2.759e-02 | 4.282e-03 | 2.793e-02 |
| code_torch_nn | code | 4.880e-02 | 5.896e-03 | 3.250e-02 |
| doc_origin_of_species | doc | 1.973e-01 | 1.172e-02 | 9.676e-02 |
| reason_math | reasoning | 2.661e-02 | 2.415e-03 | 1.927e-02 |
| code_triton_lang | code | 2.444e-02 | 6.789e-03 | 2.021e-02 |
| reason_code | reasoning | 2.889e-02 | 2.947e-03 | 2.431e-02 |

![KL by position](kl_by_position.png)

Error bars: ±1 std across sequences of the per-sequence 1K-bucket mean; no lower whisker where std >= mean (log axis).

## Findings

- **NVFP4 KV costs about 7x the KL of FP8 KV** (mean 4.5e-2 vs 6.5e-3). Top-1 agreement is 94.0% vs 98.0%.
  Next-token NLL rises by 0.005 nats with FP8 and 0.034 nats with NVFP4.
- **Domain:** long prose (Gutenberg books) is hit hardest, reasoning traces least. Code is in between.
- **Position:** both curves drift up slowly with context and have no cliff up to 16K. Read off the plot,
  FP8 goes from about 3e-3 (first 1K) to 1.4e-2 (last 1K), and NVFP4 from about 3e-2 to 6e-2.
- **The largest KL values are copy failures.** The bf16 reference is nearly certain of a token that
  repeats an identifier from earlier context (`left_slice = _` -> `slice`, `_semantic=_` -> `semantic`).
  With quantized KV the model confidently predicts something else, so KL ≈ -log Q(token) ≈ 20+ nats.
  - FP8 has only 12 positions with KL > 5, yet the top 0.1% of positions carry 26% of its total KL: a heavy tail.
  - NVFP4 has 40 such positions, but its top 0.1% carry only 11%: the error is spread across all tokens.
  - Details: [largest_kl_positions.txt](largest_kl_positions.txt).
- **KL at t=0 is not 0** (1e-3 to 6e-3). At the first step, attention sees only the current token, so its
  output is that token's own quantized V.
- **Determinism check passed:** with `NVFP4_SPLIT_K=1`, KL(bf16 || second bf16 pool) is exactly 0 and top-1 is
  100%, so every KL above comes from KV quantization alone.

## Setup details and deviations from the spec

- **FP8 KV is test-only** (`benchmarks/kv_kl/fp8_kv.py`): e4m3 codes with one fp32 scale per (token, kv head),
  scale = amax / 448. On read it dequantizes to bf16 and calls the same paged flash_attn decode as the bf16
  reference. The shipped kernels are untouched.
- **NVFP4 KV is the shipped path**: `store_kv_quant` + `paged_attn`, with a per-16 e4m3 block scale.
- **Reference sequences** (`benchmarks/kv_kl/refs/`, token ids):
  - 4 code: concatenated source files of torch `nn/modules`, transformers `generation`, triton `language`,
    and numpy `lib`.
  - 3 docs: Pride and Prejudice, Moby Dick, and On the Origin of Species, from Project Gutenberg.
  - 3 reasoning: sampled once with bf16 KV, thinking mode, T=0.6, seed 0.
  - The math and logic prompts are 587 and 655 tokens, not 1K; both traces are still inside `<think>` at 16K.
  - `reason_code` (1022-token prompt) hit EOS at token 9019; it was sampled with `ignore_eos`, so the last
    ~7.4K tokens are post-EOS text. Its KL is in line with the other two reasoning traces.
- **Hardware:** PACE-ICE RTX PRO 6000 Blackwell MIG 2g.48gb slices, because whole H100/H200 cards never got
  scheduled. This only affects speed, not values. The run was split into independent shards
  (`per_token_shard*.npz`): 0of2a = shard 0/2 batch 0; 0of2b = doc_pride_and_prejudice + reason_logic;
  1of4; 3of4.

## Files

- Code: `benchmarks/kv_kl/` (`bench_kv_kl.py`, `fp8_kv.py`, `make_refs.py`, `plot_kv_kl.py`).
- Spec and plan: `kv_quant_kl_plan.md`.
- Flow diagram: `diagram/kv_kl_flow.svg` / `.png`.
- Raw per-token data: `per_token_shard*.npz`, with keys `kl_fp8`, `kl_fp4`, `top1_fp8`, `top1_fp4`,
  `nll_bf16`, `nll_fp8`, `nll_fp4`, `names`, `domains`.

## Baseline: weight quantization (added 2026-12-03)

The "NVFP4 weights" column: KL(P_bf16 weights || Q_NVFP4 weights), both with bf16 KV, same 10 refs and the same
teacher-forced decode (`benchmarks/kv_kl/bench_w_kl.py --mode joint`, H200, `NVFP4_SPLIT_K=1`).
Raw data: `benchmarks/results/kv_kl_weights/`. The plot above covers the KV columns only.
