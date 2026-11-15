# CLAUDE.md

## Communication style
- Concise, no filler
- Write in English only (this file, answers, and reports)
- Technical terms stay in English
- Answer the user's questions in one sentence unless the user says NNN

## Working rules
- Only make decisions the user explicitly stated; do not decide *how to implement* on your own
- The user keeps moving forward; my job is to track progress and keep the Progress section below updated

## Current focus: NVFP4 Inference on Pre-Blackwell consumer GPU
Speculative decoding is dropped until further notice (keep the code, do not work on / optimize / bench it).
- [NVFP4 Quantization for bf16 Tensor Core] Inference framework that fits Qwen3-32B-NVFP4 on a single
  24GB RTX 4090; custom Triton GEMM kernel for prefill GEMM and split-K decode with CUDA-graph capture.
  Weights dequantize to bf16 with arithmetic NVFP4 conversion instead of LUT gather. Max context ~16K
  tokens, prefill ~800 tok/s, decode ITL ~80ms.
- [NVFP4 KV Cache Quantization] NVFP4 KV cache quantization; custom paged-attention Triton kernel that
  stores KV in NVFP4 and dequantizes in-loop for bf16 attention -> ~3.6x context vs naive bf16 KV cache
  under an equal memory budget.

## Roadmap
1. mixbatch — done
2. priority scheduling — done
3. kv cache quantization — in progress (step 1: draft-dtype fake-quant + vLLM study)
4. speculative decoding — dropped until further notice
(single-GPU serving; KV offload to CPU was evaluated and judged not worth it for 0.6B, skipped)

## mixbatch design decisions (user-decided)
- Keep prefill/decode kernels separate (PD kernels separate, not fused)
- Use CUDA graphs
- Use iteration-level scheduling
- Run strategy: two independent forwards (decode via CUDA graph, prefill via varlen), concat the
  results. Not a true mixbatch — only iteration-level co-scheduling

## Progress
(bench scripts live in benchmarks/, their outputs in benchmarks/results/, nsys profiles in benchmarks/prof/)
- mixbatch: iteration-level scheduling, two independent decode/prefill forwards (decode via CUDA
  graph, prefill via varlen), PD kernels separate — done
- priority scheduling: done
  - SamplingParams.priority (0=batch/1=standard/2=premium); Sequence gained priority + arrival_time
  - Scheduler._pick_waiting selects seq by (started, effective_priority, -arrival_time)
  - _priority() = min(base + wait//D, max_priority): aging promotes a starving seq one tier every
    priority_deadline seconds (starvation guard); D <= 0 disables aging
  - bench_priority.py (3060Ti, 400 req) + prio_sweep.md / prio_deadline.md
- scheduler simulation (2026-08-14, Qwen3-1.7B on the 4090): mixbatch merged into priority-3tier so
  one branch has chunked prefill + continuous batching + 3 SLO tiers + aging; full metric set
  (queueing delay / TTFT / TPOT / max-ITL / E2E percentiles per tier + per-iteration queue depth,
  batch size, KV utilization, preemption rate). See sched_sim_results.md + bench_sched_sim.py
  - 500 requests, prompts 200-6000 tok (avg 1730), 512 out, tiers 10/30/60, open-loop Poisson;
    KV 631 blocks = 161k tokens; lambda_sat 3.97 req/s (2034 out tok/s)
  - premium p99 TTFT vs FCFS: -39% @0.8x sat, -56% @1.0x, **-93% @1.2x** (14168 -> 965 ms);
    throughput (1994 vs 1993 tok/s) and TPOT unchanged -> priority is pure reordering
  - aging step D must match the backlog delay: @1.6x sat (backlog ~40s) D=5/15 collapse to FCFS,
    **D=40 restores tiering (-96%, 37785 -> 1464 ms)** with P0 max queueing bounded at +16%;
    D>=80 == aging off (premium wins, batch unbounded)
  - internals: mixbatch fires on 99.7% of prefill iterations; knee at 4.0-4.8 req/s (matches
    lambda_sat); above 4 req/s KV util pins at 100% and preemption rises to 19/1k iters ->
    **KV capacity, not max_num_seqs, is the binding cap under overload**
  - engine additions: Sequence.first_scheduled_time/num_preemptions, Scheduler.total_preemptions/
    total_blocked_admissions, LLMEngine.iter_log/req_log, BlockManager.reset_cache (cold prefix
    cache between arms — without it later arms prefilled only the tail of each prompt)
- speculative decoding — n-gram milestone done (2026-07-02), EAGLE-3 in progress:
  - All shared machinery working: verify forward (prepare_verify, varlen path) / greedy accept-reject
    (postprocess_spec) / KV rollback (hash_blocks + num_cached_tokens rollback) / scheduler 1+k
  - n-gram results (Qwen3-1.7B, k=4, greedy, 3060Ti): 1.14x speedup, accept_len 1.17, lossless pass
    see nanovllm_ngram_benchmark.md + nanovllm_baseline.jsonl
  - Reference baseline: real vLLM EAGLE3 (AngelSlim/Qwen3-1.7B_eagle3, k=2): 1.52x, accept_len 1.72
    see vllm_vanilla_eagle3_benchmark.md + vllm_baseline.jsonl
  - EAGLE-3: in progress, swapping the proposer (ngram -> eagle3 head), machinery reused
    writeup: eagle3_writeup.md (algorithm/decisions + tradeoffs); impl tutorial: eagle3_impl_guide.md
    Decisions all fixed: k=2 / paged KV +1 layer / explicitly change forward to return aux /
    standalone Eagle3Proposer (utils/eagle3.py)
    Impl progress (per eagle3_impl_guide.md): Step 1 qwen3.py aux extraction — done (user wrote it);
    Step 2 utils/eagle3.py Eagle3Midlayer+Eagle3Proposer — done (Claude wrote it, imports fine, not
    yet integrated);
    Steps 1-4 all complete, integration PASS (2026-07-08):
    - Integration fixed 2 bugs: llm_engine propose block was in the wrong branch (else instead of the
      spec branch); under eagle3 capture_cudagraph crashed (model returns a tuple) -> ModelRunner
      forces enforce_eager
    - smoke: accept_len 1.65-1.79 (including the chunked-prefill path); lossless: token-by-token vs
      ngram at the same seed, 400 tokens with only 1 divergence, verified as a near-tie in bf16
      (top-2 gap = 0.25 = 1 ulp @ 45.5), not a bug
    Step 5 bench done (2026-07-08): 1.34x (31.6 -> 42.4 tok/s), accept_len 1.70, lossless pass
    accept_len matches real-vLLM EAGLE3 (1.70 vs 1.71, same k=2); the speedup gap (1.34 vs 1.52)
    comes from the engine layer (draft loop does a CPU sync every step / no batching / fully eager)
    see nanovllm_eagle3_benchmark.md + nanovllm_eagle3.jsonl — EAGLE-3 milestone done
- kv cache quantization + NVFP4 weights — real kernels DONE, verified locally (2026-07-22):
  - fake-quant stage (Step 0/0b) done: draft KV quant is free (accept unchanged), only target KV
    costs accept (fp8 -1.6%, fp4 -6.6%); NVFP4 weights -5%; full fp4 stack accept ~1.6.
    See fp4_spec_4090_plan.md
  - Goal shifted: run ~30B (Qwen3-32B) on a single 4090 = nvfp4 weights + fp4/fp8 KV + EAGLE-3.
    Reference: AdaLLM (BenChaliah/NVFP4-on-4090-vLLM), port its fp16 kernel-mode dequant GEMM
  - Decisions (user): weight-only NVFP4 dequant (packed weights resident + dequant to fp16 inside the
    GEMM, no fp4 TC) / KV read path full (both decode and varlen use the real quant kernel, no
    dequant-to-temp)
  - Implementation (Claude wrote, all verified locally on 3060Ti):
    - Weights: layers/nvfp4_gemm.py (fused GEMM + quantize/dequant) + quant.py + linear.py
      kernel-mode (uint8 weight + fp16 per-group scale, global scale_2 folded into the per-group
      scale so merged qkv/gate_up stay correct) + loader.py (reads AngelSlim keys
      .weight/.weight_scale/.weight_scale_2; also supports packing a bf16 ckpt on the fly)
    - KV: layers/paged_attn.py (torch quant-store matching fake_quant_kv + unified dequant-in-loop
      paged read kernel covering decode/verify/prefill) + attention.py routing + model_runner
      allocating the quant pool + scales
    - Validation: GEMM vs dequant-matmul 3e-4; paged kernel bf16 exact 2e-7 / fp4 5e-4; 1.7B full
      stack (nvfp4 + fp4 KV + eagle3) coherent; non-quant path byte-exact, no regression
  - 4090-only leftovers (impossible on sm_86): download the packed nvfp4 ckpt / the fp8-read kernel
    only compiles on sm_89 / perf tuning / output-quality eval. See fp4_spec_4090_plan.md "Residual".
    bench_fp4_4090.py already points at the nvfp4 ckpt, just copy it to the 4090 and run
  - VRAM fit (2026-07-23, measured on 4090): 32B weights 21.09G (packed 15.6 + fp16 scale 3.9 + tied
    embed 1.5), nearly filling the 24G 90% line -> num_kvcache_blocks <= 0 assert fires; the eagle3
    head does not fit. Two fixes (Claude wrote, verified on sm_86, byte-exact, no regression):
    (1) max_num_batched_tokens default 16384 -> the warmup 16384-token prefill OOMs; bench set to 2048
    (2) fp8_e4m3 weight scale (weight_scale_fp8=True): per-group scale fp16 -> fp8 (the ckpt's native
        dtype, lossless), saves ~2G; the global scale_2 is split into a per-output vector multiplied
        inside the GEMM (handles merged qkv/gate_up). Weights -> 19.1G, eagle3 fits. AdaLLM confirms
        this is the native format (it instead upcasts to fp16 and wastes memory), and AdaLLM has no
        dense-32B data point (its ceiling is Gemma3-27B @ 19.83G). 4090-only leftover: Triton fp8
        e4m3 GEMM load (sm_89)
  - fp8 GEMM scale load (4090, user wrote 7cd8bf9): Triton cannot .to(fp16) an fp8_e4m3 tensor
    directly -> needs S_ptr.to(pointer_type(uint8)) + s.to(float8e4nv, bitcast=True).to(fp16)
    (sm_89 only). Claude later factored this into _load_scale(SCALE_FP8 constexpr): fp8 goes through
    the bitcast, fp16 loads directly (restores sm_86 local validation + weight_scale_fp8=False)
  - 32B first run (4090): the fp8 stack works but is **very slow** — no_spec 1.7 tok/s / itl 589ms /
    ttft ~990ms. Diagnosis: decode is a dequant GEMV; at M=1 the plain kernel's grid is only
    N/BLOCK_N programs (most SMs idle) + LUT gather + tl.dot wasted at M=1. A 3060Ti microbench shows
    nvfp4 reads 4x less data than fp16 yet is 7x slower -> **compute/latency bound, not purely BW
    bound**. Claude added a split-K GEMV kernel (M<=64, atomic-add fp32, env
    NVFP4_SPLIT_K/GEMV_MAX_M tunable, SPLIT_K=1 or GEMV_MAX_M=0 disables it) + bench_nvfp4_gemm.py.
    Correctness verified on sm_86 (rel < 5e-4, full stack coherent); the actual speedup needs the
    user to measure on the 4090 + sweep SPLIT_K. May still need a GEMV-shaped kernel (drop the
    wasted tl.dot) or an fp8-TC prefill
  - decode perf iterations (measured on 4090):
    (1) split-K GEMV: decode BW 32 -> 120 GB/s, SPLIT_K=8 is optimal
    (2) arithmetic E2M1 decode (no LUT gather): decode ratio drops to ~1.0x vs fp16 (parity, GEMM
        solved); no_spec 1.7 -> 5.4 tok/s. But of the 183ms ITL only ~66ms is GEMM, ~117ms is eager
        overhead
    (3) CUDA graph for nvfp4 + fp4-KV decode (Claude wrote): required (a) changing the fp4 KV store
        from boolean-mask torch to a fixed-grid triton kernel (skip -1 in-kernel, no host sync ->
        capturable); (b) relaxing model_runner enforce_eager (nvfp4 + fp4KV is capturable; only
        eagle3 tuple + fp8KV stay eager); (c) bench with enforce_eager=False + max_num_seqs=8.
        Pitfall: the store kernel assumes head_dim is contiguous, but decode k/v are qkv-split views
        -> must .contiguous(). Verified locally on 1.7B: graph 19 -> 32.9 tok/s = 1.73x, coherent,
        all correctness tests pass. fp8-KV store is still boolean-mask torch (not capturable, fp8
        stays eager)
  - 32B no_spec results (4090): 1.7 -> 5.4 (arithmetic decode) -> **10.3 tok/s** (CUDA graph, 6x
    total), ITL 101ms, steady TTFT ~215-270ms. Decode is at parity with AdaLLM (Gemma3-27B 13.6 ->
    ~11.5 scaled). prefill/TTFT is still 3-5x vs fp16 (no fp8-TC yet). vs H100+fp8 ~5-7x slower
    (mostly the 3.3x BW gap; fp8 does not fit in 24G)
  - eagle3 fit + draft KV head_dim mismatch (Claude wrote):
    (1) fit: head ~1.7G + an extra KV layer -> needs util 0.95 + batched 256 to fit (KV budget
        +1.13G, 47 blocks); model_runner allocate_kv_cache prints a memory breakdown
        (total/used/peak/current/budget/block/blocks)
    (2) draft KV head_dim mismatch bug: the single uniform KV pool was sized by the target head_dim
        (Qwen3-32B = 128), but the AngelSlim eagle3 draft head has head_dim=80 (eagle3.py reads
        cfg head_dim) -> the draft store view crashes. 1.7B never exposed it because target and draft
        head_dim are both 128. Fix: allocate_kv_cache gives the draft its own pool (make_pool, using
        proposer.midlayer's d_kvh/d_hd), sharing nb with the target pool (same block_table). Kernels
        need no change (store/read take head_dim from the tensor). Verified on 1.7B: both pool paths
        coherent, accept 1.49
    (3) But draft head_dim=80 is non-pow2 -> triton tl.arange requires pow2 -> the fp4 store/read
        kernels crash. Fix: pad the head_dim dimension to next_pow2 (NB_POW2 / D_POW2) + mask (no-op
        at head_dim=128, no regression). head_dim 80/128 store+read roundtrip vs torch ref
        rel ~2.5e-3; 1.7B eagle3 accept 1.51, no regression
  - paged_attn.py rewrite (2026-08-12, 4090; Claude wrote, user specified naming/comment convention):
    231 -> 199 lines, fp8-KV fully removed (fmt is now only ""/"fp4", kv_quant_target="fp8" now
    asserts), dead code deleted (_quant_fp4_kv/_paged_grid), the bf16 branch kept only as a test
    reference. Read kernel LUT gather -> reuses nvfp4_gemm._e2m1_decode (arithmetic), bit-identical
    - New tests/test_paged_attn.py (pure python, no pytest): fp4 store vs torch ref **bit-exact**
      (== fake_quant_kv, head_dim 128/80) / bf16 read vs SDPA 7e-8 / fp4 read vs dequant-SDPA 1.4e-7 /
      slot=-1 skip / decode + varlen + GQA + non-contiguous block ids. All PASS
    - The tests caught 2 real bugs: (a) when merging the address arithmetic I used the global tok
      instead of token-in-block (reads across blocks were wrong); (b) _fp4_pack's x/scale used triton
      `/` (~1 ulp loose), which pushed values landing exactly on a grid midpoint over the boundary ->
      switching to libdevice.div_rn made the codes match torch bucketize exactly (÷6.0 keeps `/`,
      since a constant divide folds to a reciprocal multiply on both sides)
    - perf (bench_paged_attn.py, 4090 warm + interleaved): new vs old kernel 1.13-1.34x,
      bit-identical; of which arithmetic vs LUT is 1.10x (bs1-8) / 1.26x (bs32) / 1.31x (prefill)
    - Pitfall (documented in the comments): kernel spill is severe (regs=168/spills=2544); inlining
      the nibble select into _e2m1_decode (tl.where(...)) makes triton allocate only 40 regs ->
      spill 3066 -> **2.2x slower**. After changing the loop body, always re-run the bench
  - GQA-packed grid (2026-08-12, 4090; user specified the direction): grid (Nq, H) -> **(Nq, KVH)**,
    one program handles one GQA group's G=H/KVH q heads and reads K/V once (previously G times); the
    q tile [G_PAD >= 16, D] goes through tl.dot (input_precision="ieee" to keep fp32 precision),
    token tile BLOCK_N=32 (BLOCK_N=64 + 3 stages blows smem, 106KB > 100KB; the small tile also
    eliminated the spill), num_stages=2
    - correctness: the same unit tests all PASS, fp32 q/out vs SDPA max rel 7.6e-7 (same order as the
      old kernel)
    - perf vs the per-q-head kernel (4090, warm + interleaved A/B, Qwen3-32B shape
      H=64/KVH=8/D=128/block 256):
      | shape                  | (Nq,H)  | (Nq,KVH) | speedup |
      | decode B=1  ctx=1k     | 650us   | 539us    | 1.21x   |
      | decode B=8  ctx=4k     | 28.4ms  | 2.15ms   | 13.2x   |
      | decode B=32 ctx=1k     | 30.4ms  | 1.13ms   | 26.9x   |
      | decode B=32 ctx=4k     | 122ms   | 4.22ms   | 28.9x   |
      | prefill Nq=2048 ctx=2k | 2.12s   | 63ms     | 32x     |
    - BW_touch 13-20 -> 187-410 GB/s (4090 peak ~1008); three compounding reasons: KV read once
      instead of 8 times / tl.dot uses tensor cores instead of scalar FMA / the small tile no longer
      spills
    - New bottleneck at bs=1: the grid is only Nq*KVH=8 programs (128 SMs mostly idle), BW only
      22-26 GB/s -> split-KV (flash-decoding, implemented on the kernel-opt-fp4-decode branch) is now
      the right next step
    - e2e (bench_fp4_4090.py, Qwen3-32B nvfp4 + fp4 KV, bs=1, max_model_len=2048, batched 256):
      no_spec **10.3 -> 12.05 tok/s (+17%)**, ITL p50 **101 -> 82.9ms (-18%)**, TTFT steady
      ~207-265ms; eagle3 9.56 tok/s / accept 1.65 / 0.79x vs no_spec (still eager, same conclusion as
      before: eagle3 is not worth it on 32B).
      Note bs=1 only gets the 1.21x tier; this bench does not measure the 13-29x batch gains
  - fp8 (e4m3) KV scale (2026-08-13, 4090): per-16-block scale fp32 -> e4m3, **single-level scale**
    (KV has no global scale_2 like weights do). The store kernel rounds the scale to e4m3 before
    encoding (otherwise the reader's scale differs from the encoding scale, up to 6% off per block);
    scale clamped to [2^-9, 448]; the kernel switches automatically on the scale tensor's dtype
    (SCALE_FP8), decided by model_runner when allocating the scale pool; fp8 uses a uint8 view +
    bitcast (sm_89 only)
    - KV 96 -> 72 KB/token (-25%), vs bf16 KV 0.5625 vs 2 B/elem = **3.56x context**
    - kernel perf improved another ~2x (more than the 25% byte saving: the fp32 scale was a second
      stream of 4B per 16 codes with poor locality):
      B=1 ctx1k 570 -> 295us / B=8 ctx4k 1985 -> 1036us / B=32 ctx4k 4024 -> 1643us /
      prefill 62.9 -> 26.0ms; **BW_touch 759 GB/s = 75% of 4090 peak**; relative to the original
      (Nq,H) + fp32 kernel that is 2.2x (bs1) to 82x (prefill)
    - correctness: unit tests gained an fp4/s8 case, all PASS; codes still bit-exact vs the torch ref,
      quantization error unchanged
    - e2e: no_spec **12.77 tok/s / ITL p50 78.3ms / p99 82.4ms** (vs the original baseline
      10.3 tok/s / 101ms = +24% / -22%); KV block 25.17 -> 18.87MB, blocks 41 -> 57 (+39% context)
  - two-level KV scale experiment (2026-08-13, 4090; copy-only, layers/paged_attn.py untouched):
    ported NVFP4's weight recipe (per-16 e4m3 block scale x per-tensor fp32 global g = amax/(6*448))
    to the KV cache. New files: layers/paged_attn_g2.py, tests/test_paged_attn_g2.py,
    bench_paged_attn_g2.py, capture_kv_32b.py + kv_quality_g2.py (real 32B KV capture + quality A/B)
    - g never enters the read loop: K's g folds into the softmax scale on q, V's into the epilogue
      -> read is a dead tie (ratio 0.998-1.003 over batch 1/8/32 x ctx 1k/4k/16k + prefill), store
      +2.5% (one extra div_rn + mul per 16-block). bytes/token, block bytes, KV blocks identical
      (the global is 512 B for the whole model vs an 18.87 MB block)
    - a pow2 g is BIT-IDENTICAL to single level (exact pow2 scaling commutes with the e4m3 round and
      with the fp32 dot) -> used as an exact plumbing test; g=None is byte-identical to paged_attn.py
    - real Qwen3-32B KV: K sits at s~0.5 with 0% subnormal (QK-norm bounds it) -> no effect; V in
      layers 0/1 is 47-58% subnormal (energy-weighted 15%) and 0.4-1.6% clamped -> two-level halves
      the worst-case block error (max rel 0.33 -> 0.17) but aggregate NRMSE ties (+-2%, best case
      L46 V -2.3%); read error L31 max_rel 0.26 -> 0.17, NRMSE -7%
    - synthetic magnitude sweep (what it is actually for): NRMSE 1lvl/2lvl = 0.095/0.095 at mag 1,
      0.126/0.095 at 1e-2, 0.282/0.095 at 1e-3, 1.000/0.095 at 1e-4 -> single level is only safe
      because Qwen3's KV happens to sit in e4m3's normal band; two-level is magnitude-independent
    - triton finding: `.to(tl.float8e4nv)` truncates the mantissa to fp16 precision BEFORE rounding
      to e4m3, so it disagrees with torch's `.to(float8_e4m3fn)` on ~0.4% of values (those just above
      an e4m3 midpoint). single level never trips it (amax/6 of a bf16 amax never lands in that
      band); dividing by an arbitrary g does. torch ref must emulate: (bits & ~0x1FFF) then cast
    - verdict: nothing to ship for Qwen3-32B (same bytes, same speed, same accuracy). It is insurance
      for models whose V magnitudes are small; the decision diagnostic is kv_quality_g2.py
  - nvfp4_gemm.py rewrite (2026-08-13, paged_attn.py naming/comment convention + block-pointer style):
    255 -> 232 lines, one kernel for both shapes. The duplicated gemv kernel is merged into
    _nvfp4_gemm_kernel (SPLIT_K == 1 -> single-shot block-ptr store, > 1 -> split-K atomic-add, which
    keeps explicit offsets since tl.atomic_add takes no block pointer); grid is now 3D
    (M tiles, N tiles, SPLIT_K) instead of a flat id; the dead LUT-gather path
    (_make_lut/_lut_on/_lut_cache) and the spec-decoding references in the docstrings are gone; kernel
    locals renamed (pid_* -> tile_m/tile_n/split_index, a/b_packed/base -> x_tile/w_bytes/w_unit,
    xs/wf/inf/ng -> w_unit/w_groups/in_features/num_groups)
    - tl.make_block_ptr / tl.advance loads each packed byte **once** ([BLOCK_K//2, BLOCK_N] tile, both
      nibbles decoded then interleaved back with join -> trans -> reshape); the old manual indexing
      (byte f // 2 per in-feature) read every byte twice. boundary_check + zero padding replaces the
      masks, and the per-group scale is loaded [BLOCK_K//GROUP_SIZE, BLOCK_N] and broadcast up
    - perf on 3060 Ti (warm, interleaved, K=2048 N=6144): **M=1/8 0.53x, M=64 0.49x (2x faster
      decode)**, M=256 1.11x, M=2048 1.22x (**prefill slower** — the per-K-tile interleave + broadcast
      layout conversions land on the dequant-bound path). Re-bench on the 4090, spill/layout behaviour
      is arch-specific, and TTFT is already the weak side there
    - accuracy unchanged: max_rel vs an fp32 dense matmul of the same dequantized weights matches the
      old kernel to 3 digits (2.27e-3 / 3.01e-3 / 3.05e-3 on the same cases). It is **not** bit-exact
      vs the old kernel (1-2 fp16 ulp, different tl.dot accumulation order)
    - the split-K path (M <= 64, i.e. every decode step) is **not bit-reproducible** run to run: fp32
      atomic order varies per launch, old-vs-old spread == old-vs-new spread (~1-2 fp16 ulp, 1.5e-2
      abs). Pre-existing, and it is why an e2e token-equality gate fails on the nvfp4 path — a near-tie
      logit flips and the continuation diverges. NVFP4_SPLIT_K=1 restores determinism
    - verified on 3060 Ti: quantize/dequant bit-identical, paged_attn tests still pass (it imports
      _e2m1_decode), 1.7B nvfp4 e2e coherent

## priority scheduling design (user-decided)
- Scenario: interactive fast vs batch normal, user picks fast/normal mode (tiered)
- Starvation guard for normal: a deadline floor (priority_deadline, config; on timeout normal -> fast)

## speculative decoding design (user-decided)
- A separate draft model does not work for 0.6B: the smallest Qwen3 is 0.6B, no usable smaller
  distill exists; the draft must be an order of magnitude cheaper than the target to pay off, and
  0.5B vs 0.6B is a net loss -> skipped
- Chose n-gram (prompt-lookup) + EAGLE, both have near-zero draft cost
- The shared machinery (verify forward / rejection sampling / KV rollback / scheduler) is common and
  only the proposer differs -> build the machinery with n-gram first, then swap in the EAGLE proposer
- verify forward reuses the existing varlen prefill path (attention.py block_tables branch,
  q_len = γ+1)
- Pitfalls: (1) variable-length verify goes eager first, do not put it in a CUDA graph; (2) rejected
  draft tokens need a KV rollback
- Rejection sampling guarantees the output distribution equals plain target decoding (lossless)
- LOC estimate: ~30 LOC specific to n-gram, ~200-250 LOC total to get it working; EAGLE adds ~50 LOC
  plus the head weights

## mixbatch benchmark conclusions (3060Ti + Qwen3-0.6B, bench_mixedbatch.py)
- The mixbatch advantage only shows up online (staggered arrival); offline one-shot loading is a tie
- Best config: chunk(max_num_batched_tokens)=2048 + rate=20 → ITL p99 -53% (227 -> 106ms), TTFT and
  throughput not hurt
- chunk=1024 / rate=50 is slightly worse (too high a rate saturates and degrades toward offline)
