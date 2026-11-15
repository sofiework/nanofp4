#!/usr/bin/env python3
"""e2e Qwen3-32B NVFP4 + fp4 KV on the 4090 with the fastest Triton kernels so far, CUDA-graph decode:
  attention: paged_attn_triton_fast.py (LUT E2M1 decode fused in the tile loop; prefill BM 32 BN 32 4 warps;
             decode split-KV 32 + merge kernel, BM 16 BN 64 4 warps)
  GEMM     : nvfp4_gemm.py (--gemm arith) or the LUT-decode ablation kernel (--gemm lut), decode split-K / tile
             set by estimate (gemm_decode_cfg.py)
opt_paged.md setup:
  prefill: 32 requests x 2048 random prompt tokens, max_tokens 1, max_num_batched_tokens 2048 (chunked prefill,
           one seq per step); TTFT per request from a common t0
  decode : batch 1; per ctx C a (C - 64)-token random prompt, then 64 decode steps ending at ctx C; ITL over them
flash_attn is not installed on the 4090: with paged_attn_impl="triton" + fp4 KV every attention read of a real request
goes through the Triton kernel; only the engine's KV-less warmup prefill calls flash_attn_varlen_func, served here by a
torch SDPA (flash backend) stand-in.
    python bench_e2e_4090.py --mode prefill --model M
    python bench_e2e_4090.py --mode decode --model M --ctx 1024 4096 16384
--impl cuda swaps both for the CUDA register-dequant stack (cuda_reg_stack.py: fp4_reg.cu + gemv_fp4_mma.cu);
--seqs N sets the prefill request count (1 = single-request TTFT, repeated --reps times).
"""
import argparse, json, statistics, sys, time, types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

if "flash_attn" not in sys.modules:
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        import torch.nn.functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel

        def _varlen(q, k, v, max_seqlen_q, cu_seqlens_q, max_seqlen_k, cu_seqlens_k, softmax_scale, causal,
                    block_table=None):
            assert block_table is None and causal, "SDPA stand-in: fresh causal prefill only (engine warmup)"
            o = torch.empty_like(q)
            rep = q.shape[1] // k.shape[1]
            cq, ck = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
            for i in range(len(cq) - 1):
                qs = q[cq[i]:cq[i + 1]].transpose(0, 1)[None]
                ks = k[ck[i]:ck[i + 1]].repeat_interleave(rep, 1).transpose(0, 1)[None]
                vs = v[ck[i]:ck[i + 1]].repeat_interleave(rep, 1).transpose(0, 1)[None]
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    o[cq[i]:cq[i + 1]] = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True,
                                                                        scale=softmax_scale)[0].transpose(0, 1)
            return o

        def _no_kvcache(*a, **k):
            raise RuntimeError("flash_attn_with_kvcache stubbed: expected the Triton paged-attn path")
        sys.modules["flash_attn"] = types.SimpleNamespace(flash_attn_varlen_func=_varlen,
                                                          flash_attn_with_kvcache=_no_kvcache)

import gemm_decode_cfg
import paged_attn_triton_fast
from nanovllm import LLM, SamplingParams

SEQS, PLEN, DECODE_STEPS = 32, 2048, 64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("prefill", "decode"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, nargs="+", default=[1024, 4096, 16384])
    ap.add_argument("--util", type=float, default=0.9)
    ap.add_argument("--out", default="")
    ap.add_argument("--gemm", choices=("arith", "lut"), default="arith")
    ap.add_argument("--impl", choices=("triton", "cuda"), default="triton")
    ap.add_argument("--seqs", type=int, default=SEQS)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()

    if a.impl == "cuda":
        import cuda_reg_stack
        cuda_reg_stack.install()
        print("impl: cuda register-dequant stack | gemv KS:", {n: cuda_reg_stack.gemv_ks(N) for n, N in
              (("qkv", 10240), ("o", 5120), ("gate_up", 51200), ("down", 5120))}, "| attn splits", cuda_reg_stack.SPLITS,
              flush=True)
    else:
        paged_attn_triton_fast.install()
        gemm_decode_cfg.install(a.gemm)
    if a.impl == "triton": print("decode GEMM split_k:", {n: gemm_decode_cfg.split_k(N, K) for n, N, K in
                                   (("qkv", 10240, 5120), ("o", 5120, 8192), ("gate_up", 51200, 5120), ("down", 5120, 25600))},
          "| gemm decode:", a.gemm, "| attn:", paged_attn_triton_fast.PREFILL, paged_attn_triton_fast.DECODE, flush=True)
    max_len = (max(a.ctx) if a.mode == "decode" else PLEN) + 256
    llm = LLM(a.model, max_model_len=max_len, max_num_batched_tokens=PLEN,
              max_num_seqs=a.seqs if a.mode == "prefill" else 1, kv_quant_target="fp4", paged_attn_impl="triton",
              weight_quant="nvfp4", weight_scale_fp8=True, gpu_memory_utilization=a.util, enforce_eager=False)
    vocab = llm.tokenizer.vocab_size
    gen = torch.Generator().manual_seed(0)
    rand_prompt = lambda n: torch.randint(0, vocab, (n,), generator=gen).tolist()
    meta = dict(gpu=torch.cuda.get_device_name(0), model=Path(a.model).name,
                kv_blocks=llm.model_runner.config.num_kvcache_blocks, block=llm.model_runner.config.kvcache_block_size)
    print("meta", meta, flush=True)

    def run(reqs):
        seqs = []
        for p, sp in reqs:
            llm.add_request(p, sp)
            seqs.append(llm.scheduler.waiting[-1])
        first, stamps, last = {}, [], 0
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        while not llm.is_finished():
            llm.step()
            now = time.perf_counter()
            for s in seqs:
                if s.seq_id not in first and s.num_completion_tokens:
                    first[s.seq_id] = (now - t0) * 1e3
            if len(seqs) == 1 and seqs[0].num_completion_tokens > last:
                last = seqs[0].num_completion_tokens
                stamps.append(now)
        return [first[s.seq_id] for s in seqs], stamps

    res = []
    if a.mode == "prefill":
        sp1 = SamplingParams(temperature=1e-6, max_tokens=1, ignore_eos=True)
        run([(rand_prompt(PLEN), sp1)])                                  # compile + warm
        ttft = []
        for _ in range(a.reps if a.seqs == 1 else 1):
            ttft += run([(rand_prompt(PLEN), sp1) for _ in range(a.seqs)])[0]
        r = dict(ttft_mean_ms=statistics.mean(ttft), ttft_p50_ms=statistics.median(ttft), ttft_first_ms=min(ttft),
                 ttft_last_ms=max(ttft), prefill_tok_s=a.seqs * PLEN / (max(ttft) / 1e3), seqs=a.seqs, ttft_all=ttft)
        res.append(r)
        print(f"[prefill {a.seqs} x 2048] TTFT mean {r['ttft_mean_ms']:.0f} p50 {r['ttft_p50_ms']:.0f} first {r['ttft_first_ms']:.0f} "
              f"last {r['ttft_last_ms']:.0f} ms  {r['prefill_tok_s']:.0f} tok/s", flush=True)
    else:
        run([(rand_prompt(64), SamplingParams(temperature=1e-6, max_tokens=32, ignore_eos=True))])   # warm
        for c in a.ctx:
            sp = SamplingParams(temperature=1e-6, max_tokens=DECODE_STEPS + 1, ignore_eos=True)
            ttft, stamps = run([(rand_prompt(c - DECODE_STEPS), sp)])
            itl = [(stamps[i] - stamps[i - 1]) * 1e3 for i in range(1, len(stamps))]
            r = dict(ctx=c, prompt=c - DECODE_STEPS, ttft_ms=ttft[0], itl_mean_ms=statistics.mean(itl),
                     itl_p50_ms=statistics.median(itl), itl_min_ms=min(itl), itl_max_ms=max(itl), steps=len(itl))
            res.append(r)
            print(f"[decode ctx {c}] prompt {c - DECODE_STEPS} TTFT {ttft[0]:.0f} ms | ITL mean {r['itl_mean_ms']:.2f} "
                  f"p50 {r['itl_p50_ms']:.2f} min {r['itl_min_ms']:.2f} max {r['itl_max_ms']:.2f} ms over {len(itl)} steps",
                  flush=True)
    if a.out:
        json.dump(dict(meta=meta, rows=res), open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
