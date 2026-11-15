#!/usr/bin/env python3
"""opt_paged.md v2 end to end: Qwen3-32B NVFP4 weights + fp4 KV, paged_attn_impl="triton" (every attention
read, fresh prefill included, goes through paged_attn_triton.py), BM / BN / num_warps set via v2_cfg.

  prefill: 32 requests x 2048 random prompt tokens, max_tokens 1, max_num_batched_tokens 2048 -> each step
           is one whole seq; TTFT per request from a common t0. All prefill configs in one process (prefill
           is not graph-captured); each config first runs one untimed request so Triton compiles outside
           the measurement. Fresh random prompts per config, so the prefix cache never hits.
  decode : batch 1, 1-token prompt, decode to ctx 4096 (ignore_eos); ITL mean over the steps up to
           ctx 1024 / 2048 / 4096 == separate runs with those max ctx at bs=1. One process per (BN, warps)
           because the decode step is CUDA-graph captured at init.

    python bench_v2_e2e.py --mode prefill --model M --out p.json
    python bench_v2_e2e.py --mode decode --bn 64 --warps 4 --model M --out d.json
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

import v2_cfg
from nanovllm import LLM, SamplingParams

PREFILL = [(bm, bn, w) for bm in (16, 32, 64) for bn in (32, 64) for w in (4, 8)]
SEQS, PLEN, DECODE_CTX = 32, 2048, (1024, 2048, 4096)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("prefill", "decode"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bn", type=int, default=32)
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--nvfp4", type=int, default=1)
    a = ap.parse_args()

    v2_cfg.install()
    v2_cfg.set_cfg(BN=a.bn, warps=a.warps)
    wq = dict(weight_quant="nvfp4", weight_scale_fp8=True) if a.nvfp4 else {}
    llm = LLM(a.model, max_model_len=max(DECODE_CTX) + 256, max_num_batched_tokens=PLEN, max_num_seqs=SEQS,
              kv_quant_target="fp4", paged_attn_impl="triton", gpu_memory_utilization=a.util, **wq)
    group = llm.model_runner.config.hf_config.num_attention_heads // llm.model_runner.config.hf_config.num_key_value_heads
    vocab = llm.tokenizer.vocab_size
    gen = torch.Generator().manual_seed(0)
    sp1 = SamplingParams(temperature=1e-6, max_tokens=1, ignore_eos=True)
    meta = dict(gpu=torch.cuda.get_device_name(0), model=Path(a.model).name, group=group)
    res = []

    def run(reqs):
        seqs = []
        for p, sp in reqs:
            llm.add_request(p, sp)
            seqs.append(llm.scheduler.waiting[-1])
        first, stamps = {}, []
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        last = 0
        while not llm.is_finished():
            llm.step()
            now = time.perf_counter()
            for s in seqs:
                if s.seq_id not in first and s.num_completion_tokens:
                    first[s.seq_id] = (now - t0) * 1e3
            if len(seqs) == 1 and seqs[0].num_completion_tokens > last:
                last = seqs[0].num_completion_tokens
                stamps.append(now)
        return [first[s.seq_id] for s in seqs], stamps, seqs

    def rand_prompt(n):
        return torch.randint(0, vocab, (n,), generator=gen).tolist()

    if a.mode == "prefill":
        for bm, bn, w in PREFILL:
            v2_cfg.set_cfg(BN=bn, warps=w, rows=max(1, bm // group))
            try:
                run([(rand_prompt(PLEN), sp1)])                       # compile + warm
                ttft, _, _ = run([(rand_prompt(PLEN), sp1) for _ in range(SEQS)])
            except Exception as e:
                print(f"[prefill BM={bm} BN={bn} w={w}] FAILED {type(e).__name__}: {str(e).splitlines()[0][:100]}", flush=True)
                res.append(dict(BM=bm, BN=bn, warps=w, error=str(e)[:300]))
                llm.scheduler.waiting.clear()
                continue
            r = dict(BM=bm, BN=bn, warps=w, rows=max(1, bm // group), ttft_mean_ms=statistics.mean(ttft),
                     ttft_p50_ms=statistics.median(ttft), ttft_last_ms=max(ttft),
                     prefill_tok_s=SEQS * PLEN / (max(ttft) / 1e3))
            res.append(r)
            print(f"[prefill BM={bm} BN={bn} w={w}] TTFT mean {r['ttft_mean_ms']:.0f} p50 {r['ttft_p50_ms']:.0f} "
                  f"last {r['ttft_last_ms']:.0f} ms  {r['prefill_tok_s']:.0f} tok/s", flush=True)
    else:
        sp = SamplingParams(temperature=1e-6, max_tokens=max(DECODE_CTX) - 1, ignore_eos=True)
        run([([1], SamplingParams(temperature=1e-6, max_tokens=64, ignore_eos=True))])   # warm
        _, stamps, seqs = run([(rand_prompt(1), sp)])
        itl = [(stamps[i] - stamps[i - 1]) * 1e3 for i in range(1, len(stamps))]   # itl[i]: step at ctx i + 2
        r = dict(BN=a.bn, warps=a.warps, BM=16)
        for c in DECODE_CTX:
            xs = itl[:c - 2]
            r[f"itl_mean_ms_ctx{c}"] = statistics.mean(xs)
            r[f"itl_p50_ms_ctx{c}"] = statistics.median(xs)
            r[f"itl_last64_ms_ctx{c}"] = statistics.mean(xs[-64:])
        res.append(r)
        print(f"[decode BN={a.bn} w={a.warps}] " + "  ".join(
            f"ctx{c}: mean {r[f'itl_mean_ms_ctx{c}']:.2f} last64 {r[f'itl_last64_ms_ctx{c}']:.2f}" for c in DECODE_CTX),
            flush=True)
    json.dump(dict(meta=meta, rows=res), open(a.out, "w"), indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
