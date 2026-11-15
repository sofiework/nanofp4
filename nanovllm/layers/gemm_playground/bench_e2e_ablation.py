#!/usr/bin/env python3
"""End-to-end TTFT / ITL ablation: LUT vs arithmetic E2M1 decode, L40S only.

Same axis as bench_ablation.py, but measured through the whole serving loop instead of on a
single GEMM: Qwen3-32B NVFP4 weights + fp4 paged KV, bs=1, no speculation.

`nvfp4_gemm.py` is NOT edited. The swap is a one-attribute monkeypatch of the name
`nanovllm.layers.linear.nvfp4_linear`, bound to ablation_decode.nvfp4_linear with the decode
arm pinned -- every nvfp4 Linear in the model (qkv, o_proj, gate_up, down) routes through it.

Determinism, so the two arms do identical work:
  * temperature 1e-6 (SamplingParams forbids exactly 0) -> argmax in practice
  * ignore_eos + fixed max_tokens -> both arms emit exactly the same number of tokens, so the
    ITL samples are paired rather than merely comparable
One process per arm (a second LLM in-process re-inits the process group and strands VRAM);
the driver alternates arms across rounds so a drifting clock hits both equally.

    python bench_e2e_ablation.py --mode lut --model ~/scratch/nvfp4_e2e/Qwen3-32B_nvfp4 --out x.json
"""
import argparse, json, os, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))

PROMPTS = [
    ("code",  "Write a Python function that merges two sorted lists into one sorted list, with tests."),
    ("qa",    "Explain how a transformer attention mechanism works, step by step."),
    ("math",  "A train travels 60 km in 45 minutes. What is its average speed in km/h? Show your work."),
    ("story", "Write a short story about a lighthouse keeper who discovers a message in a bottle."),
]


def pct(xs, q):
    if not xs:
        return 0.0
    return statistics.quantiles(xs, n=100)[q - 1] if len(xs) > 1 else xs[0]


def patch(mode):
    """Point every nvfp4 Linear at the ablation kernel with one decode arm pinned."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import torch
    import ablation_decode as abl
    import nanovllm.layers.linear as linear_mod

    abl._lut_for(torch.device("cuda"))          # materialize the table before CUDA-graph capture

    def _patched(x, w_packed, w_scale, w_scale_2, bias, group_size):
        return abl.nvfp4_linear(x, w_packed, w_scale, w_scale_2, bias, group_size, decode=mode)

    assert hasattr(linear_mod, "nvfp4_linear"), "linear.py no longer binds nvfp4_linear"
    linear_mod.nvfp4_linear = _patched
    return abl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("arith", "lut", "stock"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--prompt-tokens", type=int, default=0,
                    help="if set, replace the prompt set with one synthetic prompt of about this "
                         "many tokens -- the only E2E shape whose prefill reaches large M")
    ap.add_argument("--max-num-batched-tokens", type=int, default=256,
                    help="chunked-prefill chunk size; this is what actually caps the GEMM's M, so "
                         "a long prompt needs it raised or prefill still runs at M=256")
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--eager", action="store_true", help="disable CUDA graphs")
    a = ap.parse_args()

    import torch
    from nanovllm import LLM, SamplingParams

    kernel = "nvfp4_gemm.py (unpatched)" if a.mode == "stock" else f"ablation_decode.py decode={a.mode}"
    if a.mode != "stock":
        patch(a.mode)
    print(f"[{a.mode}] kernel = {kernel}", flush=True)

    llm = LLM(a.model, enforce_eager=a.eager, max_model_len=a.max_model_len,
              max_num_batched_tokens=a.max_num_batched_tokens, max_num_seqs=8,
              weight_quant="nvfp4", weight_scale_fp8=True, kv_quant_target="fp4",
              gpu_memory_utilization=a.util)
    tok = llm.tokenizer
    prompts = PROMPTS
    if a.prompt_tokens:
        # one long prompt, built by repeating a paragraph until the tokenizer lands near the target.
        # bs=1 decode is M=1 and a chat-length prompt is M~30, so neither touches the large-M path
        # the GEMM ablation lives in; this is the shape that does.
        unit = ("The lighthouse keeper recorded the weather every morning: wind direction, swell "
                "height, visibility, and the colour of the sky at first light. ")
        n_unit = len(tok(unit).input_ids)
        body = unit * max(1, a.prompt_tokens // max(n_unit, 1))
        prompts = [(f"long{a.prompt_tokens}", body + "\nSummarise the log above in three sentences.")]
    rows = []
    for pid, text in prompts:
        prompt = tok.apply_chat_template([{"role": "user", "content": text}],
                                         tokenize=False, add_generation_prompt=True)
        torch.manual_seed(0)
        # 1e-6 is as close to greedy as SamplingParams allows (it asserts temperature > 1e-10);
        # ignore_eos pins the token count so both arms run the identical number of decode steps.
        llm.add_request(prompt, SamplingParams(temperature=1e-6, max_tokens=a.max_tokens,
                                               ignore_eos=True))
        seq = llm.scheduler.waiting[-1]

        t0 = time.perf_counter()
        ttft, stamps, last_n = None, [], 0
        while not llm.is_finished():
            llm.step()
            n = seq.num_completion_tokens
            if n > last_n:
                now = time.perf_counter()
                if ttft is None:
                    ttft = (now - t0) * 1000
                stamps.append(now)
                last_n = n
        gen = seq.num_completion_tokens
        itl = [(stamps[i] - stamps[i - 1]) * 1000 for i in range(1, len(stamps))]
        decode_s = (stamps[-1] - stamps[0]) if len(stamps) > 1 else 1e-9
        rows.append(dict(pid=pid, mode=a.mode, gen=gen,
                         prompt_tokens=seq.num_prompt_tokens,
                         ttft_ms=round(ttft or 0, 3),
                         itl_mean_ms=round(statistics.mean(itl), 3) if itl else 0.0,
                         itl_p50_ms=round(pct(itl, 50), 3),
                         itl_p99_ms=round(pct(itl, 99), 3),
                         decode_tok_s=round((gen - 1) / decode_s, 2),
                         text_sha=__import__("hashlib").sha1(
                             tok.decode(seq.completion_token_ids).encode()).hexdigest()[:12]))
        r = rows[-1]
        print(f"  [{a.mode}/{pid}] ttft={r['ttft_ms']}ms itl_p50={r['itl_p50_ms']}ms "
              f"itl_p99={r['itl_p99_ms']}ms tok/s={r['decode_tok_s']} gen={gen} sha={r['text_sha']}",
              flush=True)

    meta = dict(mode=a.mode, kernel=kernel, gpu=torch.cuda.get_device_name(0),
                cap="sm_%d%d" % torch.cuda.get_device_capability(0),
                model=os.path.basename(a.model.rstrip("/")),
                max_tokens=a.max_tokens, cuda_graphs=not a.eager,
                prompt_tokens_req=a.prompt_tokens,
                max_num_batched_tokens=a.max_num_batched_tokens)
    json.dump(dict(meta=meta, rows=rows), open(a.out, "w"), indent=2)
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
