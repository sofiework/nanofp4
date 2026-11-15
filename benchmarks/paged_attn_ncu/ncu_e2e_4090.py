#!/usr/bin/env python3
"""ncu of one engine step at max ctx, same stack as bench_e2e_4090.py (LUT attention + split-KV, LUT GEMM +
estimated decode split-K): a (16384 - 64)-token prompt is chunk-prefilled 2048 at a time, the LAST chunk (q 1984 rows
over ~16K ctx) is profiled (--phase prefill), or one decode step at ctx ~16384 (--phase decode).
cudaProfilerStart/Stop bracket that step, so run under ncu --profile-from-start off.
The model is cut to --layers decoder layers (hf_config.num_hidden_layers, checkpoint keys of later layers skipped at
load) at a low gpu_memory_utilization: every layer has the same shapes, and ncu's kernel replay saves / restores all
writable device memory per pass, so a full 64-layer model at util 0.95 (~22 GB) takes hours.
    ncu --profile-from-start off -k regex:"_abl_gemm_kernel|paged_attn_kernel|merge_kernel" ... python ncu_e2e_4090.py --model M
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_e2e_4090 as E          # flash_attn stand-in + imports
import re
import torch
import nanovllm.config, nanovllm.utils.loader
import gemm_decode_cfg, paged_attn_triton_fast
from nanovllm import LLM, SamplingParams

CTX, PLEN = 16384, 2048


def cut_layers(n):
    """build and load only the first n decoder layers"""
    from_pretrained = nanovllm.config.AutoConfig.from_pretrained

    def _cfg(*a, **k):
        c = from_pretrained(*a, **k)
        c.num_hidden_layers = n
        return c
    nanovllm.config.AutoConfig.from_pretrained = _cfg
    safe_open = nanovllm.utils.loader.safe_open
    keep = lambda k: not (m := re.match(r"model\.layers\.(\d+)\.", k)) or int(m.group(1)) < n

    class _Open:
        def __init__(self, *a, **k):
            self.f = safe_open(*a, **k)

        def __enter__(self):
            self.h = self.f.__enter__()
            return self

        def __exit__(self, *e):
            return self.f.__exit__(*e)

        def keys(self):
            return [k for k in self.h.keys() if keep(k)]

        def get_tensor(self, k):
            return self.h.get_tensor(k)

        def get_slice(self, k):
            return self.h.get_slice(k)
    nanovllm.utils.loader.safe_open = _Open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--util", type=float, default=0.3)
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--phase", choices=("prefill", "decode"), required=True)
    ap.add_argument("--impl", choices=("triton", "cuda"), default="triton")
    ap.add_argument("--prompt", type=int, default=CTX - 64)     # prefill: the last chunk of this prompt is profiled
    a = ap.parse_args()
    cut_layers(a.layers)
    if a.impl == "cuda":
        import cuda_reg_stack
        cuda_reg_stack.install()
    else:
        paged_attn_triton_fast.install()
        gemm_decode_cfg.install("lut")
    llm = LLM(a.model, max_model_len=max(CTX, a.prompt + 64) + 256, max_num_batched_tokens=PLEN, max_num_seqs=1, kv_quant_target="fp4",
              paged_attn_impl="triton", weight_quant="nvfp4", weight_scale_fp8=True, gpu_memory_utilization=a.util,
              enforce_eager=False)
    gen = torch.Generator().manual_seed(0)
    prompt = torch.randint(0, llm.tokenizer.vocab_size, (a.prompt,), generator=gen).tolist()
    llm.add_request(prompt, SamplingParams(temperature=1e-6, max_tokens=64, ignore_eos=True))
    seq = llm.scheduler.waiting[-1]
    n_chunks = -(-len(prompt) // PLEN)
    cudart = torch.cuda.cudart()
    for i in range(n_chunks):                                    # prefill chunks; profile the last one
        last = i == n_chunks - 1 and a.phase == "prefill"
        if last:
            torch.cuda.synchronize(); cudart.cudaProfilerStart()
        llm.step()
        if last:
            torch.cuda.synchronize(); cudart.cudaProfilerStop()
    assert seq.num_completion_tokens == 1, seq.num_completion_tokens
    while seq.num_completion_tokens < 63:                       # decode up to ctx ~16383, then profile one step
        llm.step()
    if a.phase == "decode":
        torch.cuda.synchronize(); cudart.cudaProfilerStart()
    llm.step()
    if a.phase == "decode":
        torch.cuda.synchronize(); cudart.cudaProfilerStop()
    print("profiled: last prefill chunk", len(prompt) - (n_chunks - 1) * PLEN, "rows at ctx", len(prompt),
          "| decode step at ctx", len(prompt) + seq.num_completion_tokens - 1, flush=True)


if __name__ == "__main__":
    main()
