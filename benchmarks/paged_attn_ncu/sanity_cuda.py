#!/usr/bin/env python3
"""Full Qwen3-32B NVFP4 + fp4 KV with the CUDA register-dequant stack: greedy-generate from two real prompts and
print the text, an end-to-end sanity check of the kernels on the real checkpoint (scales / layouts)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_e2e_4090 as E          # flash_attn stand-in
import cuda_reg_stack
from nanovllm import LLM, SamplingParams
cuda_reg_stack.install()
llm = LLM(sys.argv[1], max_model_len=4096, max_num_batched_tokens=2048, max_num_seqs=1, kv_quant_target="fp4",
          paged_attn_impl="triton", weight_quant="nvfp4", weight_scale_fp8=True, gpu_memory_utilization=0.9,
          enforce_eager=False)
for p in ("The capital of France is", "Write a Python function that returns the n-th Fibonacci number.\n"):
    out = llm.generate([p], SamplingParams(temperature=1e-6, max_tokens=48, ignore_eos=True), use_tqdm=False)
    print(repr(p), "->", repr(out[0]["text"]), flush=True)
