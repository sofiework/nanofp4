#!/usr/bin/env python3
"""bench_e2e_loadreg.py with enforce_eager forced by EAGER=1/0 (CUDA graphs off/on); nothing else changes."""
import os, runpy, sys
sys.path.insert(0, "/root/nano-vllm/benchmarks/paged_attn_ncu")
import bench_e2e_4090
EAGER = os.environ["EAGER"] == "1"
_LLM = bench_e2e_4090.LLM
def LLM(*args, **kw):
    kw["enforce_eager"] = EAGER
    print("enforce_eager =", EAGER, flush=True)
    return _LLM(*args, **kw)
bench_e2e_4090.LLM = LLM
runpy.run_path("/root/e2e_graph/bench_e2e_loadreg.py", run_name="__main__")
