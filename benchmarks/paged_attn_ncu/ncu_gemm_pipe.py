#!/usr/bin/env python3
"""Prefill GEMM at M = 2048 on qkv proj (N 10240, K 5120) and gate_up (N 51200, K 5120): opt_loadreg fp4_gemm
vs fp4_gemm_pipe (gemm_pipe.cu: dequant of the next half chunk software-pipelined against the current mmas).
--ncu: one launch of each inside cudaProfilerStart/Stop (--pipe-only / --base-only: just one); otherwise bit-equality + timing + TFLOPS."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parents[1] / "nanovllm/layers/opt_loadreg"))
import types
sys.modules.setdefault("flash_attn", types.SimpleNamespace(flash_attn_varlen_func=None, flash_attn_with_kvcache=None))
import torch, triton
from nanovllm.layers import nvfp4_gemm as NG
import fp4_gemm, fp4_gemm_pipe
torch.manual_seed(0)
M = 2048
mods = (("base", fp4_gemm), ("pipe", fp4_gemm_pipe))
if "--pipe-only" in sys.argv: mods = mods[1:]
if "--base-only" in sys.argv: mods = mods[:1]
for name, N, K in (("qkv", 10240, 5120), ("gate_up", 51200, 5120)):
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
    su = sc.to(torch.float8_e4m3fn).view(torch.uint8); g = torch.ones(N, device="cuda")
    del w
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    ref = fp4_gemm.linear(x, packed, su, g); torch.cuda.synchronize()
    for tag, m in mods:
        f = lambda: m.linear(x, packed, su, g)
        f(); torch.cuda.synchronize()
        if "--ncu" in sys.argv:
            torch.cuda.cudart().cudaProfilerStart(); f(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()
        else:
            t = triton.testing.do_bench(f, rep=300) * 1e3
            print(f"{name:8s} {tag}: {t:8.1f} us  {2 * M * N * K / t / 1e6:6.1f} TFLOPS  same output: {torch.equal(f(), ref)}",
                  flush=True)
    del packed, su, ref; torch.cuda.empty_cache()
