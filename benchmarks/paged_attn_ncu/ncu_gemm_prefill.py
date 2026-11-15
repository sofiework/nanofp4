#!/usr/bin/env python3
"""Prefill GEMM (fp4_gemm.linear, M > 8 path: BM 128, BN 16 * warps = 128, BK 64, 3 stages) on qkv proj
(N 10240, K 5120) and gate_up (N 51200, K 5120) at M = 2048: timing + TFLOPS, or --ncu: one launch each inside
cudaProfilerStart/Stop."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "nanovllm/layers/opt_loadreg"))
import types
sys.modules.setdefault("flash_attn", types.SimpleNamespace(flash_attn_varlen_func=None, flash_attn_with_kvcache=None))
import torch, triton
from nanovllm.layers import nvfp4_gemm as NG
import fp4_gemm
torch.manual_seed(0)
M = 2048
for name, N, K in (("qkv", 10240, 5120), ("gate_up", 51200, 5120)):
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
    su = sc.to(torch.float8_e4m3fn).view(torch.uint8); g = torch.ones(N, device="cuda")
    del w
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    f = lambda: fp4_gemm.linear(x, packed, su, g)
    f(); torch.cuda.synchronize()
    if "--ncu" in sys.argv:
        torch.cuda.cudart().cudaProfilerStart(); f(); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()
    else:
        t = triton.testing.do_bench(f, rep=300) * 1e3
        print(f"{name:8s} M={M} N={N} K={K}: {t:8.1f} us  {2 * M * N * K / t / 1e6:6.1f} TFLOPS", flush=True)
    del packed, su; torch.cuda.empty_cache()
