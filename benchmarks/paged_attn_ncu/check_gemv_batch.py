#!/usr/bin/env python3
"""nanovllm/layers/opt_loadreg fp4_gemm.linear GEMV path at decode batch M = 1..8 (both split-K paths) vs an fp32
dequant reference, on the Qwen3-32B shapes, plus CUDA-graph time per M."""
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
rel = lambda y, ref: ((y.float() - ref).abs().max() / ref.abs().max()).item()
for name, N, K in (("qkv", 10240, 5120), ("o", 5120, 8192), ("gate_up", 51200, 5120), ("down", 5120, 25600)):
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
    su = sc.to(torch.float8_e4m3fn).view(torch.uint8); g = torch.rand(N, device="cuda") + 0.5
    wd = NG.dequant_nvfp4(packed, su.view(torch.float8_e4m3fn).float()).float() * g[:, None]
    del w
    row = []
    for M in (1, 2, 3, 5, 8):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        y = fp4_gemm.linear(x, packed, su, g)
        e = rel(y, x.float() @ wd.t())
        t = triton.testing.do_bench_cudagraph(lambda: fp4_gemm.linear(x, packed, su, g), rep=100) * 1e3
        row.append(f"M{M} {t:6.1f}us err {e:.1e}")
    print(f"{name:8s}", " | ".join(row), flush=True)
    del packed, su, wd; torch.cuda.empty_cache()
