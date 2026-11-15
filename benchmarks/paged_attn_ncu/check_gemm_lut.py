#!/usr/bin/env python3
"""GEMM LUT vs arith (gemm_decode_cfg tiles / split-K) on the Qwen3-32B shapes, M = 1 and 2048: bit-equality +
CUDA-graph time (M = 1) / event time (M = 2048)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import types
sys.modules.setdefault("flash_attn", types.SimpleNamespace(flash_attn_varlen_func=None, flash_attn_with_kvcache=None))
import torch, triton
import gemm_decode_cfg as G
from nanovllm.layers import nvfp4_gemm as NG
arith = G._linear
G.install("lut"); lut = NG.nvfp4_linear
torch.manual_seed(0)
SHAPES = (("qkv", 10240, 5120), ("o", 5120, 8192), ("gate_up", 51200, 5120), ("down", 5120, 25600))
only = sys.argv[1:]
for name, N, K in [s for s in SHAPES if not only or s[0] in only]:
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
    sc = sc.to(torch.float8_e4m3fn); g = torch.ones(N, device="cuda")
    for M in ((1,) if only else (1, 2048)):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        ya, yl = arith(x, packed, sc, g, None, 16), lut(x, packed, sc, g, None, 16)
        ta = triton.testing.do_bench_cudagraph(lambda: arith(x, packed, sc, g, None, 16)) * 1e3
        tl_ = triton.testing.do_bench_cudagraph(lambda: lut(x, packed, sc, g, None, 16)) * 1e3
        print(f"{name:8s} M={M:5d} split {G.split_k(N, K) if M == 1 else 1}: arith {ta:8.1f} us  lut {tl_:8.1f} us "
              f"({ta / tl_:.2f}x)  max|diff| {(ya.float() - yl.float()).abs().max().item():.2e} (|y| max {ya.abs().max().item():.1f})")
