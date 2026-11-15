#!/usr/bin/env python3
"""Decode (M = 1) gate_up only (N 51200, K 5120), LUT E2M1 decode: BLOCK_N x split-K variants on top of
gemm_decode_cfg.DECODE_TILE (BM 16, BK 64, 4 warps, 3 stages kept). CUDA-graph time; weight 131 MB fp4 +
16 MB e4m3 scales > 72 MB L2, so the GB/s is DRAM streaming."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import types
sys.modules.setdefault("flash_attn", types.SimpleNamespace(flash_attn_varlen_func=None, flash_attn_with_kvcache=None))
import torch, triton
import gemm_decode_cfg as G
from nanovllm.layers import nvfp4_gemm as NG
G.install("lut"); lut = NG.nvfp4_linear
CFGS = ((64, 4), (128, 4), (128, 8), (256, 8), (64, 8), (64, 16))     # (BLOCK_N, split_k); first = current
N, K = 51200, 5120
torch.manual_seed(0)
w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
sc = sc.to(torch.float8_e4m3fn); g = torch.ones(N, device="cuda")
x = torch.randn(1, K, device="cuda", dtype=torch.bfloat16)
gb = (packed.numel() * packed.element_size() + sc.numel()) / 1e9
ref = None
print(f"gate_up M=1 N={N} K={K}, weight+scale {gb * 1e3:.1f} MB")
print(f"{'BN':>4} {'splitK':>6} {'grid':>14} {'k-tiles/split':>13} {'us':>8} {'GB/s':>7}  max|diff| vs current")
for bn, s in CFGS:
    G.DECODE_TILE["BLOCK_N"] = bn; G.SPLIT_OVERRIDE[(N, K)] = s
    y = lut(x, packed, sc, g, None, 16)
    ref = y if ref is None else ref
    t = triton.testing.do_bench_cudagraph(lambda: lut(x, packed, sc, g, None, 16), rep=200) * 1e3
    print(f"{bn:4d} {s:6d} {str((1, N // bn, s)):>14} {K // 64 // s:13d} {t:8.1f} {gb / t * 1e6:7.0f}  "
          f"{(y.float() - ref.float()).abs().max().item():.2e}")
