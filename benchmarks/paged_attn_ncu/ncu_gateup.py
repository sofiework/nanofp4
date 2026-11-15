#!/usr/bin/env python3
"""Decode gate_up (M 1, N 51200, K 5120), current tiles (BM16 BN64 BK64, 4 warps, 3 stages, split-K 4):
global-gather LUT (ablation_decode) vs register LUT (gemm_lut_reg) -- bit-equality, CUDA-graph time, and one
launch of each between cudaProfilerStart/Stop for ncu (--profile-from-start off)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import types
sys.modules.setdefault("flash_attn", types.SimpleNamespace(flash_attn_varlen_func=None, flash_attn_with_kvcache=None))
import torch, triton
import gemm_decode_cfg as G
from nanovllm.layers import nvfp4_gemm as NG
G.install("lut")
import ablation_decode as abl
import gemm_lut_reg as R
R._select_config = abl._select_config      # gemm_decode_cfg's tile
N, K, SPLIT = 51200, 5120, 4
abl._GEMV_SPLIT_K = R._GEMV_SPLIT_K = SPLIT
torch.manual_seed(0)
w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
sc = sc.to(torch.float8_e4m3fn); g = torch.ones(N, device="cuda")
x = torch.randn(1, K, device="cuda", dtype=torch.bfloat16)
gb = (packed.numel() + sc.numel()) / 1e9
arms = (("global LUT", lambda: abl.nvfp4_linear(x, packed, sc, g, None, 16, decode="lut")),
        ("register LUT", lambda: R.nvfp4_linear(x, packed, sc, g, None, 16)))
ys = [f() for _, f in arms]
torch.cuda.synchronize()
if "--ncu" in sys.argv:
    torch.cuda.cudart().cudaProfilerStart()
    for _, f in arms:
        f()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    sys.exit()
for (name, f), y in zip(arms, ys):
    t = triton.testing.do_bench_cudagraph(f, rep=200) * 1e3
    print(f"{name:13s} {t:7.1f} us {gb / t * 1e6:5.0f} GB/s  max|diff| vs global {(y.float() - ys[0].float()).abs().max().item():.1e}")
