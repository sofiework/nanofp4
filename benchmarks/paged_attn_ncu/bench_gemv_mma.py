#!/usr/bin/env python3
"""Decode gate_up (M 1, N 51200, K 5120): CUDA register-dequant mma GEMV (gemv_fp4_mma.cu, build_gemv_mma.sh)
vs the current Triton LUT GEMM (BM16 BN64 BK64, split-K 4). Error vs an fp32 dequant reference; CUDA-graph time.
    python bench_gemv_mma.py            # table
    python bench_gemv_mma.py --ncu KS U # one Triton + one CUDA launch inside cudaProfilerStart/Stop"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import types
sys.modules.setdefault("flash_attn", types.SimpleNamespace(flash_attn_varlen_func=None, flash_attn_with_kvcache=None))
import torch, triton
import gemm_decode_cfg as G
from nanovllm.layers import nvfp4_gemm as NG
G.install("lut"); tri = NG.nvfp4_linear
import gemv_mma
CFGS = ((1, 2), (1, 4), (1, 8), (2, 2), (2, 4), (4, 2), (4, 4))      # (KS warps splitting K in a block, U chunks in flight)
N, K = 51200, 5120
torch.manual_seed(0)
w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
sc = sc.to(torch.float8_e4m3fn); g = torch.ones(N, device="cuda")
x = torch.randn(1, K, device="cuda", dtype=torch.bfloat16)
su = sc.view(torch.uint8)
cuda = lambda ks, u: gemv_mma.gemv(x, packed, su, g, ks, u)
if "--ncu" in sys.argv:
    ks, u = map(int, sys.argv[sys.argv.index("--ncu") + 1:][:2])
    tri(x, packed, sc, g, None, 16); cuda(ks, u); torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    tri(x, packed, sc, g, None, 16); cuda(ks, u); torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    sys.exit()
ref = x.float() @ NG.dequant_nvfp4(packed, sc.float()).float().t()
gb = (packed.numel() + sc.numel()) / 1e9
err = lambda y: f"{((y.float() - ref).abs().max() / ref.abs().max()).item():.1e}"
t = triton.testing.do_bench_cudagraph(lambda: tri(x, packed, sc, g, None, 16), rep=200) * 1e3
print(f"{'kernel':34s} {'grid':>9s} {'us':>7s} {'GB/s':>6s}  max err / max|y|")
print(f"{'Triton LUT BN64 split-K 4 (current)':34s} {'1x800x4':>9s} {t:7.1f} {gb / t * 1e6:6.0f}  {err(tri(x, packed, sc, g, None, 16))}")
for ks, u in CFGS:
    y = cuda(ks, u)
    t = triton.testing.do_bench_cudagraph(lambda: cuda(ks, u), rep=200) * 1e3
    print(f"{f'CUDA reg-dequant mma KS{ks} U{u}':34s} {N // (16 * 4 // ks):9d} {t:7.1f} {gb / t * 1e6:6.0f}  {err(y)}")
