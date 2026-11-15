#!/usr/bin/env python3
"""qkv proj GEMV (N 10240, K 5120, splitK 4), batch 1: opt_loadreg fp4_gemm (splitK 4, its rule for this N) vs
fp4_gemm_ks1 (same gemm.cu built with GEMV_MIN_WARPS = 0, i.e. splitK 1). --ncu: one launch each inside
cudaProfilerStart/Stop; otherwise bit-equality + CUDA-graph time from DRAM (rotating weight copies > L2)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parents[1] / "nanovllm/layers/opt_loadreg"))
import types
sys.modules.setdefault("flash_attn", types.SimpleNamespace(flash_attn_varlen_func=None, flash_attn_with_kvcache=None))
import torch, triton
from nanovllm.layers import nvfp4_gemm as NG
import fp4_gemm, fp4_gemm_ks1
torch.manual_seed(0)
N, K = 10240, 5120
w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
su = sc.to(torch.float8_e4m3fn).view(torch.uint8); g = torch.ones(N, device="cuda")
x = torch.randn(1, K, device="cuda", dtype=torch.bfloat16)
mods = (("splitK 4", fp4_gemm), ("splitK 1", fp4_gemm_ks1))
if "--ncu" in sys.argv:
    for _, m in mods:
        m.linear(x, packed, su, g); torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart(); m.linear(x, packed, su, g); torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    sys.exit()
ws = [(packed.clone(), su.clone()) for _ in range(6)]
ref = fp4_gemm.linear(x, packed, su, g)
for name, m in mods:
    t = triton.testing.do_bench_cudagraph(lambda: [m.linear(x, p, s, g) for p, s in ws], rep=200) * 1e3 / len(ws)
    print(f"{name}: {t:.1f} us  {(packed.numel() + su.numel()) / t / 1e3:.0f} GB/s  same output: {torch.equal(m.linear(x, packed, su, g), ref)}")
