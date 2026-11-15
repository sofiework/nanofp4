#!/usr/bin/env python3
"""ncu driver: fp4_gemm.linear GEMV on qkv proj (N 10240, K 5120, splitK 4) at batch M (args, default 1 and 8), one profiled
launch each between cudaProfilerStart/Stop (ncu --profile-from-start off; ncu flushes caches between passes)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "nanovllm/layers/opt_loadreg"))
import types
sys.modules.setdefault("flash_attn", types.SimpleNamespace(flash_attn_varlen_func=None, flash_attn_with_kvcache=None))
import torch
from nanovllm.layers import nvfp4_gemm as NG
import fp4_gemm
torch.manual_seed(0)
N, K = 10240, 5120
w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
su = sc.to(torch.float8_e4m3fn).view(torch.uint8); g = torch.ones(N, device="cuda")
for M in [int(a) for a in sys.argv[1:]] or (1, 8):
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    fp4_gemm.linear(x, packed, su, g); torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart(); fp4_gemm.linear(x, packed, su, g); torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
