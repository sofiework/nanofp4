#!/usr/bin/env python3
"""Decode GEMV, batch 1, qkv proj (N 10240, K 5120, splitK 4) and gate_up (N 51200, K 5120, splitK 1): opt_loadreg
fp4_gemm (2 chunks batch-loaded per iteration) vs fp4_gemm_db1 / fp4_gemm_db2 (gemm_gemvdb.cu: register double
buffering, prefetch the next group of 1 / 2 chunks while computing this one). --ncu: one launch each inside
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
import fp4_gemm, fp4_gemm_db1, fp4_gemm_db2
torch.manual_seed(0)
mods = (("batch 2", fp4_gemm), ("db 1", fp4_gemm_db1), ("db 2", fp4_gemm_db2))
for name, N, K in (("qkv", 10240, 5120), ("gate_up", 51200, 5120)):
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
    su = sc.to(torch.float8_e4m3fn).view(torch.uint8); g = torch.ones(N, device="cuda")
    del w
    x = torch.randn(1, K, device="cuda", dtype=torch.bfloat16)
    if "--ncu" in sys.argv:
        for _, m in mods:
            m.linear(x, packed, su, g); torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart(); m.linear(x, packed, su, g); torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
    else:
        ws = [(packed.clone(), su.clone()) for _ in range(max(2, 200_000_000 // packed.numel()))]
        ref = fp4_gemm.linear(x, packed, su, g)
        for tag, m in mods:
            t = triton.testing.do_bench_cudagraph(lambda: [m.linear(x, p, s, g) for p, s in ws], rep=200) * 1e3 / len(ws)
            print(f"{name:8s} {tag}: {t:6.1f} us  {(packed.numel() + su.numel()) / t / 1e3:5.0f} GB/s  "
                  f"same output: {torch.equal(m.linear(x, packed, su, g), ref)}", flush=True)
        del ws
    del packed, su; torch.cuda.empty_cache()
