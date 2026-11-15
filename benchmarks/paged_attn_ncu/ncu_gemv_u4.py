#!/usr/bin/env python3
"""GEMV batch 1, 2 vs 4 chunks loaded per iteration, on qkv proj (N 10240, K 5120, splitK 4) and gate_up
(N 51200, K 5120, splitK 1): opt_loadreg fp4_gemm (GEMV_CHUNKS_IN_FLIGHT 2) vs fp4_gemm_u4 (same gemm.cu built with 4).
--ncu: one launch per (shape, variant) inside cudaProfilerStart/Stop; otherwise bit-equality + CUDA-graph time from
DRAM (rotating weight copies > 150 MB)."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parents[1] / "nanovllm/layers/opt_loadreg"))
import types
sys.modules.setdefault("flash_attn", types.SimpleNamespace(flash_attn_varlen_func=None, flash_attn_with_kvcache=None))
import torch, triton
from nanovllm.layers import nvfp4_gemm as NG
import fp4_gemm, fp4_gemm_u4
torch.manual_seed(0)
mods = (("2 chunks", fp4_gemm), ("4 chunks", fp4_gemm_u4))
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
        nbytes = packed.numel() + su.numel()
        ws = [(packed.clone(), su.clone()) for _ in range(max(1, -(-150_000_000 // nbytes)))]
        ref = fp4_gemm.linear(x, packed, su, g)
        for vname, m in mods:
            t = triton.testing.do_bench_cudagraph(lambda: [m.linear(x, p, s, g) for p, s in ws], rep=200) * 1e3 / len(ws)
            print(f"{name:8s} {vname}: {t:6.1f} us {nbytes / t / 1e3:4.0f} GB/s  same output: "
                  f"{torch.equal(m.linear(x, packed, su, g), ref)}", flush=True)
        del ws
    del packed, su; torch.cuda.empty_cache()
