#!/usr/bin/env python3
"""Decode GEMV, mma (gemm.cu) vs CUDA-core dot product (gemm_dot.cu), Qwen3-32B shapes, M = 1 / 8.
Correctness vs a torch dequant reference; timing = CUDA graph over rotating weight copies (> L2, so from DRAM)."""
import sys, types
sys.path.insert(0, "/root/gemv_dot"); sys.path.insert(1, "/root/nano-vllm")
sys.modules.setdefault("flash_attn", types.SimpleNamespace(flash_attn_varlen_func=None, flash_attn_with_kvcache=None))
import torch, triton
from nanovllm.layers import nvfp4_gemm as NG
import fp4_gemm_ref, fp4_gemm_dot
torch.manual_seed(0)
mods = (("mma", fp4_gemm_ref), ("dot", fp4_gemm_dot))
for name, N, K in (("qkv", 10240, 5120), ("o", 5120, 8192), ("gate_up", 51200, 5120), ("down", 5120, 25600)):
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
    su = sc.to(torch.float8_e4m3fn).view(torch.uint8); g = torch.ones(N, device="cuda")
    w_dq = NG.dequant_nvfp4(packed, sc, dtype=torch.float32)
    del w
    ws = [(packed.clone(), su.clone()) for _ in range(max(2, 200_000_000 // packed.numel()))]
    for M in (1, 8):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        ref = x.float() @ w_dq.t()
        for tag, m in mods:
            y = m.linear(x, packed, su, g).float()
            err = ((y - ref).norm() / ref.norm()).item()
            t = triton.testing.do_bench_cudagraph(lambda: [m.linear(x, p, s, g) for p, s in ws], rep=200) * 1e3 / len(ws)
            print(f"{name:8s} M={M} {tag}: {t:7.1f} us  {(packed.numel() + su.numel()) / t / 1e3:5.0f} GB/s  rel_err {err:.2e}",
                  flush=True)
    del ws, packed, su, w_dq; torch.cuda.empty_cache()
