#!/usr/bin/env python3
"""ncu driver for nanovllm/layers/opt_loadreg: one profiled launch per case, between cudaProfilerStart/Stop
(run under ncu --profile-from-start off).
  gemm: fp4_gemm.linear on the Qwen3-32B shapes qkv / o / gate_up / down, M = 2048 (prefill GEMM) and M = 1 (GEMV)
  attn: fp4_attn.paged_attn prefill (2048 rows, causal ctx 2048) and decode (batch 1, ctx 16384, split-KV 32 + merge)"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parents[1] / "nanovllm/layers/opt_loadreg"))
import types
sys.modules.setdefault("flash_attn", types.SimpleNamespace(flash_attn_varlen_func=None, flash_attn_with_kvcache=None))
import torch
cudart = torch.cuda.cudart()


def profile(fn):
    fn(); torch.cuda.synchronize()                                # warm / compile
    cudart.cudaProfilerStart(); fn(); torch.cuda.synchronize(); cudart.cudaProfilerStop()


if sys.argv[1] == "gemm":
    from nanovllm.layers import nvfp4_gemm as NG
    import fp4_gemm
    torch.manual_seed(0)
    for N, K in ((10240, 5120), (5120, 8192), (51200, 5120), (5120, 25600)):
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
        su = sc.to(torch.float8_e4m3fn).view(torch.uint8); g = torch.ones(N, device="cuda")
        del w
        for M in (2048, 1):
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            profile(lambda: fp4_gemm.linear(x, packed, su, g))
        del packed, su; torch.cuda.empty_cache()
else:
    import bench_v2_sweep as S
    import fp4_attn
    assert S.setup()

    def run(x, rows, splits):
        q, kc, vc, bt, q_seq, q_ctx, sc, _, ks, vs = x
        return fp4_attn.paged_attn(q, kc, vc, bt, q_seq, q_ctx, sc, ks.view(torch.uint8), vs.view(torch.uint8), rows, splits)
    x = S.O.prefill_steps()[0]
    profile(lambda: run(x, 2, 1))
    del x; torch.cuda.empty_cache()
    a = S.decode_args(S.B.build(1, 1, 16384), 16384)
    profile(lambda: run(a, 1, 32))
