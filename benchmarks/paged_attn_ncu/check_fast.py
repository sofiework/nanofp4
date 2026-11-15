#!/usr/bin/env python3
"""paged_attn_triton_fast.py kernel check + timing on the opt_paged.md shapes (Qwen3-32B H=64 KVH=8 D=128, block 256,
fp4 KV + e4m3): prefill one 2048-row chunk over a 2048-token causal ctx; decode batch 1 at ctx 1024 / 4096 / 16384
vs the non-split LUT kernel (paged_attn_triton_ablation.py, BN 64, 4 warps). CUDA-graph timed for decode."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_v2_sweep as S
import torch
import paged_attn_triton_ablation as A
import paged_attn_triton_fast as F
O, B, C, T = S.O, S.B, S.C, S.T
assert S.setup()
flops = 4 * O.H * O.D * sum(range(1, O.PREFILL_LEN + 1))
x = O.prefill_steps()[0]
e = T.rel_err(F.paged_attn(*x, rows=8), C.ref(x))
t, _ = C.time_steps(lambda *y: F.paged_attn(*y, rows=8), [x], reps=20)
print(f"prefill BM32 BN32 w4 lut: {t:.1f} us {flops / t / 1e6:.1f} TFLOPS  err {e[0]:.1e}/{e[1]:.1e}")
del x; torch.cuda.empty_cache()
A.BN = 64
kv = B.build(1, 1, 16384)
for c in (1024, 4096, 16384):
    a = S.decode_args(kv, c)
    ref = C.ref(a)
    of, oa = F.paged_attn(*a), A.paged_attn(*a, rows=1, decode="lut", num_warps=4)
    ef, ea = T.rel_err(of, ref), T.rel_err(oa, ref)
    tf, ta = S.graph_time(lambda: F.paged_attn(*a)), S.graph_time(lambda: A.paged_attn(*a, rows=1, decode="lut", num_warps=4))
    print(f"decode ctx {c:5d}: no split {ta:8.2f} us (err {ea[0]:.1e}/{ea[1]:.1e})   split {F.DECODE['splits']} "
          f"{tf:7.2f} us (err {ef[0]:.1e}/{ef[1]:.1e})  {ta / tf:.1f}x")
