#!/usr/bin/env python3
"""nanovllm/layers/opt_loadreg (fp4_gemm, fp4_attn) vs the benchmarked modules here (fp4_reg, gemv_mma): outputs must
be bit-identical (same math, refactored), plus error vs the fp32 references and timing, on the Qwen3-32B shapes."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parents[1] / "nanovllm/layers/opt_loadreg"))
import types
sys.modules.setdefault("flash_attn", types.SimpleNamespace(flash_attn_varlen_func=None, flash_attn_with_kvcache=None))
import torch, triton
import bench_v2_sweep as S
from nanovllm.layers import nvfp4_gemm as NG
import fp4_reg, gemv_mma, fp4_gemm, fp4_attn
O, B, C, T = S.O, S.B, S.C, S.T
assert S.setup()
rel = lambda y, ref: ((y.float() - ref).abs().max() / ref.abs().max()).item()
same = lambda a, b: "bit-identical" if torch.equal(a, b) else f"DIFF max {(a.float() - b.float()).abs().max().item():.1e}"
torch.manual_seed(0)
for name, N, K, ks in (("qkv", 10240, 5120, 4), ("o", 5120, 8192, 4), ("gate_up", 51200, 5120, 1), ("down", 5120, 25600, 4)):
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
    packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
    su = sc.to(torch.float8_e4m3fn).view(torch.uint8); g = torch.ones(N, device="cuda")
    wd = NG.dequant_nvfp4(packed, su.view(torch.float8_e4m3fn).float()).float()
    del w
    for M in (1, 1984, 2048):
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        y = fp4_gemm.linear(x, packed, su, g)
        old = gemv_mma.gemv(x, packed, su, g, ks, 2) if M == 1 else fp4_reg.gemm_prefill(x, packed, su, g)
        f = lambda: fp4_gemm.linear(x, packed, su, g)
        t = (triton.testing.do_bench_cudagraph(f, rep=100) if M == 1 else triton.testing.do_bench(f, rep=100)) * 1e3
        print(f"linear {name:8s} M={M:5d} {t:8.1f} us  err {rel(y, x.float() @ wd.t()):.1e}  vs old: {same(y, old)}")
    del packed, su, wd; torch.cuda.empty_cache()

def args(x):
    q, kc, vc, bt, q_seq, q_ctx, sc, _, ks, vs = x
    return q, kc, vc, bt, q_seq, q_ctx, sc, ks.view(torch.uint8), vs.view(torch.uint8)
x = O.prefill_steps()[0]
y, old = fp4_attn.paged_attn(*args(x), 2, 1), fp4_reg.paged_attn(*args(x), 2, 1)
t, _ = C.time_steps(lambda *z: fp4_attn.paged_attn(*args(z), 2, 1), [x], reps=20)
print(f"attn prefill 2048: {t:.1f} us  err {T.rel_err(y, C.ref(x))[0]:.1e}  vs old: {same(y, old)}")
del x; torch.cuda.empty_cache()
kv = B.build(1, 1, 16384)
a = S.decode_args(kv, 16384)
y, old = fp4_attn.paged_attn(*args(a), 1, 32), fp4_reg.paged_attn(*args(a), 1, 32)
t = S.graph_time(lambda: fp4_attn.paged_attn(*args(a), 1, 32))
print(f"attn decode ctx 16384 split 32: {t:.2f} us  err {T.rel_err(y, C.ref(a))[0]:.1e}  vs old: {same(y, old)}")
