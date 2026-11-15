#!/usr/bin/env python3
"""fp4_reg.cu (CUDA, fp4 loaded global -> registers, decoded into mma fragments) check + timing:
  GEMM: Qwen3-32B qkv / o / gate_up / down at M = 2048 (fp4_reg.gemm_prefill) and M = 1 (gemv_mma.gemv), vs an
        fp32 dequant reference
  attn: prefill one 2048-row chunk over a 2048-token causal ctx (rows 2); decode batch 1 at ctx 16384, split-KV 32,
        vs bench_v2_sweep's reference. Prefill timed with events, decode from a CUDA graph."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import types
sys.modules.setdefault("flash_attn", types.SimpleNamespace(flash_attn_varlen_func=None, flash_attn_with_kvcache=None))
import torch, triton
import bench_v2_sweep as S
from nanovllm.layers import nvfp4_gemm as NG
import fp4_reg, gemv_mma
O, B, C, T = S.O, S.B, S.C, S.T
assert S.setup()
SHAPES = (("qkv", 10240, 5120, 4), ("o", 5120, 8192, 4), ("gate_up", 51200, 5120, 1), ("down", 5120, 25600, 4))
rel = lambda y, ref: ((y.float() - ref).abs().max() / ref.abs().max()).item()
if "attn" not in sys.argv[1:]:
    torch.manual_seed(0)
    for name, N, K, ks in SHAPES:
        w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        packed, sc = NG.quantize_nvfp4(w, 16, fp8_scale=True)
        sc = sc.to(torch.float8_e4m3fn); g = torch.ones(N, device="cuda"); su = sc.view(torch.uint8)
        wd = NG.dequant_nvfp4(packed, sc.float()).float()
        del w
        for M in (2048, 1984):
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            y = fp4_reg.gemm_prefill(x, packed, su, g)
            e = rel(y, x.float() @ wd.t())
            t = triton.testing.do_bench(lambda: fp4_reg.gemm_prefill(x, packed, su, g), rep=200) * 1e3
            print(f"gemm {name:8s} M={M}  {t:8.1f} us {2 * M * N * K / t / 1e6:6.1f} TFLOPS  err {e:.1e}")
        x = torch.randn(1, K, device="cuda", dtype=torch.bfloat16)
        y = gemv_mma.gemv(x, packed, su, g, ks, 2)
        e = rel(y, x.float() @ wd.t())
        t = triton.testing.do_bench_cudagraph(lambda: gemv_mma.gemv(x, packed, su, g, ks, 2), rep=200) * 1e3
        print(f"gemv {name:8s} M=1 KS{ks} {t:8.1f} us {(packed.numel() + su.numel()) / t / 1e3:6.0f} GB/s  err {e:.1e}")
        del packed, sc, su, wd; torch.cuda.empty_cache()

def attn(x, rows, splits):
    q, kc, vc, bt, q_seq, q_ctx, sc, _, ks, vs = x
    return fp4_reg.paged_attn(q, kc, vc, bt, q_seq, q_ctx, sc, ks.view(torch.uint8), vs.view(torch.uint8), rows, splits)

if "gemm" not in sys.argv[1:]:
    flops = 4 * O.H * O.D * sum(range(1, O.PREFILL_LEN + 1))
    x = O.prefill_steps()[0]
    e = T.rel_err(attn(x, 2, 1), C.ref(x))
    t, _ = C.time_steps(lambda *y: attn(y, 2, 1), [x], reps=20)
    print(f"attn prefill rows 2: {t:.1f} us {flops / t / 1e6:.1f} TFLOPS  err {e[0]:.1e}/{e[1]:.1e}")
    del x; torch.cuda.empty_cache()
    kv = B.build(1, 1, 16384)
    for c in (1024, 16384):
        a = S.decode_args(kv, c)
        e = T.rel_err(attn(a, 1, 32), C.ref(a))
        t = S.graph_time(lambda: attn(a, 1, 32))
        print(f"attn decode ctx {c}: split 32 {t:.2f} us  err {e[0]:.1e}/{e[1]:.1e}")
