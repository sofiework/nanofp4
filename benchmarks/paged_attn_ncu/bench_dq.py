#!/usr/bin/env python3
"""Dequant-once (paged_attn_triton_dq.py) vs current paged_attn_triton.py, prefill BM=32 BN=32.
Shape as bench_opt_paged.py prefill: 2048 query rows over a 2048-token causal ctx, fp4 KV + e4m3 scale.
    python bench_dq.py                                 # check + timing (dq at warps 2 / 4 / 8)
    python bench_dq.py --mode ncu --arm dq --warps 4   # 2 calls, for ncu
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_opt_paged as O
import torch

from nanovllm.layers import paged_attn_triton as PT
import paged_attn_triton_dq as DQ
B, C, T = O.B, O.C, O.T
ROWS = 4                                   # BM = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("table", "ncu"), default="table")
    ap.add_argument("--arm", choices=("cur", "dq"), default="dq")
    ap.add_argument("--warps", type=int, default=4)
    a = ap.parse_args()
    fp8_ok = torch.cuda.get_device_capability() >= (8, 9)
    B.H, B.KVH, B.D, B.BLOCK, B.SCALE = O.H, O.KVH, O.D, O.BLOCK, O.D ** -0.5
    B.SCALE_DTYPE = torch.float8_e4m3fn if fp8_ok else torch.float32
    B.KV_BYTES = 2 * (O.D // 2 + (O.D // 16) * B.SCALE_DTYPE.itemsize)
    torch.manual_seed(0)
    x = O.prefill_steps()[0]
    kv_len = torch.full((1,), O.PREFILL_LEN, dtype=torch.int32, device="cuda")
    cur = lambda: PT.paged_attn(*x, rows=ROWS)
    dq = lambda w: DQ.paged_attn_dq(*x, rows=ROWS, num_warps=w, kv_len=kv_len, max_kv=O.PREFILL_LEN)
    if a.mode == "ncu":
        f = cur if a.arm == "cur" else (lambda: dq(a.warps))
        f(); f(); torch.cuda.synchronize()
        return
    print(f"dev={torch.cuda.get_device_name(0)} scale={'e4m3' if fp8_ok else 'fp32'} BM=32 BN=32")
    ref = C.ref(x)
    flops = 4 * O.H * O.D * sum(range(1, O.PREFILL_LEN + 1))
    o_cur = cur()
    arms = [("current (paged_attn_triton, w4)", cur, o_cur)] + [(f"dequant-once, attn w{w}", (lambda w=w: dq(w)), None) for w in (2, 4, 8)]
    for name, f, o in arms:
        o = f() if o is None else o
        e = T.rel_err(o, ref)
        t, _ = C.time_steps(lambda *y: f(), [x], reps=30)
        print(f"  {name:32s} {t:8.1f} us  {flops / t / 1e6:6.1f} TFLOPS  max/mean rel err {e[0]:.1e}/{e[1]:.1e}  "
              f"bit-identical to current: {torch.equal(o, o_cur)}")


if __name__ == "__main__":
    main()
