#!/usr/bin/env python3
"""opt_paged.md v2: BM / BN / num_warps sweep of nanovllm/layers/paged_attn_triton.py at kernel level.

Same shapes as bench_opt_paged.py (Qwen3-32B H=64 KVH=8 D=128, block 256, fp4 KV + e4m3 scale):
  prefill: one 2048-row chunk over a 2048-token causal ctx (one chunked-prefill step of 32 x 2048)
  decode : batch 1, one query row at ctx 1024 / 2048 / 4096
Knobs go in through v2_cfg (paged_attn_triton.py is not edited). Decode times come from a CUDA graph of
back-to-back launches, so the ~us kernel is not hidden behind Python launch overhead.

    python bench_v2_sweep.py                                     # check + timing table, all configs
    python bench_v2_sweep.py --mode prefill --bm 32 --bn 64 --warps 8     # 2 launches, for ncu
    python bench_v2_sweep.py --mode decode --ctx 4096 --bn 64 --warps 4   # 2 launches, for ncu
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_opt_paged as O              # sets up sys.path / the nanovllm package stub
import torch

import v2_cfg
B, C, T = O.B, O.C, O.T
GROUP = O.H // O.KVH
PREFILL = [(bm, bn, w) for bm in (16, 32, 64) for bn in (32, 64) for w in (4, 8)]
DECODE = [(bn, w) for bn in (32, 64, 128) for w in (4, 8)]


def setup():
    fp8_ok = torch.cuda.get_device_capability() >= (8, 9)
    B.H, B.KVH, B.D, B.BLOCK, B.SCALE = O.H, O.KVH, O.D, O.BLOCK, O.D ** -0.5
    B.SCALE_DTYPE = torch.float8_e4m3fn if fp8_ok else torch.float32
    B.KV_BYTES = 2 * (O.D // 2 + (O.D // 16) * B.SCALE_DTYPE.itemsize)
    torch.manual_seed(0)
    v2_cfg.install()
    return fp8_ok


def decode_args(kv, ctx):
    q, kc, vc, ks, vs, bt, q_seq, _ = kv
    return (q, kc, vc, bt, q_seq, torch.full((1,), ctx, dtype=torch.int32, device="cuda"), B.SCALE, "fp4", ks, vs)


def graph_time(fn, n=50, reps=7):
    """us per launch: median over reps of a CUDA graph holding n back-to-back launches."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    B.timed(g.replay, budget=0.2)            # warm clocks
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3 / n)
    return sorted(ts)[reps // 2]


def table():
    print(f"dev={torch.cuda.get_device_name(0)} kv=fp4 scale={'e4m3' if B.SCALE_DTYPE != torch.float32 else 'fp32'} "
          f"H={O.H} KVH={O.KVH} D={O.D} block={O.BLOCK}")
    ok = True
    st = O.prefill_steps()
    flops = 4 * O.H * O.D * sum(range(1, O.PREFILL_LEN + 1))
    print(f"\n[prefill: 2048 rows x 2048 causal ctx, one chunk; x64 layers x32 chunks for TTFT]")
    print(f"  {'BM':>3s} {'BN':>4s} {'warps':>5s} {'step us':>9s} {'x64 ms':>8s} {'TTFT mean':>10s} {'TTFT last':>10s} {'TFLOPS':>7s}  check")
    for bm, bn, w in PREFILL:
        v2_cfg.set_cfg(BN=bn, warps=w)
        rows = bm // GROUP
        try:
            good, line = O.check(st, rows, 1)
            t, _ = C.time_steps(lambda *a: O.run(a, rows), st, reps=20)
        except Exception as e:                 # out of smem / registers for this tile
            print(f"  {bm:3d} {bn:4d} {w:5d}  FAILED: {type(e).__name__}: {str(e).splitlines()[0][:90]}")
            continue
        ok &= good
        layer = t * O.LAYERS / 1e3
        print(f"  {bm:3d} {bn:4d} {w:5d} {t:9.1f} {layer:8.2f} {layer * (O.PREFILL_SEQS + 1) / 2:10.1f} "
              f"{layer * O.PREFILL_SEQS:10.1f} {flops / t / 1e6:7.1f}  {line}")
    del st
    torch.cuda.empty_cache()

    kv = B.build(1, 1, max(O.DECODE_CTX))
    print(f"\n[decode: batch 1, BM 8 -> 16, one launch at ctx; CUDA-graph timed]")
    print(f"  {'BN':>4s} {'warps':>5s} " + " ".join(f"{'ctx' + str(c) + ' us':>11s} {'GB/s':>6s}" for c in O.DECODE_CTX) + "  check")
    for bn, w in DECODE:
        v2_cfg.set_cfg(BN=bn, warps=w)
        cells, worst = [], (0., 0.)
        try:
            for c in O.DECODE_CTX:
                a = decode_args(kv, c)
                e = T.rel_err(O.run(a, 1), C.ref(a))
                worst = (max(worst[0], e[0]), max(worst[1], e[1]))
                t = graph_time(lambda: O.run(a, 1))
                cells.append(f"{t:11.2f} {c * O.KVH * B.KV_BYTES / t / 1e3:6.1f}")
        except Exception as e:
            print(f"  {bn:4d} {w:5d}  FAILED: {type(e).__name__}: {str(e).splitlines()[0][:90]}")
            continue
        good = worst[0] < C.TOL_MAX and worst[1] < T.TOL_BF16_MEAN
        ok &= good
        print(f"  {bn:4d} {w:5d} " + " ".join(cells) +
              f"  max/mean rel err {worst[0]:.1e}/{worst[1]:.1e} {'ok' if good else 'FAIL'}")
    print("\nALL PASS" if ok else "\nSOME FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("table", "prefill", "decode"), default="table")
    ap.add_argument("--bm", type=int, default=32)
    ap.add_argument("--bn", type=int, default=32)
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=4096)
    args = ap.parse_args()
    setup()
    if args.mode == "table":
        sys.exit(0 if table() else 1)
    v2_cfg.set_cfg(BN=args.bn, warps=args.warps)
    if args.mode == "prefill":
        a, rows = O.prefill_steps()[0], args.bm // GROUP
    else:
        a, rows = decode_args(B.build(1, 1, args.ctx), args.ctx), 1
    O.run(a, rows)
    O.run(a, rows)                     # ncu profiles this one (--launch-skip 1)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
