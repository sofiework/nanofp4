#!/usr/bin/env python3
"""paged_attn_minimal.cu prefill warp split: BM=32 / 2 warps (2 x 1) vs BM=64 / 4 warps (4 x 1), BN=32, LUT decode.
Shape as bench_opt_paged.py prefill: 2048 query rows over a 2048-token causal ctx, fp4 KV (+ e4m3 scale on sm_89+).
Module: paged_attn_cu.so built by build.sh next to this file.
    python bench_cu_warps.py                          # check + timing
    python bench_cu_warps.py --mode ncu --bm 32       # 2 launches, for ncu (--launch-skip 1)
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_opt_paged as O
import torch
B, C, T = O.B, O.C, O.T
CFG = {32: (4, 2), 64: (8, 4)}          # BM -> (rows, warps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("table", "ncu"), default="table")
    ap.add_argument("--bm", type=int, choices=tuple(CFG), default=32)
    a = ap.parse_args()
    fp8_ok = torch.cuda.get_device_capability() >= (8, 9)
    B.H, B.KVH, B.D, B.BLOCK, B.SCALE = O.H, O.KVH, O.D, O.BLOCK, O.D ** -0.5
    B.SCALE_DTYPE = torch.float8_e4m3fn if fp8_ok else torch.float32
    B.KV_BYTES = 2 * (O.D // 2 + (O.D // 16) * B.SCALE_DTYPE.itemsize)
    torch.manual_seed(0)
    cu = C.load_cuda()
    x = O.prefill_steps()[0]
    run = lambda bm: cu.paged_attn(*x, CFG[bm][0], CFG[bm][1])
    if a.mode == "ncu":
        run(a.bm); run(a.bm); torch.cuda.synchronize()
        return
    print(f"dev={torch.cuda.get_device_name(0)} scale={'e4m3' if fp8_ok else 'fp32'} BN=32 decode=LUT")
    ref = C.ref(x)
    flops = 4 * O.H * O.D * sum(range(1, O.PREFILL_LEN + 1))
    for bm, (rows, w) in CFG.items():
        e = T.rel_err(run(bm), ref)
        t, _ = C.time_steps(lambda *y: run(bm), [x], reps=30)
        print(f"  BM={bm:2d} warps={w} ({bm // 16} x {w // (bm // 16)})  {t:8.1f} us  {flops / t / 1e6:6.1f} TFLOPS  "
              f"max/mean rel err {e[0]:.1e}/{e[1]:.1e} {'ok' if e[0] < C.TOL_MAX and e[1] < T.TOL_BF16_MEAN else 'FAIL'}")


if __name__ == "__main__":
    main()
