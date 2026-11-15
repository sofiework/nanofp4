#!/usr/bin/env python3
"""E2M1 decode ablation for paged_attn_triton.py: arithmetic (_e2m1_decode) vs 16-entry LUT via tl.gather.

Kernel: paged_attn_triton_ablation.py (a copy with one DECODE_LUT constexpr; production file untouched).
Shape: bench_opt_paged.py prefill -- Qwen3-32B H=64 KVH=8 D=128, block 256, fp4 KV + e4m3 scale, one
2048-row chunk over a 2048-token causal ctx. Tile: BM=32 (rows 4), BN=32, num_warps=4.
Decode (--phase decode): batch 1, one query row (BM 8 -> 16) at ctx 1024 / 2048 / 4096, BN=64, num_warps=8;
timed from a CUDA graph of back-to-back launches (bench_v2_sweep.graph_time).

    python bench_lut.py                         # check (bit-identical arms + vs reference) + timing
    python bench_lut.py --mode ncu --decode lut # 2 launches, for ncu (--launch-skip 1)
    python bench_lut.py --phase decode [--mode ncu --decode lut --ctx 4096]
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_opt_paged as O              # sys.path / nanovllm package stub
import torch

import paged_attn_triton_ablation as A
import bench_v2_sweep as S
B, C, T = O.B, O.C, O.T
BM, BN, WARPS = 32, 32, 4
ROWS = BM // (O.H // O.KVH)


def run(a, decode):
    return A.paged_attn(*a, rows=ROWS, decode=decode, num_warps=WARPS)


def decode_table(fp8_ok):
    print(f"dev={torch.cuda.get_device_name(0)} scale={'e4m3' if fp8_ok else 'fp32'} decode BM=16 BN={BN} warps={WARPS}")
    kv = B.build(1, 1, max(O.DECODE_CTX))
    for c in O.DECODE_CTX:
        a = S.decode_args(kv, c)
        o = {d: run(a, d) for d in ("arith", "lut")}
        ref = C.ref(a)
        for d in ("arith", "lut"):
            e = T.rel_err(o[d], ref)
            t = S.graph_time(lambda: run(a, d))
            print(f"  ctx {c:5d} {d:5s} {t:8.2f} us  {c * O.KVH * B.KV_BYTES / t / 1e3:6.1f} GB/s  "
                  f"max/mean rel err {e[0]:.1e}/{e[1]:.1e}")
        print(f"  ctx {c:5d} arith vs lut bit-identical: {torch.equal(o['arith'], o['lut'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("table", "ncu"), default="table")
    ap.add_argument("--decode", choices=("arith", "lut"), default="arith")
    ap.add_argument("--phase", choices=("prefill", "decode"), default="prefill")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--warps", type=int, default=None)
    args = ap.parse_args()
    global BN, WARPS, ROWS
    if args.phase == "decode":
        BN, WARPS, ROWS = 64, 8, 1
    if args.warps:
        WARPS = args.warps
    fp8_ok = torch.cuda.get_device_capability() >= (8, 9)
    B.H, B.KVH, B.D, B.BLOCK, B.SCALE = O.H, O.KVH, O.D, O.BLOCK, O.D ** -0.5
    B.SCALE_DTYPE = torch.float8_e4m3fn if fp8_ok else torch.float32
    B.KV_BYTES = 2 * (O.D // 2 + (O.D // 16) * B.SCALE_DTYPE.itemsize)
    torch.manual_seed(0)
    A.BN = BN
    if args.phase == "decode":
        if args.mode == "ncu":
            a = S.decode_args(B.build(1, 1, args.ctx), args.ctx)
            run(a, args.decode); run(a, args.decode); torch.cuda.synchronize()
        else:
            decode_table(fp8_ok)
        return
    a = O.prefill_steps()[0]
    if args.mode == "ncu":
        run(a, args.decode); run(a, args.decode); torch.cuda.synchronize()
        return
    print(f"dev={torch.cuda.get_device_name(0)} scale={'e4m3' if fp8_ok else 'fp32'} BM={BM} BN={BN} warps={WARPS}")
    o = {d: run(a, d) for d in ("arith", "lut")}
    same = torch.equal(o["arith"], o["lut"])
    ref = C.ref(a)
    flops = 4 * O.H * O.D * sum(range(1, O.PREFILL_LEN + 1))
    for d in ("arith", "lut"):
        e = T.rel_err(o[d], ref)
        t, _ = C.time_steps(lambda *x: run(x, d), [a], reps=30)
        print(f"  {d:5s} {t:9.1f} us  {flops / t / 1e6:6.1f} TFLOPS  max/mean rel err {e[0]:.1e}/{e[1]:.1e}")
    print(f"  arith vs lut bit-identical: {same}")


if __name__ == "__main__":
    main()
