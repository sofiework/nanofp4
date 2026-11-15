#!/usr/bin/env python3
"""paged_attn_minimal.cu E2M1 decode A/B: arith (original e2m1_decode per nibble) vs lut (16-entry smem table).
Same shapes as bench_lut.py: prefill 2048 rows x 2048 ctx at BM=32 (rows 4); decode bs1 at ctx 1024/2048/4096.
    python bench_cu_lut.py <dir with pa_cu_arith.so, pa_cu_lut.so>            # check + timing
    python bench_cu_lut.py <dir> --mode ncu --arm lut --phase decode --ctx 4096
"""
import argparse, importlib, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_opt_paged as O
import torch
import bench_v2_sweep as S
B, C, T = O.B, O.C, O.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sodir")
    ap.add_argument("--mode", choices=("table", "ncu"), default="table")
    ap.add_argument("--arm", choices=("arith", "lut"), default="lut")
    ap.add_argument("--phase", choices=("prefill", "decode"), default="prefill")
    ap.add_argument("--ctx", type=int, default=4096)
    a = ap.parse_args()
    sys.path.insert(0, a.sodir)
    mods = {arm: importlib.import_module(f"pa_cu_{arm}") for arm in ("arith", "lut")}
    fp8_ok = torch.cuda.get_device_capability() >= (8, 9)
    B.H, B.KVH, B.D, B.BLOCK, B.SCALE = O.H, O.KVH, O.D, O.BLOCK, O.D ** -0.5
    B.SCALE_DTYPE = torch.float8_e4m3fn if fp8_ok else torch.float32
    B.KV_BYTES = 2 * (O.D // 2 + (O.D // 16) * B.SCALE_DTYPE.itemsize)
    torch.manual_seed(0)
    run = lambda arm, x, rows: mods[arm].paged_attn(*x, rows)
    if a.mode == "ncu":
        x, rows = ((O.prefill_steps()[0], 4) if a.phase == "prefill" else (S.decode_args(B.build(1, 1, a.ctx), a.ctx), 1))
        run(a.arm, x, rows); run(a.arm, x, rows); torch.cuda.synchronize()
        return
    print(f"dev={torch.cuda.get_device_name(0)} scale={'e4m3' if fp8_ok else 'fp32'}")
    flops = 4 * O.H * O.D * sum(range(1, O.PREFILL_LEN + 1))
    x = O.prefill_steps()[0]
    ref = C.ref(x)
    o = {arm: run(arm, x, 4) for arm in mods}
    print(f"[prefill 2048 x 2048, BM=32 (rows 4)]  arith vs lut bit-identical: {torch.equal(o['arith'], o['lut'])}")
    for arm in mods:
        e = T.rel_err(o[arm], ref)
        t, _ = C.time_steps(lambda *y: run(arm, y, 4), [x], reps=30)
        print(f"  {arm:5s} {t:9.1f} us  {flops / t / 1e6:6.1f} TFLOPS  max/mean rel err {e[0]:.1e}/{e[1]:.1e}")
    del x, ref, o
    kv = B.build(1, 1, max(O.DECODE_CTX))
    print("[decode bs1, BM=16 (rows 1)]")
    for c in O.DECODE_CTX:
        x = S.decode_args(kv, c)
        ref = C.ref(x)
        o = {arm: run(arm, x, 1) for arm in mods}
        for arm in mods:
            e = T.rel_err(o[arm], ref)
            t = S.graph_time(lambda: run(arm, x, 1))
            print(f"  ctx {c:5d} {arm:5s} {t:8.2f} us  {c * O.KVH * B.KV_BYTES / t / 1e3:6.1f} GB/s  max/mean rel err {e[0]:.1e}/{e[1]:.1e}")
        print(f"  ctx {c:5d} arith vs lut bit-identical: {torch.equal(o['arith'], o['lut'])}")


if __name__ == "__main__":
    main()
