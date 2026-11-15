#!/usr/bin/env python3
"""KV scale via MMA against a diagonal scale matrix, KV kept in registers (paged_attn_mma_scale.cu) vs
paged_attn_minimal.cu (smem dequant, LUT decode). Prefill only: BN=32, 4 warps, BM=32 (rows 4: 2 row tiles x 2 col
halves) or BM=64 (rows 8: 4 row tiles, warps split BM only).
Shape as bench_opt_paged.py prefill: 2048 query rows over a 2048-token causal ctx, fp4 KV + e4m3 scale (sm_89+).
Modules: paged_attn_cu.so (build.sh) and pa_mma.so (build_mma.sh) next to this file.
    python bench_cu_mma.py                         # check + timing
    python bench_cu_mma.py --mode ncu --arm 1 --bm 64   # 2 launches, for ncu (--launch-skip 1); arm 0 / 1 / 2
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_opt_paged as O
import torch
B, C, T = O.B, O.C, O.T
WARPS = 4
ARMS = {0: "smem dequant (LUT)", 1: "MMA scale S / P", 2: "MMA scale KV"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("table", "ncu"), default="table")
    ap.add_argument("--arm", type=int, choices=tuple(ARMS), default=1)
    ap.add_argument("--bm", type=int, choices=(32, 64), nargs="+", default=[32, 64])
    a = ap.parse_args()
    assert torch.cuda.get_device_capability() >= (8, 9), "e4m3 scales need sm_89+"
    B.H, B.KVH, B.D, B.BLOCK, B.SCALE = O.H, O.KVH, O.D, O.BLOCK, O.D ** -0.5
    B.SCALE_DTYPE = torch.float8_e4m3fn
    B.KV_BYTES = 2 * (O.D // 2 + (O.D // 16) * B.SCALE_DTYPE.itemsize)
    torch.manual_seed(0)
    cu = C.load_cuda()
    import pa_mma
    x = O.prefill_steps()[0]
    q, kc, vc, bt, q_seq, q_ctx, sc, _, ks, vs = x

    def run(arm, bm):
        rows = bm // (O.H // O.KVH)
        if arm == 0:
            return cu.paged_attn(*x, rows, WARPS)
        return pa_mma.paged_attn(q, kc, vc, bt, q_seq, q_ctx, sc, ks, vs, arm, rows)

    if a.mode == "ncu":
        run(a.arm, a.bm[0]); run(a.arm, a.bm[0]); torch.cuda.synchronize()
        return
    print(f"dev={torch.cuda.get_device_name(0)} scale=e4m3 BN=32 warps={WARPS}")
    ref = C.ref(x)
    flops = 4 * O.H * O.D * sum(range(1, O.PREFILL_LEN + 1))
    for bm in a.bm:
        base = run(0, bm)
        for arm, name in ARMS.items():
            out = run(arm, bm)
            e = T.rel_err(out, ref)
            d = (out.float() - base.float()).abs()
            t, _ = C.time_steps(lambda *y: run(arm, bm), [x], reps=30)
            print(f"  BM={bm} {arm} {name:20s} {t:8.1f} us  {flops / t / 1e6:6.1f} TFLOPS  max/mean rel err "
                  f"{e[0]:.1e}/{e[1]:.1e} {'ok' if e[0] < C.TOL_MAX and e[1] < T.TOL_BF16_MEAN else 'FAIL'}  vs arm 0: "
                  f"max abs {d.max().item():.2e}, {(d > 0).float().mean().item() * 100:.3f}% differ")


if __name__ == "__main__":
    main()
