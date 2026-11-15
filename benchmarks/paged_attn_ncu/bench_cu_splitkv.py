#!/usr/bin/env python3
"""Split-KV decode (paged_attn_splitkv.cu: gridDim.z = splits; merge in a second kernel or fused into the last
block) vs paged_attn_minimal.cu decode.
Shape as bench_opt_paged.py decode: batch 1, one query row (BM 8 -> 16) at ctx 1024 / 2048 / 4096, Qwen3-32B
H=64 KVH=8 D=128, fp4 KV + e4m3 scale, BN 32, 4 warps. Timed from a CUDA graph of back-to-back launches.
Modules: paged_attn_cu.so (build.sh) and pa_split.so (build_splitkv.sh) next to this file.
    python bench_cu_splitkv.py                            # check + timing
    python bench_cu_splitkv.py --mode ncu --splits 32 [--fused]   # 2 launches, for ncu
"""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_v2_sweep as S
import torch
O, B, C, T = S.O, S.B, S.C, S.T
SPLITS = (1, 16, 32, 64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("table", "ncu"), default="table")
    ap.add_argument("--splits", type=int, default=32)       # 0 = paged_attn_minimal.cu
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--fused", action="store_true")
    a = ap.parse_args()
    assert S.setup(), "e4m3 scales need sm_89+"
    cu = C.load_cuda()
    import pa_split

    def run(x, splits, fused=False):
        if splits == 0:
            return cu.paged_attn(*x, 1, 4)
        q, kc, vc, bt, q_seq, q_ctx, sc, _, ks, vs = x
        return pa_split.paged_attn(q, kc, vc, bt, q_seq, q_ctx, sc, ks, vs, splits, fused)

    if a.mode == "ncu":
        x = S.decode_args(B.build(1, 1, a.ctx), a.ctx)
        run(x, a.splits, a.fused); run(x, a.splits, a.fused); torch.cuda.synchronize()
        return
    print(f"dev={torch.cuda.get_device_name(0)} decode batch 1 BM 8->16 BN 32 warps 4 scale e4m3")
    kv = B.build(1, 1, max(O.DECODE_CTX))
    print(f"  {'arm':26s} " + " ".join(f"{'ctx' + str(c) + ' us':>11s} {'GB/s':>6s}" for c in O.DECODE_CTX) + "  check")
    for sp, fused in [(0, False), (1, False)] + [(n, f) for f in (False, True) for n in SPLITS[1:]]:
        cells, worst, diff = [], (0., 0.), 0.
        for c in O.DECODE_CTX:
            x = S.decode_args(kv, c)
            out = run(x, sp, fused)
            e = T.rel_err(out, C.ref(x))
            worst = (max(worst[0], e[0]), max(worst[1], e[1]))
            diff = max(diff, (out.float() - run(x, 0).float()).abs().max().item())
            t = S.graph_time(lambda: run(x, sp, fused))
            cells.append(f"{t:11.2f} {c * O.KVH * B.KV_BYTES / t / 1e3:6.1f}")
        name = "paged_attn_minimal.cu" if sp == 0 else f"split {sp}" + (", fused merge" if fused else ", merge kernel" if sp > 1 else "")
        good = worst[0] < C.TOL_MAX and worst[1] < T.TOL_BF16_MEAN
        print(f"  {name:26s} " + " ".join(cells) + f"  max/mean rel err {worst[0]:.1e}/{worst[1]:.1e} "
              f"{'ok' if good else 'FAIL'}  max abs vs minimal {diff:.1e}")


if __name__ == "__main__":
    main()
