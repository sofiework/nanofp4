#!/usr/bin/env python3
"""opt_paged.md benchmark of nanovllm/layers/paged_attn_triton.py (fp4 KV, e4m3 scales on sm_89).

Qwen3-32B attention: H=64, KVH=8, D=128, paged block 256; 64 layers launch the same kernel.
  prefill: batch 32 x 2048 ctx, max_num_batched_tokens = 2048 -> every chunked-prefill step is one
           whole seq: 2048 query rows over a 2048-token causal ctx; 32 identical steps.
           TTFT (attention share) of request i = i steps x 64 layers.
  decode : batch 1, prompt 1 token, decode until ctx = max_context_len (1024 / 2048 / 4096);
           ITL (attention share) = mean step x 64 layers.

    python bench_opt_paged.py                                  # check + timing table
    python bench_opt_paged.py --mode prefill --rows 4          # launches only, for ncu
    python bench_opt_paged.py --mode decode --ctx 4096         # launches only (last step = ctx 4096)
"""
import argparse, sys, types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT, ROOT / "tests", ROOT / "benchmarks"):
    sys.path.insert(0, str(p))
pkg = types.ModuleType("nanovllm")
pkg.__path__ = [str(ROOT / "nanovllm")]
sys.modules["nanovllm"] = pkg

import torch

from nanovllm.layers.paged_attn_triton import paged_attn
import bench_paged_attn as B
import bench_paged_attn_cu as C          # ref(), time_steps(), TOL_MAX, shape constants
import test_paged_attn as T

H, KVH, D, BLOCK, LAYERS = C.H, C.KVH, C.D, C.BLOCK, 64
PREFILL_SEQS, PREFILL_LEN = 32, 2048
DECODE_CTX = (1024, 2048, 4096)
ROWS = (1, 4, 8)                          # BM = rows x 8 = 8 (padded 16) / 32 / 64


def prefill_steps():
    q, kc, vc, ks, vs, bt, q_seq, q_ctx = B.build(1, PREFILL_LEN, PREFILL_LEN)
    return [(q, kc, vc, bt, q_seq, q_ctx, B.SCALE, "fp4", ks, vs)]


def decode_steps(max_ctx):
    q, kc, vc, ks, vs, bt, q_seq, _ = B.build(1, 1, max_ctx)
    return [(q, kc, vc, bt, q_seq, torch.full((1,), c, dtype=torch.int32, device="cuda"), B.SCALE, "fp4", ks, vs)
            for c in range(2, max_ctx + 1)]


def run(a, rows):
    return paged_attn(*a, rows=rows)


def check(steps, rows, every):
    worst = (0., 0.)
    for i, a in enumerate(steps):
        if i % every and i != len(steps) - 1:
            continue
        e = T.rel_err(run(a, rows), C.ref(a))
        worst = (max(worst[0], e[0]), max(worst[1], e[1]))
    ok = worst[0] < C.TOL_MAX and worst[1] < T.TOL_BF16_MEAN
    return ok, f"max/mean rel err {worst[0]:.1e}/{worst[1]:.1e} {'ok' if ok else 'FAIL'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("table", "prefill", "decode"), default="table")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=4096)
    args = ap.parse_args()

    fp8_ok = torch.cuda.get_device_capability() >= (8, 9)
    B.H, B.KVH, B.D, B.BLOCK, B.SCALE = H, KVH, D, BLOCK, D ** -0.5
    B.SCALE_DTYPE = torch.float8_e4m3fn if fp8_ok else torch.float32
    B.KV_BYTES = 2 * (D // 2 + (D // 16) * B.SCALE_DTYPE.itemsize)
    torch.manual_seed(0)

    if args.mode != "table":       # under ncu: warmup launch, then the profiled (last) launch
        steps = prefill_steps() if args.mode == "prefill" else decode_steps(args.ctx)
        rows = args.rows if args.mode == "prefill" else 1
        run(steps[-1], rows)
        run(steps[-1], rows)
        torch.cuda.synchronize()
        return

    print(f"dev={torch.cuda.get_device_name(0)} kv=fp4 scale={'e4m3' if fp8_ok else 'fp32'} "
          f"H={H} KVH={KVH} D={D} block={BLOCK} BN=32 num_warps=4")
    ok = True
    st = prefill_steps()
    print(f"\n[prefill: {PREFILL_SEQS} seqs x {PREFILL_LEN}, chunk 2048 -> {PREFILL_SEQS} steps of 2048 rows]")
    print(f"  {'BM':>4s} {'rows':>4s} {'step us':>9s} {'x64 layer ms':>13s} {'TTFT mean ms':>13s} {'TTFT last ms':>13s} {'TFLOPS':>7s}  check")
    flops = 4 * H * D * sum(range(1, PREFILL_LEN + 1))      # QK^T + PV over the causal triangle
    for rows in ROWS:
        good, line = check(st, rows, 1)
        ok &= good
        t, _ = C.time_steps(lambda *a: run(a, rows), st, reps=20)
        layer = t * LAYERS / 1e3
        print(f"  {max(16, rows * 8):4d} {rows:4d} {t:9.1f} {layer:13.2f} {layer * (PREFILL_SEQS + 1) / 2:13.1f} "
              f"{layer * PREFILL_SEQS:13.1f} {flops / t / 1e6:7.1f}  {line}")
    del st
    torch.cuda.empty_cache()

    print(f"\n[decode: batch 1, prompt 1 token, decode to max ctx]")
    print(f"  {'max ctx':>7s} {'steps':>6s} {'mean step us':>13s} {'last step us':>13s} {'ITL mean ms':>12s} {'ITL last ms':>12s} {'KV GB/s last':>13s}  check")
    for mc in DECODE_CTX:
        st = decode_steps(mc)
        good, line = check(st, 1, 256)
        ok &= good
        tot, per = C.time_steps(lambda *a: run(a, 1), st, reps=5)
        mean = tot / len(st)
        gbs = mc * KVH * B.KV_BYTES / per[-1] / 1e3
        print(f"  {mc:7d} {len(st):6d} {mean:13.2f} {per[-1]:13.2f} {mean * LAYERS / 1e3:12.3f} "
              f"{per[-1] * LAYERS / 1e3:12.3f} {gbs:13.1f}  {line}")
        del st
        torch.cuda.empty_cache()
    print("\nALL PASS" if ok else "\nSOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
