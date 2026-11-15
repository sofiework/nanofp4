"""nsys driver for the fp4 paged-attn read kernel (nanovllm/layers/paged_attn.py).

Same shapes as bench_paged_attn.py, but each measured region is wrapped in an NVTX range and the
profiler is started only after JIT compile + clock warmup, so the report contains the steady-state
kernel and nothing else.

Run:  nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=repeat \
        -o pa_prof python prof_paged_attn.py
"""
import time

import torch

from bench_paged_attn import SCALE, SHAPES, build
from nanovllm.layers.paged_attn import paged_attn

ITERS = 20
WARMUP_S = 1.0


def main():
    print(f"dev={torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)}")
    for name, num_seqs, q_rows, ctx in SHAPES:
        q, kc, vc, ks, vs, bt, q_seq, q_ctx = build(num_seqs, q_rows, ctx)

        def call():
            return paged_attn(q, kc, vc, bt, q_seq, q_ctx, SCALE, "fp4", ks, vs)

        call()                       # triton JIT
        torch.cuda.synchronize()
        t0 = time.perf_counter()     # clocks: an idle GPU reads ~2x slow
        while time.perf_counter() - t0 < WARMUP_S:
            call()
            torch.cuda.synchronize()

        tag = f"{name}_B{num_seqs}_Nq{num_seqs * q_rows}_ctx{ctx}"
        torch.cuda.profiler.start()
        torch.cuda.nvtx.range_push(tag)
        for _ in range(ITERS):
            call()
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        print(f"  captured {tag} x{ITERS}", flush=True)

        del q, kc, vc, ks, vs, bt, q_seq, q_ctx
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
