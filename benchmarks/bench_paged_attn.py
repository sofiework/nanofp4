"""fp4 paged-attn read microbench (the kernel in nanovllm/layers/paged_attn.py).

Originally written to settle E2M1 nibble -> value by LUT gather vs arithmetic (_e2m1_decode). Measured
on a 4090 (warm clocks, A/B interleaved): bit-identical outputs and arithmetic faster on every shape —
1.10x at batch 1-8, 1.26x at batch 32, 1.31x on prefill — so the LUT path is gone and this now just
times the kernel. End to end the rewritten kernel is 1.13-1.34x the old LUT one, bit-identical.

Then the grid went from (Nq, H) to (Nq, KVH): one program per GQA group reads K/V once for its G = 8
query heads instead of G times, with tl.dot over a [16, D] q tile and a BLOCK_N=32 token tile (which
also stopped the register spilling). vs the per-q-head kernel: 1.21x at batch 1 (only 8 programs, so
the GPU is idle — split-KV belongs here), 13x at batch 8, 27-29x at batch 32, 32x on prefill.

Note when editing the kernel: small source changes move triton's register allocation a lot — inlining
the nibble select into the decode call cost 2.2x. Re-run this bench after touching the loop body.

Shapes: Qwen3-32B TP1 (H=64, KVH=8, D=128, block 256) — decode (one query row per seq) at batch
1/8/32 x ctx 1k/4k/16k, plus a verify/prefill shape (2048 query rows over one 2048-token seq).
Run:  python bench_paged_attn.py
"""
import time

import torch
import triton

from nanovllm.layers.paged_attn import paged_attn, store_kv_quant

H, KVH, D, BLOCK = 64, 8, 128, 256
SCALE = D ** -0.5
SCALE_DTYPE = torch.float8_e4m3fn            # fp32 -> e4m3 block scale: KV 96 -> 72 KB/token
KV_BYTES = 2 * (D // 2 + (D // 16) * SCALE_DTYPE.itemsize)   # per (token, kv head): K+V codes + scales
# (name, num_seqs, q_rows_per_seq, ctx)
SHAPES = ([("decode", b, 1, c) for b in (1, 8, 32) for c in (1024, 4096, 16384)]
          + [("prefill", 1, 2048, 2048)])


def build(num_seqs, q_rows, ctx):
    """fp4 pool sized for num_seqs x ctx, filled through the real store kernel (contiguous block ids
    here — non-contiguous block tables are tests/test_paged_attn.py's job)."""
    bps = triton.cdiv(ctx, BLOCK)
    nb = num_seqs * bps
    k_cache = torch.empty(nb, BLOCK, KVH, D // 2, dtype=torch.uint8, device="cuda")
    v_cache = torch.empty_like(k_cache)
    k_scale = torch.empty(nb, BLOCK, KVH, D // 16, dtype=SCALE_DTYPE, device="cuda")
    v_scale = torch.empty_like(k_scale)
    bt = torch.arange(nb, dtype=torch.int32, device="cuda").view(num_seqs, bps)
    slot = (torch.arange(num_seqs, device="cuda")[:, None] * bps * BLOCK
            + torch.arange(ctx, device="cuda")[None, :]).reshape(-1).to(torch.int32)
    kv = torch.randn(num_seqs * ctx, KVH, D, dtype=torch.bfloat16, device="cuda")
    store_kv_quant(kv, kv, k_cache, v_cache, k_scale, v_scale, slot, "fp4")
    del kv, slot
    torch.cuda.empty_cache()

    q = torch.randn(num_seqs * q_rows, H, D, dtype=torch.bfloat16, device="cuda")
    q_seq = torch.arange(num_seqs, dtype=torch.int32, device="cuda").repeat_interleave(q_rows)
    q_ctx = (ctx - q_rows + 1 + torch.arange(q_rows, dtype=torch.int32, device="cuda")).repeat(num_seqs)
    return q, k_cache, v_cache, k_scale, v_scale, bt, q_seq, q_ctx


def timed(fn, warmup=1.0, budget=0.5):
    """median us/iter over cuda-event-timed launches (median: immune to a stray clock spike). warm up
    for `warmup` seconds first — an idle 4090 sits at 210 MHz vs 3105 MHz boost, so a cold measurement
    reads ~2x slow — then time as many iters as fit in `budget` seconds (5..50)."""
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < warmup:
        fn()
        torch.cuda.synchronize()      # sync per iter: launches are async, an unsynced loop queues
                                      # thousands of them and the drain dwarfs the measurement
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    fn()
    end.record()
    torch.cuda.synchronize()
    ts = [start.elapsed_time(end) * 1e3]
    for _ in range(max(5, min(50, int(budget * 1e6 / ts[0]))) - 1):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        ts.append(start.elapsed_time(end) * 1e3)
    ts.sort()
    return ts[len(ts) // 2], len(ts)


def main():
    print(f"dev={torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)} "
          f"H={H} KVH={KVH} D={D} BLOCK={BLOCK}")
    print("BW_touch = bytes the programs request (L1/L2 side); BW_uniq = distinct KV bytes (DRAM side)")
    for name, num_seqs, q_rows, ctx in SHAPES:
        q, kc, vc, ks, vs, bt, q_seq, q_ctx = build(num_seqs, q_rows, ctx)
        t, iters = timed(lambda: paged_attn(q, kc, vc, bt, q_seq, q_ctx, SCALE, "fp4", ks, vs))
        touch = int(q_ctx.sum()) * H * KV_BYTES
        uniq = num_seqs * ctx * KVH * KV_BYTES
        print(f"  {name:7s} B={num_seqs:2d} Nq={q.shape[0]:5d} ctx={ctx:6d}  {t:9.1f}us "
              f"(n={iters:2d})  BW_touch={touch / t / 1e3:8.1f} GB/s  BW_uniq={uniq / t / 1e3:7.1f} GB/s")
        del q, kc, vc, ks, vs, bt, q_seq, q_ctx
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
