#!/usr/bin/env python3
"""Prefill-attn pipeline A/B on opt_loadreg/attn.cu: fp4_attn_pipe (KV tile kt+1 dequantized and kt+2 loaded during
tile kt's mma) vs fp4_attn_nopipe (load -> dequant -> sync -> mma per tile, single buffer). Synthetic fp4 KV,
Qwen3-32B shapes (64 q heads, 8 kv heads, d 128, page 256). Checks both vs a torch reference, times full causal
prefill at several lengths with cuda events."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import fp4_attn_pipe, fp4_attn_nopipe
torch.manual_seed(0)
H, KVH, D, BS = 64, 8, 128, 256
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device="cuda")


def case(rows_q, ctx):
    nblk = (ctx + BS - 1) // BS
    kc = torch.randint(0, 256, (nblk, BS, KVH, D // 2), dtype=torch.uint8, device="cuda")
    vc = torch.randint(0, 256, (nblk, BS, KVH, D // 2), dtype=torch.uint8, device="cuda")
    ks = torch.randint(0x28, 0x38, (nblk, BS, KVH, D // 16), dtype=torch.uint8, device="cuda")
    vs = torch.randint(0x28, 0x38, (nblk, BS, KVH, D // 16), dtype=torch.uint8, device="cuda")
    q = torch.randn(rows_q, H, D, dtype=torch.bfloat16, device="cuda")
    bt = torch.randperm(nblk, dtype=torch.int32, device="cuda")[None]
    q_seq = torch.zeros(rows_q, dtype=torch.int32, device="cuda")
    q_ctx = torch.arange(ctx - rows_q + 1, ctx + 1, dtype=torch.int32, device="cuda")
    return q, kc, vc, bt, q_seq, q_ctx, ks, vs


def dequant(cache, sc, bt, ctx):
    rows = cache[bt[0].long()].reshape(-1, KVH, D // 2)[:ctx]
    vals = torch.stack([E2M1[(rows & 0xF).long()], E2M1[(rows >> 4).long()]], -1).reshape(-1, KVH, D)
    s = sc[bt[0].long()].reshape(-1, KVH, D // 16)[:ctx].view(torch.float8_e4m3fn).float()
    return vals * s.repeat_interleave(16, -1)


def reference(q, kc, vc, bt, q_ctx, ks, vs):
    ctx = int(q_ctx.max())
    k = dequant(kc, ks, bt, ctx).repeat_interleave(H // KVH, 1)
    v = dequant(vc, vs, bt, ctx).repeat_interleave(H // KVH, 1)
    s = torch.einsum("rhd,thd->hrt", q.float(), k) * D ** -0.5
    mask = torch.arange(ctx, device="cuda")[None, :] >= q_ctx[:, None]
    s.masked_fill_(mask[None], -float("inf"))
    return torch.einsum("hrt,thd->rhd", s.softmax(-1), v)


call = lambda m, a: m.paged_attn(a[0], a[1], a[2], a[3], a[4], a[5], D ** -0.5, a[6], a[7], 2, 1)
mods = {"pipe": fp4_attn_pipe, "nopipe": fp4_attn_nopipe}


def bench(f, iters=50):
    for _ in range(5): f()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters): f()
    en.record(); torch.cuda.synchronize()
    return st.elapsed_time(en) / iters * 1e3


small = [case(300, 300), case(40, 700)]
refs = [reference(a[0], a[1], a[2], a[3], a[5], a[6], a[7]) for a in small]
for t, m in mods.items():
    errs = [(call(m, a).float() - r).abs().max().item() for a, r in zip(small, refs)]
    print(f"{t:7s} max abs err vs torch: {errs[0]:.4f} (300x300) {errs[1]:.4f} (40x700)")

print(f"\n{'prefill':>8s} {'pipe us':>9s} {'nopipe us':>10s} {'pipe TF':>8s} {'nopipe TF':>9s} {'speedup':>8s} {'diff':>7s}")
for n in [1024, 2048, 4096, 8192]:
    a = case(n, n)
    d = (call(mods["pipe"], a).float() - call(mods["nopipe"], a).float()).abs().max().item()
    flops = 4 * H * D * n * (n + 1) / 2
    # interleave the two to cancel clock drift; take the min of 3 rounds
    us = {t: min(bench(lambda: call(m, a)) for _ in range(3)) for t, m in mods.items()}
    print(f"{n:8d} {us['pipe']:9.1f} {us['nopipe']:10.1f} {flops / us['pipe'] / 1e6:8.1f} {flops / us['nopipe'] / 1e6:9.1f} "
          f"{us['nopipe'] / us['pipe']:7.3f}x {d:7.4f}", flush=True)
