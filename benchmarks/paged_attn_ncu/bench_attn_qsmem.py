#!/usr/bin/env python3
"""attn_qsmem.cu (fp4_attn_qsmem.paged_attn_prefill) vs current attn.cu prefill (fp4_attn.paged_attn, rows 2) on
synthetic fp4 KV, Qwen3-32B shapes (64 q heads, 8 kv heads, head_dim 128, block 256).
  check : small causal case vs a torch reference (dequant + softmax), and new vs old at prefill 2048
  timing: prefill 2048 rows of one seq, causal ctx 1..2048 (cuda events)
  --ncu : one launch of each kernel inside cudaProfilerStart/Stop"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import fp4_attn, fp4_attn_qsmem
torch.manual_seed(0)
H, KVH, D, BS = 64, 8, 128, 256
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device="cuda")


def case(rows_q, ctx):
    nblk = (ctx + BS - 1) // BS
    kc = torch.randint(0, 256, (nblk, BS, KVH, D // 2), dtype=torch.uint8, device="cuda")
    vc = torch.randint(0, 256, (nblk, BS, KVH, D // 2), dtype=torch.uint8, device="cuda")
    ks = torch.randint(0x28, 0x38, (nblk, BS, KVH, D // 16), dtype=torch.uint8, device="cuda")   # e4m3 ~0.06..0.5
    vs = torch.randint(0x28, 0x38, (nblk, BS, KVH, D // 16), dtype=torch.uint8, device="cuda")
    q = torch.randn(rows_q, H, D, dtype=torch.bfloat16, device="cuda")
    bt = torch.randperm(nblk, dtype=torch.int32, device="cuda")[None]
    q_seq = torch.zeros(rows_q, dtype=torch.int32, device="cuda")
    q_ctx = torch.arange(ctx - rows_q + 1, ctx + 1, dtype=torch.int32, device="cuda")
    return q, kc, vc, bt, q_seq, q_ctx, ks, vs


def dequant(cache, sc, bt, ctx):      # [ctx, KVH, D] fp32 in logical token order
    rows = cache[bt[0].long()].reshape(-1, KVH, D // 2)[:ctx]
    vals = torch.stack([E2M1[(rows & 0xF).long()], E2M1[(rows >> 4).long()]], -1).reshape(-1, KVH, D)
    s = sc[bt[0].long()].reshape(-1, KVH, D // 16)[:ctx].view(torch.float8_e4m3fn).float()
    return vals * s.repeat_interleave(16, -1)


def reference(q, kc, vc, bt, q_ctx, ks, vs):
    ctx = int(q_ctx.max())
    k = dequant(kc, ks, bt, ctx).repeat_interleave(H // KVH, 1)          # [ctx, H, D]
    v = dequant(vc, vs, bt, ctx).repeat_interleave(H // KVH, 1)
    s = torch.einsum("rhd,thd->hrt", q.float(), k) * D ** -0.5
    mask = torch.arange(ctx, device="cuda")[None, :] >= q_ctx[:, None]
    s.masked_fill_(mask[None], -float("inf"))
    return torch.einsum("hrt,thd->rhd", s.softmax(-1), v)


new = lambda a: fp4_attn_qsmem.paged_attn_prefill(a[0], a[1], a[2], a[3], a[4], a[5], D ** -0.5, a[6], a[7])
old = lambda a: fp4_attn.paged_attn(a[0], a[1], a[2], a[3], a[4], a[5], D ** -0.5, a[6], a[7], 2, 1)

if "--ncu" in sys.argv:
    a = case(2048, 2048)
    new(a); old(a); torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart(); new(a); old(a); torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    sys.exit()

# correctness: torch reference on a small case (ragged tail: 300 rows not a multiple of the 8-row tile)
for rows_q, ctx in ((300, 300), (40, 700)):
    a = case(rows_q, ctx)
    ref = reference(a[0], a[1], a[2], a[3], a[5], a[6], a[7])
    for name, f in (("new", new), ("old", old)):
        err = (f(a).float() - ref).abs().max().item()
        print(f"check rows {rows_q} ctx {ctx} {name} vs torch: max abs err {err:.4f}  (|ref| max {ref.abs().max():.2f})")

a = case(2048, 2048)
o_new, o_old = new(a), old(a)
print(f"check prefill 2048 new vs old: max abs diff {(o_new.float() - o_old.float()).abs().max().item():.4f}")


def bench(f, iters=50):
    for _ in range(5): f()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters): f()
    en.record(); torch.cuda.synchronize()
    return st.elapsed_time(en) / iters * 1e3


flops = 4 * H * D * 2048 * 2049 / 2                    # QK^T + PV, causal
for name, f in (("new", new), ("old", old)):
    t = bench(lambda: f(a))
    print(f"prefill 2048 {name}: {t:8.1f} us  {flops / t / 1e6:6.1f} TFLOPS (causal)", flush=True)
