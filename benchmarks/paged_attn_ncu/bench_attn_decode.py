#!/usr/bin/env python3
"""attn_decode.cu (fp4_attn_dec_bn<BN>.paged_attn_decode: split-KV, merge fused into the last block) vs current attn.cu
decode (fp4_attn.paged_attn rows 1 + split-KV + merge kernel) on synthetic fp4 KV, Qwen3-32B shapes (64 q heads,
8 kv heads, head_dim 128, block 256), one query token per seq.
  check : batch of 3 seqs (ragged ctx) vs a torch reference, and new vs old at ctx 16384
  timing: batch 1, ctx 4096 / 16384 / 32768, splits sweep (cuda events)
  --ncu BN SPLITS: one launch at batch 1 ctx 16384 inside cudaProfilerStart/Stop"""
import sys, importlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import fp4_attn
torch.manual_seed(0)
H, KVH, D, BS = 64, 8, 128, 256
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device="cuda")
BNS = [b for b in (64, 128) if (Path(__file__).parent / f"fp4_attn_dec_bn{b}.so").exists()]
mods = {b: importlib.import_module(f"fp4_attn_dec_bn{b}") for b in BNS}


def case(ctxs):
    nblk = [(c + BS - 1) // BS for c in ctxs]
    tot = sum(nblk)
    kc = torch.randint(0, 256, (tot, BS, KVH, D // 2), dtype=torch.uint8, device="cuda")
    vc = torch.randint(0, 256, (tot, BS, KVH, D // 2), dtype=torch.uint8, device="cuda")
    ks = torch.randint(0x28, 0x38, (tot, BS, KVH, D // 16), dtype=torch.uint8, device="cuda")   # e4m3 ~0.06..0.5
    vs = torch.randint(0x28, 0x38, (tot, BS, KVH, D // 16), dtype=torch.uint8, device="cuda")
    q = torch.randn(len(ctxs), H, D, dtype=torch.bfloat16, device="cuda")
    perm = torch.randperm(tot, dtype=torch.int32, device="cuda")
    bt = torch.zeros(len(ctxs), max(nblk), dtype=torch.int32, device="cuda")
    o = 0
    for i, n in enumerate(nblk): bt[i, :n] = perm[o:o + n]; o += n
    q_seq = torch.arange(len(ctxs), dtype=torch.int32, device="cuda")
    q_ctx = torch.tensor(ctxs, dtype=torch.int32, device="cuda")
    return q, kc, vc, bt, q_seq, q_ctx, ks, vs


def dequant(cache, sc, blocks, ctx):
    rows = cache[blocks.long()].reshape(-1, KVH, D // 2)[:ctx]
    vals = torch.stack([E2M1[(rows & 0xF).long()], E2M1[(rows >> 4).long()]], -1).reshape(-1, KVH, D)
    s = sc[blocks.long()].reshape(-1, KVH, D // 16)[:ctx].view(torch.float8_e4m3fn).float()
    return vals * s.repeat_interleave(16, -1)


def reference(a):
    q, kc, vc, bt, q_seq, q_ctx, ks, vs = a
    outs = []
    for i in range(q.shape[0]):
        c = int(q_ctx[i])
        k = dequant(kc, ks, bt[i], c).repeat_interleave(H // KVH, 1)
        v = dequant(vc, vs, bt[i], c).repeat_interleave(H // KVH, 1)
        s = torch.einsum("hd,thd->ht", q[i].float(), k) * D ** -0.5
        outs.append(torch.einsum("ht,thd->hd", s.softmax(-1), v))
    return torch.stack(outs)


new = lambda m, a, sp: m.paged_attn_decode(a[0], a[1], a[2], a[3], a[4], a[5], D ** -0.5, a[6], a[7], sp)
old = lambda a, sp: fp4_attn.paged_attn(a[0], a[1], a[2], a[3], a[4], a[5], D ** -0.5, a[6], a[7], 1, sp)

if "--ncu" in sys.argv:
    i = sys.argv.index("--ncu"); bn, sp = int(sys.argv[i + 1]), int(sys.argv[i + 2])
    a = case([16384])
    new(mods[bn], a, sp); torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart(); new(mods[bn], a, sp); torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
    sys.exit()

a = case([700, 5000, 300]); ref = reference(a)
for bn, m in mods.items():
    for sp in (1, 4, 32):
        print(f"check bn{bn} splits {sp:2d} vs torch (ctx 700/5000/300): max abs err "
              f"{(new(m, a, sp).float() - ref).abs().max().item():.4f}")
print(f"check old splits 32 vs torch: max abs err {(old(a, 32).float() - ref).abs().max().item():.4f}")


def bench(f, iters=200):
    for _ in range(10): f()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters): f()
    en.record(); torch.cuda.synchronize()
    return st.elapsed_time(en) / iters * 1e3


for ctx in (4096, 16384, 32768):
    a = case([ctx])
    kv_bytes = 2 * ctx * KVH * (D // 2 + D // 16)
    o_old = old(a, 32)
    t = bench(lambda: old(a, 32))
    print(f"ctx {ctx:5d} old  splits 32: {t:7.1f} us  {kv_bytes / t / 1e3:5.0f} GB/s")
    for bn, m in mods.items():
        for sp in (8, 16, 32, 64):
            d = (new(m, a, sp).float() - o_old.float()).abs().max().item()
            t = bench(lambda: new(m, a, sp))
            print(f"ctx {ctx:5d} bn{bn:<3d} splits {sp:2d}: {t:7.1f} us  {kv_bytes / t / 1e3:5.0f} GB/s  (vs old {d:.4f})",
                  flush=True)
