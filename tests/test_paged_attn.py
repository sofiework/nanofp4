"""Unit test for nanovllm/layers/paged_attn.py — the quantized paged-KV read kernel + fp4 store.

Run:  python tests/test_paged_attn.py        (needs a GPU; first run pays ~1 min of triton compiles)

Checks, all against plain-torch references built from the same cache layout ModelRunner allocates:
  1. fp4 store: packed bytes / scales bit-exact vs torch (== utils.kv_quant.fake_quant_kv), head_dim
     128 and 80 (the non-pow2 NB_POW2 pad case), and slot_mapping == -1 rows left untouched
  2. bf16 read vs torch SDPA (no quant error in the way -> this catches kernel/indexing bugs)
  3. fp4 read vs dequant-then-SDPA, plus the fp4-vs-exact error for reference (~1e-2 expected)
Shapes cover decode (1 query row per seq) and varlen/verify (several rows per seq, differing q_ctx),
GQA and MHA, ctx at/around block boundaries, and shuffled (non-contiguous) physical block ids.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run without `pip install -e .`

import torch
import torch.nn.functional as F
import triton

from nanovllm.layers.paged_attn import paged_attn, store_kv_quant
from nanovllm.utils.kv_quant import fake_quant_kv

DEV = "cuda"
E2M1 = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
LUT16 = torch.tensor([(-1. if c & 8 else 1.) * E2M1[c & 7] for c in range(16)], device=DEV)
MIDS = ((E2M1[1:] + E2M1[:-1]) / 2).to(DEV)      # round-to-nearest thresholds == _fp4_encode's

TOL_F32 = 2e-6         # fp32 q/o: only the online-softmax vs one-shot summation order differs
TOL_BF16 = 4e-3        # bf16 out: one bf16 ulp is 2^-8, so the max is ulp-bound, not math-bound
TOL_BF16_MEAN = 5e-4
# fp4 read vs UNquantized attention: the quant error itself. E2M1's coarsest gap is 2 (4 -> 6) in
# units of scale = amax/6, so a single value can be off by amax/6 ~ 17% of the block max; a row with a
# short ctx averages almost nothing away, hence the loose max and the tighter mean.
TOL_FP4_MAX = 2.5e-1
TOL_FP4_MEAN = 5e-2

# (name, H, KVH, D, block_size, ctxs, q_lens)
CASES = [
    ("decode_gqa_d128", 8, 2, 128,  32, [1, 31, 32, 33, 100], [1, 1, 1, 1, 1]),
    ("varlen_gqa_d128", 8, 2, 128,  32, [40, 65, 7],          [3, 5, 7]),
    ("varlen_mha_d80",  4, 4,  80,  16, [20, 33, 5],          [4, 2, 1]),
    ("decode_blk256",   8, 2, 128, 256, [1000, 256, 257],     [1, 1, 1]),
]


def rel_err(out, ref):
    """(max, mean) error relative to |ref|.max() — robust to near-zero output elements."""
    d = (out.float() - ref.float()).abs()
    s = ref.float().abs().max().clamp_min(1e-12)
    return (d.max() / s).item(), (d.mean() / s).item()


def make_pool(num_blocks, block_size, KVH, D, fmt, scale_fp8=False):
    """ModelRunner.allocate_kv_cache's layout: one [2, L, nb, BS, KVH, chd] tensor, k/v = [0]/[1].
    Poisoned, so any read of a never-written slot shows up as NaN (bf16) / code 15 (fp4)."""
    chd, shd = (D // 2, D // 16) if fmt == "fp4" else (D, 0)
    dt = torch.uint8 if fmt == "fp4" else torch.bfloat16
    cache = torch.empty(2, 1, num_blocks, block_size, KVH, chd, dtype=dt, device=DEV)
    cache.fill_(0xFF if fmt == "fp4" else float("nan"))
    if not fmt:
        return cache[0, 0], cache[1, 0], None, None
    sdt = torch.float8_e4m3fn if scale_fp8 else torch.float32
    scale = torch.full((2, 1, num_blocks, block_size, KVH, shd), float("nan"), device=DEV).to(sdt)
    return cache[0, 0], cache[1, 0], scale[0, 0], scale[1, 0]


def ref_quant_fp4(x, scale_fp8=False):
    """torch reference for the fp4 store. x: [n, KVH, D] -> codes uint8 [n, KVH, D],
    scale [n, KVH, D//16], dequantized fp32 [n, KVH, D]. scale_fp8 rounds the scale to e4m3 BEFORE
    encoding, exactly as the kernel does (otherwise the reader would use a different scale)."""
    n, KVH, D = x.shape
    xb = x.float().reshape(n, KVH, D // 16, 16)
    scale = (xb.abs().amax(-1, keepdim=True) / 6.0).clamp_min(1e-12)     # E2M1 max = 6
    if scale_fp8:
        scale = scale.clamp(2. ** -9, 448.).to(torch.float8_e4m3fn).float()
    xs = xb / scale
    mag = torch.bucketize(xs.abs(), MIDS)                                # #{mid < |xs|}
    codes = (mag + (xs < 0).to(mag.dtype) * 8).reshape(n, KVH, D).to(torch.uint8)
    deq = (LUT16[codes.long()].reshape(n, KVH, D // 16, 16) * scale).reshape(n, KVH, D)
    return codes, scale.reshape(n, KVH, D // 16), deq


def deq_cache_fp4(packed, scale, D):
    """unpack cache bytes -> fp32 values. low nibble = even head_dim index (matches _fp4_pack)."""
    n, KVH, _ = packed.shape
    vals = torch.empty(n, KVH, D, dtype=torch.float32, device=DEV)
    vals[..., 0::2] = LUT16[(packed & 0x0F).long()]
    vals[..., 1::2] = LUT16[(packed >> 4).long()]
    return (vals.reshape(n, KVH, D // 16, 16) * scale.unsqueeze(-1)).reshape(n, KVH, D)


def ref_attn(q, k_seq, v_seq, q_seq, q_ctx, scale):
    """Row r attends over k_seq[q_seq[r]][:q_ctx[r]] — the kernel's exact semantics. fp32 SDPA with q
    pre-scaled and scale=1.0, so the multiply order matches the kernel (it scales q, then dots)."""
    H = q.shape[1]
    out = torch.empty(q.shape, dtype=torch.float32, device=DEV)
    for r, (b, ctx) in enumerate(zip(q_seq.tolist(), q_ctx.tolist())):
        g = H // k_seq[b].shape[1]
        kk = k_seq[b][:ctx].float().repeat_interleave(g, dim=1).permute(1, 0, 2)   # [H, ctx, D]
        vv = v_seq[b][:ctx].float().repeat_interleave(g, dim=1).permute(1, 0, 2)
        qq = (q[r].float() * scale).unsqueeze(1)                                   # [H, 1, D]
        out[r] = F.scaled_dot_product_attention(qq, kk, vv, scale=1.0).squeeze(1)
    return out


def build_case(case, fmt, scale_fp8=False):
    """Fill a pool through the real store path and return everything the kernel + reference need."""
    _, H, KVH, D, block_size, ctxs, q_lens = case
    B = len(ctxs)
    max_blocks = max(triton.cdiv(c, block_size) for c in ctxs)
    num_blocks = B * max_blocks + 3                                     # +3 -> some blocks unused
    perm = torch.randperm(num_blocks)                                   # non-contiguous phys ids
    block_tables = torch.full((B, max_blocks), -1, dtype=torch.int32)   # -1 pad, like the engine
    k_cache, v_cache, k_scale, v_scale = make_pool(num_blocks, block_size, KVH, D, fmt, scale_fp8)

    k_seq, v_seq, k_exact, v_exact, k_in, v_in, slots = [], [], [], [], [], [], []
    for b, ctx in enumerate(ctxs):
        nb = triton.cdiv(ctx, block_size)
        ids = perm[b * max_blocks: b * max_blocks + nb]
        block_tables[b, :nb] = ids.to(torch.int32)
        kb = torch.randn(ctx, KVH, D, dtype=torch.bfloat16, device=DEV)
        vb = torch.randn(ctx, KVH, D, dtype=torch.bfloat16, device=DEV) * 3.0    # different amax
        t = torch.arange(ctx)
        slots.append((ids[t // block_size] * block_size + t % block_size).to(torch.int32).to(DEV))
        k_in.append(kb)
        v_in.append(vb)
        k_exact.append(kb)
        v_exact.append(vb)
        # what the kernel must read back: the bf16 values, or their exact fp4 dequant
        k_seq.append(kb if not fmt else ref_quant_fp4(kb, scale_fp8)[2])
        v_seq.append(vb if not fmt else ref_quant_fp4(vb, scale_fp8)[2])

    slot_mapping, k_all, v_all = torch.cat(slots), torch.cat(k_in), torch.cat(v_in)
    if fmt:
        store_kv_quant(k_all, v_all, k_cache, v_cache, k_scale, v_scale, slot_mapping, fmt)
    else:
        k_cache.view(-1, KVH, D)[slot_mapping.long()] = k_all           # bf16 pool: no kernel
        v_cache.view(-1, KVH, D)[slot_mapping.long()] = v_all

    Nq = sum(q_lens)
    q_seq = torch.repeat_interleave(torch.arange(B, dtype=torch.int32), torch.tensor(q_lens)).to(DEV)
    local = torch.cat([torch.arange(n) for n in q_lens]).to(DEV)
    ctx_t, ql_t = torch.tensor(ctxs, device=DEV), torch.tensor(q_lens, device=DEV)
    q_ctx = ((ctx_t - ql_t)[q_seq.long()] + local + 1).to(torch.int32)  # == _varlen_query_map
    return dict(bt=block_tables.to(DEV), kc=k_cache, vc=v_cache, ks=k_scale, vs=v_scale,
                k_seq=k_seq, v_seq=v_seq, k_exact=k_exact, v_exact=v_exact,
                q_seq=q_seq, q_ctx=q_ctx, Nq=Nq)


def test_read(case, fmt, scale_fp8=False):
    name, H, KVH, D = case[0], case[1], case[2], case[3]
    c = build_case(case, fmt, scale_fp8)
    scale = D ** -0.5
    for dt, tol in ((torch.float32, TOL_F32), (torch.bfloat16, TOL_BF16)):
        q = torch.randn(c["Nq"], H, D, dtype=dt, device=DEV)
        o = paged_attn(q, c["kc"], c["vc"], c["bt"], c["q_seq"], c["q_ctx"], scale,
                       fmt, c["ks"], c["vs"])
        ref = ref_attn(q, c["k_seq"], c["v_seq"], c["q_seq"], c["q_ctx"], scale)
        mx, mn = rel_err(o, ref)
        tag = (fmt or "bf16") + ("/s8" if scale_fp8 else "")
        print(f"  {tag:8s} {name:16s} q={str(dt).rsplit('.', 1)[-1]:8s} "
              f"max_rel={mx:.2e} mean_rel={mn:.2e} tol={tol:.0e}")
        assert o.isfinite().all(), f"{name} {fmt}: non-finite out (read a poisoned slot?)"
        assert mx < tol, f"{name} {fmt} {dt}: max rel {mx:.3e} > {tol:.1e}"
        if dt is torch.bfloat16:
            assert mn < TOL_BF16_MEAN, f"{name} {fmt}: mean rel {mn:.3e} > {TOL_BF16_MEAN:.1e}"
        if fmt:
            # the quant error itself, vs attention on the unquantized k/v
            exact = ref_attn(q, c["k_exact"], c["v_exact"], c["q_seq"], c["q_ctx"], scale)
            qmx, qmn = rel_err(o, exact)
            print(f"  {'':16s} fp4-vs-exact  {'':13s} max_rel={qmx:.2e} mean_rel={qmn:.2e}")
            assert qmx < TOL_FP4_MAX, f"{name}: fp4 max error {qmx:.3e} > {TOL_FP4_MAX:.1e}"
            assert qmn < TOL_FP4_MEAN, f"{name}: fp4 mean error {qmn:.3e} > {TOL_FP4_MEAN:.1e}"


def test_store_roundtrip(D, scale_fp8=False, KVH=2, n=37, block_size=16, num_blocks=8):
    k = torch.randn(n, KVH, D, dtype=torch.bfloat16, device=DEV)
    v = torch.randn(n, KVH, D, dtype=torch.bfloat16, device=DEV) * 3.0
    kc, vc, ks, vs = make_pool(num_blocks, block_size, KVH, D, "fp4", scale_fp8)   # poisoned 0xFF / NaN
    slot = torch.randperm(num_blocks * block_size, device=DEV)[:n].to(torch.int32)
    slot[::5] = -1                                                         # rows to skip
    store_kv_quant(k, v, kc, vc, ks, vs, slot, "fp4")

    keep = slot >= 0
    assert (~keep).sum() > 0
    sl = slot[keep].long()
    for tag, x, cache, sc in (("k", k, kc, ks), ("v", v, vc, vs)):
        codes_ref, scale_ref, deq_ref = ref_quant_fp4(x[keep], scale_fp8)
        packed_ref = codes_ref[..., 0::2] | (codes_ref[..., 1::2] << 4)
        got_pack = cache.view(-1, KVH, D // 2)[sl]
        got_scale = sc.view(-1, KVH, D // 16)[sl].float()
        n_bad = int((got_pack != packed_ref).sum())
        mx, mn = rel_err(deq_cache_fp4(got_pack, got_scale, D), deq_ref)
        print(f"  store_fp4 D={D:3d} scale={'e4m3' if scale_fp8 else 'fp32'} {tag}: "
              f"bad_codes={n_bad}/{packed_ref.numel()} max_rel={mx:.2e} mean_rel={mn:.2e}")
        assert torch.equal(got_scale, scale_ref), f"{tag}: per-16-block amax/6 scale not bit-exact"
        assert n_bad == 0, f"{tag}: E2M1 codes must match bucketize on the grid midpoints exactly"
        if not scale_fp8:
            # with an fp32 scale the reference IS fake_quant_kv -> accept rate == the fake-quant number
            assert torch.equal(deq_ref.to(torch.bfloat16), fake_quant_kv(x[keep], "fp4"))

    # slot == -1 skipped, and nothing outside the kept slots was written
    untouched = torch.ones(num_blocks * block_size, dtype=torch.bool, device=DEV)
    untouched[sl] = False
    assert (kc.view(-1, KVH, D // 2)[untouched] == 0xFF).all(), "stray write / -1 slot not skipped"
    assert (vc.view(-1, KVH, D // 2)[untouched] == 0xFF).all(), "stray write / -1 slot not skipped"
    assert ks.view(-1, KVH, D // 16)[untouched].float().isnan().all()
    assert vs.view(-1, KVH, D // 16)[untouched].float().isnan().all()


def main():
    assert torch.cuda.is_available()
    torch.manual_seed(0)
    print(f"dev={torch.cuda.get_device_name(0)} cap={torch.cuda.get_device_capability(0)} "
          f"torch={torch.__version__} triton={triton.__version__}")
    print("[fp4 store roundtrip vs torch ref (== fake_quant_kv when the scale is fp32)]")
    for scale_fp8 in (False, True):
        for D in (128, 80):
            test_store_roundtrip(D, scale_fp8)
    print("[paged read vs torch SDPA]")
    for case in CASES:
        for fmt, scale_fp8 in (("", False), ("fp4", False), ("fp4", True)):
            test_read(case, fmt, scale_fp8)
    print("ALL PASS")


if __name__ == "__main__":
    main()
