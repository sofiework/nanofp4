#!/usr/bin/env python3
"""Paged-KV attention read: the minimal CUDA kernel (nanovllm/layers/paged_attn_minimal.cu) vs the
Triton kernel it ports (nanovllm/layers/paged_attn.py). Same algorithm — program per (query row, KV
head), BLOCK_N = 32 token tiles, online softmax, in-loop fp4 dequant.

Model: Qwen3-32B official config — 64 q heads, 8 KV heads, head_dim 128 (one attention layer; all 64
layers launch the identical kernel). nano-vllm's paged block = 256 tokens, fp4 KV + e4m3 scales (fp32
scales on sm_86, where triton can't compile e4m3).
  prefill: one seq, 2048 query rows over a 2048-token causal context (row r attends [0, r])
  decode : batch 1 and batch 64, prompt = 1 token each, generate 1024 tokens -> 1024 decode steps,
           step t attends ctx = t + 1 (the prompt token + every token generated so far, incl. this
           step's input); q/o [batch, 64, 128]

    python bench_paged_attn_cu.py                           # correctness + timing, both kernels
    python bench_paged_attn_cu.py --mode prefill --impl cuda --rows 8   # launches only — run under ncu
    python bench_paged_attn_cu.py --only prefill                      # check + time prefill only
    python bench_paged_attn_cu.py --mode decode  --impl triton --batch 64   # 1 warmup + 1024 steps
"""
import argparse, sys, types
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (HERE, ROOT, ROOT / "tests", ROOT / "benchmarks"):
    sys.path.insert(0, str(p))
# bare `nanovllm` package: its __init__ pulls in the whole engine (transformers, ...), the kernels need none of it
pkg = types.ModuleType("nanovllm")
pkg.__path__ = [str(ROOT / "nanovllm")]
sys.modules["nanovllm"] = pkg

import torch

from nanovllm.layers.paged_attn import paged_attn
import test_paged_attn as T
import bench_paged_attn as B

H, KVH, D, BLOCK = 64, 8, 128, 256          # Qwen3-32B: num_attention_heads, num_key_value_heads, head_dim
PREFILL_LEN = 2048
DECODE_TOKENS = 1024
DECODE_BATCHES = (1, 64)
PREFILL_ROWS = (1, 4, 8)      # CUDA query rows per CTA: BM = rows * G = 8 (padded to 16) / 32 / 64
B.H, B.KVH, B.D, B.BLOCK, B.SCALE = H, KVH, D, BLOCK, D ** -0.5
# the CUDA kernel runs both products as bf16 MMA, so P (and, with an fp32 scale, the dequantized K/V) is
# rounded to bf16 before the dot: allow 2 bf16 ulps of max error instead of the fp32 test's 1, same mean.
TOL_MAX = 2 * T.TOL_BF16


def load_cuda():
    try:
        import paged_attn_cu
        return paged_attn_cu
    except ImportError:
        from torch.utils.cpp_extension import load
        cap = "".join(map(str, torch.cuda.get_device_capability()))
        return load(name="paged_attn_cu", sources=[str(ROOT / "nanovllm/layers/paged_attn_minimal.cu")],
                    build_directory=str(HERE), extra_cuda_cflags=["-O3", "-lineinfo", f"-arch=sm_{cap}"])


def build_prefill():
    q, kc, vc, ks, vs, bt, q_seq, q_ctx = B.build(1, PREFILL_LEN, PREFILL_LEN)
    return [(q, kc, vc, bt, q_seq, q_ctx, B.SCALE, "fp4", ks, vs)]


def build_decode(batch):
    """one pool holding each seq's full 1025-token history; step t reads the first t + 1 tokens."""
    q, kc, vc, ks, vs, bt, q_seq, _ = B.build(batch, 1, DECODE_TOKENS + 1)
    ctxs = [torch.full((batch,), t + 1, dtype=torch.int32, device="cuda") for t in range(1, DECODE_TOKENS + 1)]
    return [(q, kc, vc, bt, q_seq, c, B.SCALE, "fp4", ks, vs) for c in ctxs]


def ref(a):
    """torch reference: dequantize the pool (B.build gives seq b the contiguous blocks
    [b * bps, (b + 1) * bps)), then per-row fp32 SDPA."""
    q, kc, vc, bt, q_seq, q_ctx, scale, _, ks, vs = a
    n, span = int(q_ctx.max()), bt.shape[1] * BLOCK
    kc, vc = kc.view(-1, KVH, D // 2), vc.view(-1, KVH, D // 2)
    ks, vs = ks.view(-1, KVH, D // 16).float(), vs.view(-1, KVH, D // 16).float()
    seqs = [slice(b * span, b * span + n) for b in range(bt.shape[0])]
    k = [T.deq_cache_fp4(kc[sl], ks[sl], D) for sl in seqs]
    v = [T.deq_cache_fp4(vc[sl], vs[sl], D) for sl in seqs]
    return T.ref_attn(q, k, v, q_seq, q_ctx, scale)


def check(cu, fp8_ok):
    print("[unit cases vs torch reference, q bf16 — tests/test_paged_attn.py, head_dim 128]")
    ok = True
    for case in [c for c in T.CASES if c[3] == 128]:
        name, h, kvh, d = case[:4]
        for fmt, s8 in (("", False), ("fp4", False), ("fp4", True)):
            if s8 and not fp8_ok:
                continue
            c = T.build_case(case, fmt, s8)
            q = torch.randn(c["Nq"], h, d, dtype=torch.bfloat16, device="cuda")
            a = (q, c["kc"], c["vc"], c["bt"], c["q_seq"], c["q_ctx"], d ** -0.5, fmt, c["ks"], c["vs"])
            r = T.ref_attn(q, c["k_seq"], c["v_seq"], c["q_seq"], c["q_ctx"], d ** -0.5)
            good, line = compare(cu.paged_attn(*a), paged_attn(*a), r)
            ok &= good
            tag = (fmt or "bf16") + ("/e4m3" if s8 else "/f32" if fmt else "")
            print(f"  {tag:9s} {name:16s} {line}")
    return ok


def compare(o_cu, o_tr, r):
    e_cu, e_tr, e_x = T.rel_err(o_cu, r), T.rel_err(o_tr, r), T.rel_err(o_cu, o_tr)
    good = bool(o_cu.isfinite().all()) and e_cu[0] < TOL_MAX and e_cu[1] < T.TOL_BF16_MEAN
    return good, (f"cuda max/mean={e_cu[0]:.1e}/{e_cu[1]:.1e}  triton={e_tr[0]:.1e}/{e_tr[1]:.1e}  "
                  f"cuda-vs-triton max={e_x[0]:.1e}  {'ok' if good else 'FAIL'}")


def time_steps(fn, steps, reps=5):
    """per-launch cuda-event time, median over reps, summed over the steps (us)."""
    for a in steps:
        fn(*a)
    B.timed(lambda: fn(*steps[-1]))          # warm clocks (bench_paged_attn.timed's warm-up)
    per = [[] for _ in steps]
    ev = [(torch.cuda.Event(True), torch.cuda.Event(True)) for _ in steps]
    for _ in range(reps):
        for (s, e), a in zip(ev, steps):
            s.record(); fn(*a); e.record()
        torch.cuda.synchronize()
        for i, (s, e) in enumerate(ev):
            per[i].append(s.elapsed_time(e) * 1e3)
    med = [sorted(p)[len(p) // 2] for p in per]
    return sum(med), med


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("check", "prefill", "decode"), default="check")
    ap.add_argument("--impl", choices=("cuda", "triton"), default="cuda")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1, help="decode batch")
    ap.add_argument("--rows", type=int, default=1, help="cuda prefill query rows per CTA (BM = rows * G)")
    ap.add_argument("--only", choices=("all", "prefill", "decode"), default="all")
    args = ap.parse_args()

    cap = torch.cuda.get_device_capability()
    fp8_ok = cap >= (8, 9)
    B.SCALE_DTYPE = torch.float8_e4m3fn if fp8_ok else torch.float32
    B.KV_BYTES = 2 * (D // 2 + (D // 16) * B.SCALE_DTYPE.itemsize)
    cu = load_cuda()
    torch.manual_seed(0)

    if args.mode != "check":                 # under ncu: 1 warmup launch, then exactly the profiled ones
        fn = (lambda *a: cu.paged_attn(*a, rows=args.rows)) if args.impl == "cuda" else paged_attn
        steps = build_prefill() if args.mode == "prefill" else build_decode(args.batch)
        if args.mode == "prefill":
            for _ in range(1 + args.reps):
                fn(*steps[0])
        else:
            fn(*steps[0])
            for a in steps:
                fn(*a)
        torch.cuda.synchronize()
        return

    sd = "e4m3" if fp8_ok else "fp32"
    print(f"dev={torch.cuda.get_device_name(0)} cap={cap} torch={torch.__version__} kv=fp4 scale={sd}")
    print(f"Qwen3-32B attention layer: H={H} KVH={KVH} D={D} block={BLOCK}")
    ok = check(cu, fp8_ok)

    runs = ([("prefill", 1, r) for r in PREFILL_ROWS] if args.only != "decode" else []) + \
           ([("decode", b, 1) for b in DECODE_BATCHES] if args.only != "prefill" else [])
    for mode, batch, rows in runs:
        cu_attn = lambda *a: cu.paged_attn(*a, rows=rows)
        steps = build_prefill() if mode == "prefill" else build_decode(batch)
        print(f"\n[{mode}: " + (f"1 seq, {PREFILL_LEN} rows over a {PREFILL_LEN}-token causal ctx, "
                                 f"cuda BM = {rows} rows x {H // KVH} heads = {rows * H // KVH}]" if mode == "prefill"
               else f"bs={batch}, prompt 1 token, {DECODE_TOKENS} decode steps, ctx 2..{DECODE_TOKENS + 1}]"))
        # correctness on the real shapes: prefill all rows; decode every step vs triton, ref every 64th
        worst_x, bad = 0., 0
        for i, a in enumerate(steps):
            o_cu, o_tr = cu_attn(*a), paged_attn(*a)
            worst_x = max(worst_x, T.rel_err(o_cu, o_tr)[0])
            if mode == "prefill" or i % 64 == 0 or i == len(steps) - 1:
                good, line = compare(o_cu, o_tr, ref(a))
                bad += not good
                if mode == "prefill" or not good or i == len(steps) - 1:
                    print(f"  vs torch ref (ctx={int(a[5].max())}): {line}")
        ok &= bad == 0
        print(f"  cuda-vs-triton max rel over all {len(steps)} launch(es): {worst_x:.1e}; ref failures: {bad}")

        t_tr, m_tr = time_steps(paged_attn, steps)
        t_cu, m_cu = time_steps(cu_attn, steps)
        kv_bytes = sum(int(a[5].sum()) if mode == "decode" else int(a[5].max()) for a in steps) * KVH * B.KV_BYTES
        del o_cu, o_tr
        print(f"  {'':8s} {'total us':>10s} {'per launch us':>14s} {'x64 layers us':>14s} {'KV GB/s':>8s}")
        for name, t in (("triton", t_tr), ("cuda", t_cu)):
            print(f"  {name:8s} {t:10.1f} {t / len(steps):14.2f} {t * 64:14.1f} {kv_bytes / t / 1e3:8.1f}")
        print(f"  cuda/triton time = {t_cu / t_tr:.2f}x")
        if mode == "decode":
            for lo, hi in ((0, 1), (255, 256), (511, 512), (1023, 1024)):
                print(f"    step ctx={lo + 2:5d}: triton {m_tr[lo]:7.2f} us  cuda {m_cu[lo]:7.2f} us")
        del steps
        torch.cuda.empty_cache()
    print("\nALL PASS" if ok else "\nSOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
