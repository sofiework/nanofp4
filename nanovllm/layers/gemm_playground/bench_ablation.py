#!/usr/bin/env python3
"""LUT vs arithmetic E2M1 decode, one axis, inside the stock NVFP4 GEMM (ablation_decode.py).

Both arms are the same kernel with one constexpr flipped, so split-K, tile shapes, warps and
stages are identical at every M. Shape is the Qwen3-32B merged QKV projection, K=5120 ->
N=10240, group 16, fp8_e4m3 per-group scales.

M <= 64 takes the split-K decode path (SPLIT_K=8, fp32 atomics); M > 64 is the single-shot
prefill path. Decode is DRAM bound (the whole 25 MB packed weight is streamed per token), so
the useful number there is achieved weight bandwidth, not TFLOP/s -- both are printed.

    python bench_ablation.py --out results.json
    python bench_ablation.py --single --mode lut --m 1 --reps 8      # for ncu
"""
import argparse, importlib, json, os, re, statistics, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
K_IN, N_OUT, GROUP = 5120, (64 + 2 * 8) * 128, 16      # merged QKV: 64 q heads + 8 kv + 8 kv, d=128
MODES = ("arith", "lut")
M_DECODE = (1, 8, 64)
M_PREFILL = (128, 512, 2048)
_E2M1_GRID = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
_E2M1_LUT = torch.cat([_E2M1_GRID, -_E2M1_GRID])


@torch.no_grad()
def quantize(w, gs=GROUP):
    o, i = w.shape
    wg = w.float().reshape(o, -1, gs)
    sc = (wg.abs().amax(-1, keepdim=True) / 6.0).clamp_min(1e-12)
    sc = sc.to(torch.float8_e4m3fn).float().clamp_min(1e-12)
    wu = wg / sc
    g = _E2M1_GRID.to(w.device)
    idx = torch.bucketize(wu.abs(), (g[1:] + g[:-1]) / 2)
    code = (idx + (wu < 0).to(idx.dtype) * 8).reshape(o, i).to(torch.uint8)
    return (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous(), sc.reshape(o, -1).to(torch.float16).contiguous()


@torch.no_grad()
def dequant(packed, scale, g, gs=GROUP):
    lut = _E2M1_LUT.to(packed.device, torch.float32)
    o, pin = packed.shape
    w = torch.empty(o, pin * 2, device=packed.device, dtype=torch.float32)
    w[:, 0::2] = lut[(packed & 0x0F).long()]
    w[:, 1::2] = lut[(packed >> 4).long()]
    w = (w.reshape(o, -1, gs) * scale.float().reshape(o, -1, 1)).reshape(o, pin * 2)
    return w * g.float().reshape(o, 1)


def bench_ms(fn, warm=10, it=30):
    """(median, min) ms. Clocks are not locked on a shared node, so the min is the honest
    comparator and a median far above it means the sample was disturbed."""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(it)]
    for s, e in ev:
        s.record(); fn(); e.record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) for s, e in ev)
    return statistics.median(ts), ts[0]


def kernel_stats(mod):
    """Registers / spills / smem per compiled variant. Keyed by (tile, split_k, decode), pulled
    out of the trailing constexprs of triton's cache key -- the last two are SCALE_FP8, DECODE_LUT."""
    rows = []
    try:
        cache = mod._abl_gemm_kernel.device_caches[0][0]
    except Exception as e:
        return [{"_error": f"{type(e).__name__}: {e}"}]
    for key, k in cache.items():
        cs = re.findall(r"\('constexpr', ([^)]*)\)", str(key))[-7:]
        if len(cs) != 7:
            continue
        group, bm, bn, bk, sk, fp8, lut = cs
        row = dict(decode="lut" if lut == "True" else "arith",
                   tile=f"{bm}x{bn}x{bk}", split_k=int(sk), scale_fp8=(fp8 == "True"),
                   num_warps=getattr(k.metadata, "num_warps", None),
                   n_regs=k.n_regs, n_spills=k.n_spills, smem=getattr(k.metadata, "shared", None))
        if row not in rows:
            rows.append(row)
    rows.sort(key=lambda r: (r["tile"], r["split_k"], r["decode"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true", help="one mode, one M, no printing (ncu target)")
    ap.add_argument("--mode", default="arith", choices=list(MODES))
    ap.add_argument("--m", type=int, default=1)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--scale-dtype", default="fp8", choices=("fp8", "fp16"),
                    help="per-group scale dtype. fp8_e4m3 is the real checkpoint format and needs\n"
                         "sm_89; fp16 is the sm_86 fallback for correctness-only runs.")
    ap.add_argument("--out", default=os.path.join(HERE, "results_ablation.json"))
    a = ap.parse_args()
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    abl = importlib.import_module("ablation_decode")

    dev = "cuda"
    torch.manual_seed(0)
    w = torch.randn(N_OUT, K_IN, device=dev, dtype=torch.bfloat16) * 0.05
    packed, scale = quantize(w)
    del w
    sf8 = scale.to(torch.float8_e4m3fn) if a.scale_dtype == "fp8" else scale
    g = torch.ones(N_OUT, device=dev, dtype=torch.float32)
    torch.cuda.empty_cache()

    def run(mode, x):
        return abl.nvfp4_linear(x, packed, sf8, g, None, GROUP, decode=mode).to(torch.float16)

    if a.single:
        x = torch.randn(a.m, K_IN, device=dev, dtype=torch.float16)
        for _ in range(a.reps):
            run(a.mode, x)
        torch.cuda.synchronize()
        return

    gemv_max_m, split_k_env = abl._GEMV_MAX_M, abl._GEMV_SPLIT_K
    meta = dict(gpu=torch.cuda.get_device_name(0),
                cap="sm_%d%d" % torch.cuda.get_device_capability(0),
                torch=torch.__version__, triton=importlib.import_module("triton").__version__,
                K=K_IN, N=N_OUT, group=GROUP, x_dtype="float16",
                gemv_max_m=gemv_max_m, split_k=split_k_env, scale_dtype=a.scale_dtype)
    print(json.dumps(meta, indent=2), flush=True)

    # ---- correctness -------------------------------------------------------------------------
    # both arms decode onto the same 16 grid points, so at SPLIT_K=1 they must agree bit for bit.
    # the split-K path atomic-adds in a launch-dependent order, so there only a tolerance holds.
    print("\n=== correctness (vs fp32 dequant reference) ===", flush=True)
    wd = dequant(packed, sf8, g)
    print(f"{'M':>6s} {'split_k':>8s} {'arith relerr':>13s} {'lut relerr':>13s} {'lut vs arith':>13s}", flush=True)
    for M in (1, 64, 2048):
        x = torch.randn(M, K_IN, device=dev, dtype=torch.float16)
        ref = x.float() @ wd.t()
        ya, yl = run("arith", x).float(), run("lut", x).float()
        rel = lambda y: ((y - ref).abs().mean() / ref.abs().mean()).item()
        delta = (yl - ya).abs().max().item()
        sk = split_k_env if M <= gemv_max_m else 1
        tag = "exact" if delta == 0.0 else f"{delta:.3e}"
        print(f"{M:6d} {sk:8d} {rel(ya):13.3e} {rel(yl):13.3e} {tag:>13s}", flush=True)
        del x, ref, ya, yl
    del wd
    torch.cuda.empty_cache()

    # ---- timing ------------------------------------------------------------------------------
    # bytes that must cross DRAM at least once: packed weight + per-group fp8 scales + x + y.
    w_bytes = N_OUT * K_IN // 2 + N_OUT * (K_IN // GROUP) + N_OUT * 4
    print("\n=== timing (median and min of 30, 10 warmup) ===", flush=True)
    print(f"{'M':>6s} {'sk':>3s} {'arith ms':>10s} {'lut ms':>10s} {'lut/arith':>10s} "
          f"{'arith TF':>9s} {'lut TF':>9s} {'arith GB/s':>11s} {'lut GB/s':>11s} "
          f"{'min arith':>9s} {'min lut':>9s} {'min r':>9s}", flush=True)
    rows = []
    for M in M_DECODE + M_PREFILL:
        x = torch.randn(M, K_IN, device=dev, dtype=torch.float16)
        res = {m: bench_ms(lambda m=m: run(m, x)) for m in MODES}
        t = {m: res[m][0] for m in MODES}
        tmin = {m: res[m][1] for m in MODES}
        flop = 2.0 * M * N_OUT * K_IN
        byts = w_bytes + M * K_IN * 2 + M * N_OUT * 2
        tf = {m: flop / (t[m] * 1e-3) / 1e12 for m in MODES}
        gb = {m: byts / (t[m] * 1e-3) / 1e9 for m in MODES}
        sk = split_k_env if M <= gemv_max_m else 1
        rows.append(dict(M=M, split_k=sk, ms=t, ms_min=tmin, tflops=tf, gbps=gb,
                         speedup_lut_over_arith=t["arith"] / t["lut"],
                         speedup_min=tmin["arith"] / tmin["lut"]))
        print(f"{M:6d} {sk:3d} {t['arith']:10.4f} {t['lut']:10.4f} {t['lut']/t['arith']:9.2f}x "
              f"{tf['arith']:9.1f} {tf['lut']:9.1f} {gb['arith']:11.1f} {gb['lut']:11.1f} "
              f"{tmin['arith']:9.4f} {tmin['lut']:9.4f} {tmin['lut']/tmin['arith']:8.2f}x", flush=True)
        del x
        torch.cuda.empty_cache()

    stats = kernel_stats(abl)
    print("\n=== compiled kernel resources (ptxas, per specialization) ===", flush=True)
    print(f"{'tile BMxBNxBK':>14s} {'sk':>3s} {'decode':>7s} {'warps':>6s} {'regs':>5s} "
          f"{'spills':>7s} {'smem B':>8s}", flush=True)
    for r in stats:
        if "_error" in r:
            print("  " + r["_error"], flush=True); continue
        print(f"{r['tile']:>14s} {r['split_k']:3d} {r['decode']:>7s} {str(r['num_warps']):>6s} "
              f"{r['n_regs']:5d} {r['n_spills']:7d} {str(r['smem']):>8s}", flush=True)

    with open(a.out, "w") as f:
        json.dump(dict(meta=meta, rows=rows, kernel_stats=stats), f, indent=2)
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
