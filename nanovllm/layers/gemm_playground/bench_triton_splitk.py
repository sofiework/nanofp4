#!/usr/bin/env python3
"""Triton split-K vs no-split-K, from nvfp4_gemm.py. Merged QKV, K=5120 -> N=10240.

Same harness as bench_splitk.py (the CUDA A/B), so the two tables are directly comparable.

    python bench_triton_splitk.py
    python bench_triton_splitk.py --single --mod triton_splitk --m 1
"""
import argparse, importlib, json, os, statistics, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
K_IN, N_OUT, GROUP = 5120, (64 + 2 * 8) * 128, 16
GEMV_MAX_M, SPLIT_K = 64, 8
_E2M1_GRID = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
_E2M1_LUT = torch.cat([_E2M1_GRID, -_E2M1_GRID])


@torch.no_grad()
def quantize(w, gs=16):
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
def dequant(packed, scale, g, gs=16):
    lut = _E2M1_LUT.to(packed.device, torch.float32)
    o, pin = packed.shape
    w = torch.empty(o, pin * 2, device=packed.device, dtype=torch.float32)
    w[:, 0::2] = lut[(packed & 0x0F).long()]
    w[:, 1::2] = lut[(packed >> 4).long()]
    w = (w.reshape(o, -1, gs) * scale.float().reshape(o, -1, 1)).reshape(o, pin * 2)
    return w * g.float().reshape(o, 1)


def block_mn(m):
    return (16, 64) if m <= 16 else ((64, 128) if m <= 64 else (128, 128))


def ctas(M, split):
    # split-K only engages at M <= GEMV_MAX_M; above it the split variant takes the same
    # config as the no-split one, so the two CTA counts must agree there.
    sk = SPLIT_K if (split and M <= GEMV_MAX_M) else 1
    bm, bn = block_mn(16 if sk > 1 else M)   # _select_config enters at the BLOCK_M=16 row when splitting
    return -(-M // bm) * (-(-N_OUT // bn)) * sk


def run(mod, x, packed, sf8, g):
    return mod.nvfp4_linear(x, packed, sf8, g, None, GROUP)


def bench_ms(fn, warm, it):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(it)]
    for s, e in ev:
        s.record(); fn(); e.record()
    torch.cuda.synchronize()
    return statistics.median(sorted(s.elapsed_time(e) for s, e in ev))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--mod", default="triton_splitk", choices=["triton_splitk", "triton_nosplitk"])
    ap.add_argument("--m", type=int, default=1)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "results_triton_splitk.json"))
    a = ap.parse_args()
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    dev = "cuda"
    torch.manual_seed(0)
    w = torch.randn(N_OUT, K_IN, device=dev, dtype=torch.bfloat16) * 0.05
    packed, scale = quantize(w, GROUP)
    sf8 = scale.to(torch.float8_e4m3fn)
    g = torch.ones(N_OUT, device=dev, dtype=torch.float32)

    if a.single:
        m = importlib.import_module(a.mod)
        x = torch.randn(a.m, K_IN, device=dev, dtype=torch.float16)
        for _ in range(a.reps):
            run(m, x, packed, sf8, g)
        torch.cuda.synchronize()
        return

    mods = {n: importlib.import_module(n) for n in ("triton_splitk", "triton_nosplitk")}
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(0),
                          cap="sm_%d%d" % torch.cuda.get_device_capability(0),
                          K=K_IN, N=N_OUT, split_k=SPLIT_K, gemv_max_m=GEMV_MAX_M), indent=2), flush=True)

    print("\n=== correctness ===", flush=True)
    wd = dequant(packed, sf8, g, GROUP)
    for M in (1, 64, 2048):
        x = torch.randn(M, K_IN, device=dev, dtype=torch.float16)
        ref = x.float() @ wd.t()
        line = f"  M={M:5d}"
        for n, m in mods.items():
            y = run(m, x, packed, sf8, g).float()
            line += f"  {n}={((y - ref).abs().mean() / ref.abs().mean()).item():.3e}"
        print(line, flush=True)
        del x, ref
    del wd
    torch.cuda.empty_cache()

    print("\n=== timing (median ms) ===", flush=True)
    print(f"{'M':>6s} {'CTAs(no-sk)':>12s} {'CTAs(sk)':>9s} {'splitk':>9s} {'nosplit':>9s} {'speedup':>8s}", flush=True)
    rows = []
    for M in (1, 8, 32, 64, 512, 2048):
        x = torch.randn(M, K_IN, device=dev, dtype=torch.float16)
        it = 50 if M <= 64 else 10
        ts = bench_ms(lambda: run(mods["triton_splitk"], x, packed, sf8, g), 10, it)
        tn = bench_ms(lambda: run(mods["triton_nosplitk"], x, packed, sf8, g), 10, it)
        c_no, c_sk = ctas(M, False), ctas(M, True)
        rows.append(dict(M=M, splitk_ms=ts, nosplit_ms=tn, ctas_nosplit=c_no, ctas_splitk=c_sk))
        print(f"{M:6d} {c_no:12d} {c_sk:9d} {ts:9.4f} {tn:9.4f} {tn/ts:7.2f}x", flush=True)
        del x
        torch.cuda.empty_cache()
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
