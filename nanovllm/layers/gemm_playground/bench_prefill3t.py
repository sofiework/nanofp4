#!/usr/bin/env python3
"""Prefill 3-way, all Triton: LUT decode vs arithmetic decode vs stock nvfp4_gemm.py.

Merged QKV, K=5120 -> N=10240, split-K = 1 in all three (stock selects split_k=1 itself at
M > GEMV_MAX_M). Variants 1 and 2 differ in exactly one thing: the E2M1 decode. Variant 3 is
the unmodified kernel and doubles as a control -- at prefill it should land on variant 2.

x is fp16 throughout: that is the Triton kernel's internal compute dtype, so no conversion
rounding enters the error (see dtype_probe.py).

    python bench_prefill3t.py
    python bench_prefill3t.py --single --mod triton_lut --m 2048
"""
import argparse, importlib, json, os, statistics, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
K_IN, N_OUT, GROUP = 5120, (64 + 2 * 8) * 128, 16
MODS = ("triton_lut", "triton_nosplitk", "triton_splitk")
LABEL = {"triton_lut": "lut", "triton_nosplitk": "arith", "triton_splitk": "stock"}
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


def run(mod, x, packed, sf8, g):
    return mod.nvfp4_linear(x, packed, sf8, g, None, GROUP).to(torch.float16)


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
    ap.add_argument("--mod", default="triton_lut", choices=list(MODS))
    ap.add_argument("--m", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "results_prefill3t.json"))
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

    mods = {n: importlib.import_module(n) for n in MODS}
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(0),
                          cap="sm_%d%d" % torch.cuda.get_device_capability(0),
                          K=K_IN, N=N_OUT, group=GROUP, split_k=1, x_dtype="float16"), indent=2), flush=True)

    print("\n=== correctness ===", flush=True)
    wd = dequant(packed, sf8, g, GROUP)
    for M in (512, 2048):
        x = torch.randn(M, K_IN, device=dev, dtype=torch.float16)
        ref = x.float() @ wd.t()
        line = f"  M={M:5d}"
        for n in MODS:
            y = run(mods[n], x, packed, sf8, g).float()
            line += f"  {LABEL[n]}={((y - ref).abs().mean() / ref.abs().mean()).item():.3e}"
        print(line, flush=True)
        del x, ref
    del wd
    torch.cuda.empty_cache()

    print("\n=== prefill timing (median ms) ===", flush=True)
    print(f"{'M':>6s} {'lut':>10s} {'arith':>10s} {'stock':>10s} {'arith/lut':>10s} {'stock/arith':>12s}", flush=True)
    rows = []
    for M in (512, 2048):
        x = torch.randn(M, K_IN, device=dev, dtype=torch.float16)
        t = {n: bench_ms(lambda n=n: run(mods[n], x, packed, sf8, g), 5, 10) for n in MODS}
        tf = {n: 2.0 * M * N_OUT * K_IN / (t[n] * 1e-3) / 1e12 for n in MODS}
        rows.append(dict(M=M, ms={LABEL[n]: t[n] for n in MODS}, tflops={LABEL[n]: tf[n] for n in MODS}))
        print(f"{M:6d} {t['triton_lut']:10.4f} {t['triton_nosplitk']:10.4f} {t['triton_splitk']:10.4f} "
              f"{t['triton_lut']/t['triton_nosplitk']:9.2f}x {t['triton_splitk']/t['triton_nosplitk']:11.2f}x", flush=True)
        print(f"{'':6s} {tf['triton_lut']:9.1f}T {tf['triton_nosplitk']:9.1f}T {tf['triton_splitk']:9.1f}T", flush=True)
        del x
        torch.cuda.empty_cache()
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
