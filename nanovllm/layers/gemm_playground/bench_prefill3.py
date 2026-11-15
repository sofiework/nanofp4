#!/usr/bin/env python3
"""Prefill 3-way: LUT decode vs arithmetic decode vs Triton. All split-K = 1.

Merged QKV, K=5120 -> N=10240. The two CUDA variants differ in exactly one thing (the E2M1
decode); the Triton kernel is the separate implementation. Every variant gets the same bf16 x
and the same packed weight, and each does its own internal dtype conversion.

    python bench_prefill3.py
    python bench_prefill3.py --single --mod lut_cu --m 2048
"""
import argparse, importlib, json, os, statistics, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
K_IN, N_OUT, GROUP = 5120, (64 + 2 * 8) * 128, 16
MODS = ("lut_cu", "nosplit_cu", "triton_nosplitk")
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


def block_m_for(m):
    return 16 if m <= 16 else (64 if m <= 64 else 128)


def run(mod, name, x, packed, sf8, g):
    M, N = x.shape[0], packed.shape[0]
    if name == "triton_nosplitk":
        return mod.nvfp4_linear(x, packed, sf8, g, None, GROUP).to(torch.float16)
    y = torch.empty(M, N, device=x.device, dtype=torch.float16)
    fn = mod.lut_gemm if name == "lut_cu" else mod.nosplitk_gemm
    fn(x, packed, sf8.view(torch.uint8), g, y, block_m_for(M), GROUP)
    return y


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
    ap.add_argument("--mod", default="lut_cu", choices=list(MODS))
    ap.add_argument("--m", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "results_prefill3.json"))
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
        x = torch.randn(a.m, K_IN, device=dev, dtype=torch.bfloat16)
        for _ in range(a.reps):
            run(m, a.mod, x, packed, sf8, g)
        torch.cuda.synchronize()
        return

    mods = {n: importlib.import_module(n) for n in MODS}
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(0),
                          cap="sm_%d%d" % torch.cuda.get_device_capability(0),
                          K=K_IN, N=N_OUT, group=GROUP, split_k=1), indent=2), flush=True)

    print("\n=== correctness ===", flush=True)
    wd = dequant(packed, sf8, g, GROUP)
    for M in (512, 2048):
        x = torch.randn(M, K_IN, device=dev, dtype=torch.bfloat16)
        ref = x.float() @ wd.t()
        line = f"  M={M:5d}"
        for n, m in mods.items():
            y = run(m, n, x, packed, sf8, g).float()
            line += f"  {n}={((y - ref).abs().mean() / ref.abs().mean()).item():.3e}"
        print(line, flush=True)
        del x, ref
    del wd
    torch.cuda.empty_cache()

    print("\n=== prefill timing (median ms) ===", flush=True)
    print(f"{'M':>6s} {'lut_cu':>10s} {'arith_cu':>10s} {'triton':>10s} {'arith/lut':>10s} {'triton/lut':>11s}", flush=True)
    rows = []
    for M in (512, 2048):
        x = torch.randn(M, K_IN, device=dev, dtype=torch.bfloat16)
        t = {n: bench_ms(lambda n=n: run(mods[n], n, x, packed, sf8, g), 5, 10) for n in MODS}
        gf = {n: 2.0 * M * N_OUT * K_IN / (t[n] * 1e-3) / 1e12 for n in MODS}
        rows.append(dict(M=M, ms=t, tflops=gf))
        print(f"{M:6d} {t['lut_cu']:10.4f} {t['nosplit_cu']:10.4f} {t['triton_nosplitk']:10.4f} "
              f"{t['lut_cu']/t['nosplit_cu']:9.2f}x {t['lut_cu']/t['triton_nosplitk']:10.2f}x", flush=True)
        print(f"{'':6s} {gf['lut_cu']:9.1f}T {gf['nosplit_cu']:9.1f}T {gf['triton_nosplitk']:9.1f}T", flush=True)
        del x
        torch.cuda.empty_cache()
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
