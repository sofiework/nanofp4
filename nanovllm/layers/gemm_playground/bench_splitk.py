#!/usr/bin/env python3
"""split-K vs no-split-K, from nvfp4_gemm_minimal.cu. Merged QKV, K=5120 -> N=10240.

    python bench_splitk.py
    python bench_splitk.py --single --mod splitk_cu --m 1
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


def block_m_for(m):
    return 16 if m <= 16 else (64 if m <= 64 else 128)


def run(mod, name, x, packed, su8, g):
    M, N = x.shape[0], packed.shape[0]
    if name == "splitk_cu":
        sk = SPLIT_K if M <= GEMV_MAX_M else 1
        bm = 16 if sk > 1 else block_m_for(M)
        y = (torch.zeros(M, N, device=x.device, dtype=torch.float32) if sk > 1
             else torch.empty(M, N, device=x.device, dtype=torch.float16))
        mod.nvfp4_gemm(x, packed, su8, g, y, sk, bm, GROUP)
    else:
        y = torch.empty(M, N, device=x.device, dtype=torch.float16)
        mod.nosplitk_gemm(x, packed, su8, g, y, block_m_for(M), GROUP)
    return y.to(torch.float16)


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
    ap.add_argument("--mod", default="splitk_cu", choices=["splitk_cu", "nosplit_cu"])
    ap.add_argument("--m", type=int, default=1)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "results_splitk.json"))
    a = ap.parse_args()
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    dev = "cuda"
    torch.manual_seed(0)
    w = torch.randn(N_OUT, K_IN, device=dev, dtype=torch.bfloat16) * 0.05
    packed, scale = quantize(w, GROUP)
    sf8 = scale.to(torch.float8_e4m3fn)
    su8 = sf8.view(torch.uint8)
    g = torch.ones(N_OUT, device=dev, dtype=torch.float32)

    if a.single:
        m = importlib.import_module(a.mod)
        x = torch.randn(a.m, K_IN, device=dev, dtype=torch.bfloat16)
        for _ in range(a.reps):
            run(m, a.mod, x, packed, su8, g)
        torch.cuda.synchronize()
        return

    mods = {n: importlib.import_module(n) for n in ("splitk_cu", "nosplit_cu")}
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(0),
                          cap="sm_%d%d" % torch.cuda.get_device_capability(0),
                          K=K_IN, N=N_OUT, split_k=SPLIT_K, gemv_max_m=GEMV_MAX_M), indent=2), flush=True)

    print("\n=== correctness ===", flush=True)
    wd = dequant(packed, sf8, g, GROUP)
    for M in (1, 64, 2048):
        x = torch.randn(M, K_IN, device=dev, dtype=torch.bfloat16)
        ref = x.float() @ wd.t()
        line = f"  M={M:5d}"
        for n, m in mods.items():
            y = run(m, n, x, packed, su8, g).float()
            line += f"  {n}={((y - ref).abs().mean() / ref.abs().mean()).item():.3e}"
        print(line, flush=True)
        del x, ref
    del wd
    torch.cuda.empty_cache()

    print("\n=== timing (median ms) ===", flush=True)
    print(f"{'M':>6s} {'CTAs(no-sk)':>12s} {'CTAs(sk)':>9s} {'splitk':>9s} {'nosplit':>9s} {'speedup':>8s}", flush=True)
    rows = []
    for M in (1, 8, 32, 64, 512, 2048):
        x = torch.randn(M, K_IN, device=dev, dtype=torch.bfloat16)
        it = 50 if M <= 64 else 10
        ts = bench_ms(lambda: run(mods["splitk_cu"], "splitk_cu", x, packed, su8, g), 10, it)
        tn = bench_ms(lambda: run(mods["nosplit_cu"], "nosplit_cu", x, packed, su8, g), 10, it)
        bm_n = block_m_for(M)
        c_no = ((N_OUT + (64 if bm_n == 16 else 128) - 1) // (64 if bm_n == 16 else 128)) * ((M + bm_n - 1) // bm_n)
        sk = SPLIT_K if M <= GEMV_MAX_M else 1
        bm_s = 16 if sk > 1 else bm_n
        c_sk = ((N_OUT + (64 if bm_s == 16 else 128) - 1) // (64 if bm_s == 16 else 128)) * ((M + bm_s - 1) // bm_s) * sk
        rows.append(dict(M=M, splitk_ms=ts, nosplit_ms=tn, ctas_nosplit=c_no, ctas_splitk=c_sk))
        print(f"{M:6d} {c_no:12d} {c_sk:9d} {ts:9.4f} {tn:9.4f} {tn/ts:7.2f}x", flush=True)
        del x
        torch.cuda.empty_cache()
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
