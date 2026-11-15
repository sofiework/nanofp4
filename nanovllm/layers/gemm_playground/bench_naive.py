#!/usr/bin/env python3
"""Naive NVFP4 GEMM baseline -- chapter 0. Qwen3-32B merged qkv: K=5120 -> N=10240.

Self-contained (pure torch reference quantizer, no triton import): this is an algorithm
baseline, not a language comparison. No split-K anywhere.

    python bench_naive.py                              # correctness + timing sweep
    python bench_naive.py --single --m 2048            # one shape, repeated -- for ncu
"""
import argparse, json, os, statistics, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
K_IN, N_OUT, GROUP = 5120, (64 + 2 * 8) * 128, 16
BX, BY = 16, 16                      # 16x16 = 256 threads, one thread per output element

_E2M1_GRID = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
_E2M1_MAX = 6.0
_E2M1_LUT = torch.cat([_E2M1_GRID, -_E2M1_GRID])


@torch.no_grad()
def quantize_nvfp4(w, group_size=16, fp8_scale=True):
    out_f, in_f = w.shape
    wg = w.float().reshape(out_f, -1, group_size)
    scale = (wg.abs().amax(-1, keepdim=True) / _E2M1_MAX).clamp_min(1e-12)
    if fp8_scale:
        scale = scale.to(torch.float8_e4m3fn).float().clamp_min(1e-12)
    wu = wg / scale
    grid = _E2M1_GRID.to(w.device)
    idx = torch.bucketize(wu.abs(), (grid[1:] + grid[:-1]) / 2)
    code = (idx + (wu < 0).to(idx.dtype) * 8).reshape(out_f, in_f).to(torch.uint8)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()
    return packed, scale.reshape(out_f, -1).to(torch.float16).contiguous()


@torch.no_grad()
def dequant_nvfp4(packed, scale, g=None, group_size=16, dtype=torch.float32):
    lut = _E2M1_LUT.to(packed.device, torch.float32)
    out_f, pin = packed.shape
    in_f = pin * 2
    w = torch.empty(out_f, in_f, device=packed.device, dtype=torch.float32)
    w[:, 0::2] = lut[(packed & 0x0F).long()]
    w[:, 1::2] = lut[(packed >> 4).long()]
    w = w.reshape(out_f, -1, group_size) * scale.float().reshape(out_f, -1, 1)
    w = w.reshape(out_f, in_f)
    if g is not None:
        w = w * g.float().reshape(out_f, 1)
    return w.to(dtype)


def load_cuda():
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import naive_cu
    return naive_cu


def naive_linear(mod, x_bf16, packed, scale_u8, g):
    M, N = x_bf16.shape[0], packed.shape[0]
    y = torch.empty(M, N, device=x_bf16.device, dtype=torch.float16)
    mod.naive_gemm(x_bf16, packed, scale_u8, g, y, BX, BY, GROUP)
    return y


def bench_ms(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
          for _ in range(iters)]
    for s, e in ev:
        s.record(); fn(); e.record()
    torch.cuda.synchronize()
    return statistics.median(sorted(s.elapsed_time(e) for s, e in ev))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true")
    ap.add_argument("--m", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "results_naive.json"))
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(0)
    w = torch.randn(N_OUT, K_IN, device=dev, dtype=torch.bfloat16) * 0.05
    packed, scale = quantize_nvfp4(w, GROUP, fp8_scale=True)
    scale_fp8 = scale.to(torch.float8_e4m3fn)
    scale_u8 = scale_fp8.view(torch.uint8)
    g = torch.ones(N_OUT, device=dev, dtype=torch.float32)
    cu = load_cuda()

    if args.single:
        x = torch.randn(args.m, K_IN, device=dev, dtype=torch.bfloat16)
        for _ in range(args.reps):
            naive_linear(cu, x, packed, scale_u8, g)
        torch.cuda.synchronize()
        return

    hdr = dict(gpu=torch.cuda.get_device_name(0),
               cap="sm_%d%d" % torch.cuda.get_device_capability(0),
               torch=torch.__version__, cuda=torch.version.cuda,
               K=K_IN, N=N_OUT, group=GROUP, block=f"{BX}x{BY}", split_k="none")
    print(json.dumps(hdr, indent=2), flush=True)

    print("\n=== correctness (vs dequant_nvfp4 @ x, fp32) ===", flush=True)
    w_deq = dequant_nvfp4(packed, scale_fp8, g, GROUP)
    corr = []
    for M in (1, 64, 512):
        x = torch.randn(M, K_IN, device=dev, dtype=torch.bfloat16)
        ref = x.float() @ w_deq.t()
        y = naive_linear(cu, x, packed, scale_u8, g).float()
        e = ((y - ref).abs().mean() / ref.abs().mean().clamp_min(1e-9)).item()
        mx = ((y - ref).abs().max() / ref.abs().max()).item()
        corr.append(dict(M=M, mean_rel=e, max_rel=mx))
        print(f"  M={M:5d}  mean_rel={e:.3e}  max_rel={mx:.3e}", flush=True)
        del x, ref, y
    del w_deq
    torch.cuda.empty_cache()

    print("\n=== timing (median, ms) ===", flush=True)
    print(f"{'phase':8s} {'M':>5s} {'naive ms':>10s} {'bf16 mm':>9s} {'vs dense':>9s} {'GFLOP/s':>9s}",
          flush=True)
    rows = []
    for phase, Ms in (("decode", (1, 8, 32, 64)), ("prefill", (512, 2048))):
        for M in Ms:
            x = torch.randn(M, K_IN, device=dev, dtype=torch.bfloat16)
            it = 50 if M <= 64 else 5
            t = bench_ms(lambda: naive_linear(cu, x, packed, scale_u8, g), 5, it)
            tm = bench_ms(lambda: torch.matmul(x, w.t()), 5, 20)
            gf = 2.0 * M * N_OUT * K_IN / (t * 1e-3) / 1e9
            rows.append(dict(phase=phase, M=M, naive_ms=t, bf16_mm_ms=tm, gflops=gf))
            print(f"{phase:8s} {M:5d} {t:10.4f} {tm:9.4f} {t/tm:8.1f}x {gf:9.1f}", flush=True)
            del x
            torch.cuda.empty_cache()

    with open(args.out, "w") as f:
        json.dump(dict(header=hdr, correctness=corr, timing=rows), f, indent=2)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
