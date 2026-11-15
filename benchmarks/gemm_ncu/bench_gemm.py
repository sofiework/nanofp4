#!/usr/bin/env python3
"""NVFP4 merged-QKV GEMM microbench: the hand-written CUDA WMMA kernel vs the Triton kernel.

Shape is Qwen3-32B's merged qkv_proj -- hidden 5120 -> (64 q + 8 k + 8 v) * 128 = 10240 -- swept
over prefill and decode token counts. Target is an L40S (sm_89 / AD102): same Ada tensor cores as
the 4090 the project runs on, so the relative numbers transfer.

    python bench_gemm.py                                # sweep + correctness, writes results.json
    python bench_gemm.py --single --impl cuda --m 2048  # one shape, repeated -- for running under ncu
"""
import argparse, importlib.util, json, os, statistics, sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))

K_IN = 5120                      # hidden_size
N_OUT = (64 + 2 * 8) * 128       # 10240, merged q/k/v
GROUP = 16
GEMV_MAX_M, SPLIT_K = 64, 8      # mirrors nvfp4_gemm_minimal.py

PREFILL_M = (512, 2048, 4096)
DECODE_M = (1, 8, 32, 64)


def _load_py(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_triton():
    return _load_py(os.path.join(HERE, "nvfp4_gemm_minimal.py"), "nvfp4_gemm_minimal")


def load_cuda(build_dir):
    """Prefer the .so that build.sh produced (no ninja on PACE); fall back to the JIT path."""
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    try:
        import nvfp4_cu
        return nvfp4_cu
    except ImportError:
        from torch.utils.cpp_extension import load
        os.makedirs(build_dir, exist_ok=True)
        return load(name="nvfp4_cu",
                    sources=[os.path.join(HERE, "nvfp4_gemm_minimal.cu")],
                    build_directory=build_dir,
                    extra_cflags=["-O3"],
                    extra_cuda_cflags=["-O3", "-lineinfo",
                                       "-gencode=arch=compute_89,code=sm_89"],
                    verbose=True)


def block_m_for(m):
    if m <= 16:
        return 16
    if m <= 64:
        return 64
    return 128


def cuda_linear(mod, x_bf16, packed, scale_u8, g):
    """Mirrors nvfp4_linear's host-side policy: split-K at small M, zeroed fp32 Y for the atomics."""
    M, N = x_bf16.shape[0], packed.shape[0]
    split_k = SPLIT_K if M <= GEMV_MAX_M else 1
    block_m = 16 if split_k > 1 else block_m_for(M)
    if split_k > 1:
        y = torch.zeros(M, N, device=x_bf16.device, dtype=torch.float32)
    else:
        y = torch.empty(M, N, device=x_bf16.device, dtype=torch.float16)
    mod.nvfp4_gemm(x_bf16, packed, scale_u8, g, y, split_k, block_m, GROUP)
    return y


def bench_ms(fn, warmup=20, iters=100):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
          for _ in range(iters)]
    for s, e in ev:
        s.record(); fn(); e.record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) for s, e in ev)
    return statistics.median(ts), ts[0]


def build_weight(device):
    tri = load_triton()
    torch.manual_seed(0)
    w = torch.randn(N_OUT, K_IN, device=device, dtype=torch.bfloat16) * 0.05
    packed, scale = tri.quantize_nvfp4(w, GROUP, fp8_scale=True)
    scale_fp8 = scale.to(torch.float8_e4m3fn)        # already e4m3-rounded, so this is lossless
    g = torch.ones(N_OUT, device=device, dtype=torch.float32)
    return tri, w, packed.contiguous(), scale_fp8, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", action="store_true", help="one shape, repeated; for ncu")
    ap.add_argument("--impl", choices=["cuda", "triton"], default="cuda")
    ap.add_argument("--m", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    ap.add_argument("--build-dir", default=os.path.join(HERE, "build"))
    args = ap.parse_args()

    dev = "cuda"
    tri, w_dense, packed, scale_fp8, g = build_weight(dev)
    scale_u8 = scale_fp8.view(torch.uint8)
    cu = load_cuda(args.build_dir)

    if args.single:
        x_bf16 = torch.randn(args.m, K_IN, device=dev, dtype=torch.bfloat16)
        x_fp16 = x_bf16.to(torch.float16)
        for _ in range(args.reps):
            if args.impl == "cuda":
                cuda_linear(cu, x_bf16, packed, scale_u8, g)
            else:
                tri.nvfp4_linear(x_fp16, packed, scale_fp8, g, None, GROUP)
        torch.cuda.synchronize()
        return

    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    hdr = {
        "gpu": name, "cap": f"sm_{cap[0]}{cap[1]}", "torch": torch.__version__,
        "cuda": torch.version.cuda, "K": K_IN, "N": N_OUT, "group": GROUP,
        "split_k": SPLIT_K, "gemv_max_m": GEMV_MAX_M,
    }
    try:
        import triton
        hdr["triton"] = triton.__version__
    except Exception:
        hdr["triton"] = "?"
    print(json.dumps(hdr, indent=2), flush=True)

    # ---- correctness vs the reference dequant ----
    print("\n=== correctness (vs dequant_nvfp4 @ x, fp32) ===", flush=True)
    w_deq = tri.dequant_nvfp4(packed, scale_fp8, g, GROUP, torch.float32)
    corr = []
    for M in (1, 64, 2048):
        x_bf16 = torch.randn(M, K_IN, device=dev, dtype=torch.bfloat16)
        x_fp16 = x_bf16.to(torch.float16)
        ref = x_fp16.float() @ w_deq.t()
        y_cu = cuda_linear(cu, x_bf16, packed, scale_u8, g).float()
        y_tr = tri.nvfp4_linear(x_fp16, packed, scale_fp8, g, None, GROUP).float()
        den = ref.abs().mean().clamp_min(1e-9)
        e_cu = ((y_cu - ref).abs().mean() / den).item()
        e_tr = ((y_tr - ref).abs().mean() / den).item()
        m_cu = ((y_cu - ref).abs().max() / ref.abs().max()).item()
        m_tr = ((y_tr - ref).abs().max() / ref.abs().max()).item()
        corr.append(dict(M=M, cuda_mean_rel=e_cu, triton_mean_rel=e_tr,
                         cuda_max_rel=m_cu, triton_max_rel=m_tr))
        print(f"  M={M:5d}  cuda mean_rel={e_cu:.3e} max_rel={m_cu:.3e}   "
              f"triton mean_rel={e_tr:.3e} max_rel={m_tr:.3e}", flush=True)
        del x_bf16, x_fp16, ref, y_cu, y_tr
    del w_deq
    torch.cuda.empty_cache()

    # ---- timing ----
    wbytes = packed.numel() + scale_fp8.numel()          # 4-bit weight + 1-byte scale
    rows = []
    print("\n=== timing (median of 100, ms) ===", flush=True)
    print(f"{'phase':8s} {'M':>5s} {'split_k':>7s} {'cuda':>9s} {'triton':>9s} {'tri/cuda':>9s} "
          f"{'bf16 mm':>9s} {'cuda GB/s':>10s} {'tri GB/s':>9s}", flush=True)
    for phase, Ms in (("decode", DECODE_M), ("prefill", PREFILL_M)):
        for M in Ms:
            x_bf16 = torch.randn(M, K_IN, device=dev, dtype=torch.bfloat16)
            x_fp16 = x_bf16.to(torch.float16)
            t_cu, _ = bench_ms(lambda: cuda_linear(cu, x_bf16, packed, scale_u8, g))
            t_tr, _ = bench_ms(lambda: tri.nvfp4_linear(x_fp16, packed, scale_fp8, g, None, GROUP))
            t_mm, _ = bench_ms(lambda: torch.matmul(x_bf16, w_dense.t()))
            sk = SPLIT_K if M <= GEMV_MAX_M else 1
            gb_cu = wbytes / (t_cu * 1e-3) / 1e9
            gb_tr = wbytes / (t_tr * 1e-3) / 1e9
            rows.append(dict(phase=phase, M=M, split_k=sk, cuda_ms=t_cu, triton_ms=t_tr,
                             bf16_mm_ms=t_mm, cuda_gbs=gb_cu, triton_gbs=gb_tr))
            print(f"{phase:8s} {M:5d} {sk:7d} {t_cu:9.4f} {t_tr:9.4f} {t_tr/t_cu:8.2f}x "
                  f"{t_mm:9.4f} {gb_cu:10.1f} {gb_tr:9.1f}", flush=True)
            del x_bf16, x_fp16
            torch.cuda.empty_cache()

    with open(args.out, "w") as f:
        json.dump(dict(header=hdr, correctness=corr, timing=rows), f, indent=2)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
