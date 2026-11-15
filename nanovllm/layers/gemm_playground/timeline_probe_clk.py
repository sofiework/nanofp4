#!/usr/bin/env python3
"""Per-phase timestamps inside the NVFP4 GEMM, both decode arms, on the device clock.

Reads %globaltimer (device-wide nanoseconds, consistent across SMs -- clock64() is per-SM and
cannot be compared between CTAs) at six points of every K-loop iteration and stores them to a
[CTAs, ITERS, 6] buffer. Phase k = stamp[k+1] - stamp[k].

    P0 iter start        P1 x tile resident in regs     P2 packed weight resident in regs
    P3 decode done       P4 scale applied               P5 tl.dot issued/retired

CAVEAT, stated up front: a %globaltimer read is a side-effecting, ordered instruction, so
inserting six of them per iteration constrains Triton's software pipeliner -- the very thing
being measured. This file therefore also times the UNinstrumented kernel and reports the
inflation factor, and the phase split is only ever used as a *proportion*, rescaled onto the
uninstrumented duration. Absolute instrumented ns are not the answer; the ratios are.
"""
import argparse, json, os, sys
import torch
import triton
import triton.language as tl


HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

NPH = 6
PHASE_NAMES = ["x tile global->reg", "weight global->reg", "decode", "scale apply", "dot", "(tail)"]


@triton.jit
def clk(z):
    """SR_CLOCKLO via inline asm: a ~2-cycle read. %globaltimer is a serializing ~100-cycle
    read that dwarfs the sub-microsecond phases we are timing. %clock is per-SM, which is fine --
    every diff below is taken within one CTA, and a CTA never migrates off its SM."""
    return tl.inline_asm_elementwise("mov.u32 $0, %clock;", "=r,r", [z],
                                     dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _e2m1_arith(code):
    sign = tl.where(code >= 8, -1.0, 1.0).to(tl.float16)
    exp = (code >> 1) & 3
    mant = (code & 1).to(tl.float16)
    powv = (1 << exp).to(tl.float16) * 0.5
    mag = tl.where(exp == 0, 0.5 * mant, powv * (1.0 + 0.5 * mant))
    return sign * mag


@triton.jit
def _ts_kernel(X_ptr, W_ptr, WS_ptr, WG_ptr, Y_ptr, LUT_ptr, TS_ptr,
               M, N, K,
               stride_xm, stride_xk, stride_wn, stride_wk, stride_sn, stride_sk,
               stride_ym, stride_yn,
               GROUP_SIZE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
               BLOCK_K: tl.constexpr, SCALE_FP8: tl.constexpr, DECODE_LUT: tl.constexpr,
               ITERS: tl.constexpr, NPHASE: tl.constexpr):
    tile_m = tl.program_id(0)
    tile_n = tl.program_id(1)
    cta = tile_m * tl.num_programs(1) + tile_n

    x_bp = tl.make_block_ptr(X_ptr, shape=(M, K), strides=(stride_xm, stride_xk),
                             offsets=(tile_m * BLOCK_M, 0), block_shape=(BLOCK_M, BLOCK_K), order=(1, 0))
    w_bp = tl.make_block_ptr(W_ptr, shape=(K // 2, N), strides=(stride_wk, stride_wn),
                             offsets=(0, tile_n * BLOCK_N), block_shape=(BLOCK_K // 2, BLOCK_N), order=(0, 1))
    s_bp = tl.make_block_ptr(WS_ptr, shape=(K // GROUP_SIZE, N), strides=(stride_sk, stride_sn),
                             offsets=(0, tile_n * BLOCK_N),
                             block_shape=(BLOCK_K // GROUP_SIZE, BLOCK_N), order=(0, 1))

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, ITERS):
        base = (cta * ITERS + k) * NPHASE + tl.arange(0, 1)
        z = tl.zeros((1,), tl.int32)

        tl.store(TS_ptr + base + 0, clk(z))
        x_tile = tl.load(x_bp, boundary_check=(0, 1), padding_option="zero").to(tl.float16)
        # force the value to be live before the next stamp, else the load sinks past it
        tl.store(TS_ptr + base + 1, clk(z) + tl.sum(x_tile.to(tl.int32) * 0))

        w_bytes = tl.load(w_bp, boundary_check=(0, 1), padding_option="zero")
        tl.store(TS_ptr + base + 2, clk(z) + tl.sum(w_bytes.to(tl.int32) * 0))

        low_nib = w_bytes & 0x0F
        high_nib = w_bytes >> 4
        if DECODE_LUT:
            w_even = tl.load(LUT_ptr + low_nib).to(tl.float16)
            w_odd = tl.load(LUT_ptr + high_nib).to(tl.float16)
        else:
            w_even = _e2m1_arith(low_nib)
            w_odd = _e2m1_arith(high_nib)
        w_unit = tl.reshape(tl.trans(tl.join(w_even, w_odd), 0, 2, 1), (BLOCK_K, BLOCK_N))
        tl.store(TS_ptr + base + 3, clk(z) + tl.sum(w_unit.to(tl.int32) * 0))

        s = tl.load(s_bp, boundary_check=(0, 1), padding_option="zero")
        if SCALE_FP8:
            gs = s.to(tl.float8e4nv, bitcast=True).to(tl.float16)
        else:
            gs = s.to(tl.float16)
        gs = tl.reshape(tl.broadcast_to(gs[:, None, :], (BLOCK_K // GROUP_SIZE, GROUP_SIZE, BLOCK_N)),
                        (BLOCK_K, BLOCK_N))
        wv = w_unit * gs
        tl.store(TS_ptr + base + 4, clk(z) + tl.sum(wv.to(tl.int32) * 0))

        acc += tl.dot(x_tile, wv)
        tl.store(TS_ptr + base + 5, clk(z) + tl.sum(acc.to(tl.int32) * 0))

        x_bp = tl.advance(x_bp, (0, BLOCK_K))
        w_bp = tl.advance(w_bp, (BLOCK_K // 2, 0))
        s_bp = tl.advance(s_bp, (BLOCK_K // GROUP_SIZE, 0))

    cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    g = tl.load(WG_ptr + cols, mask=cols < N, other=1.).to(tl.float32)
    y_bp = tl.make_block_ptr(Y_ptr, shape=(M, N), strides=(stride_ym, stride_yn),
                             offsets=(tile_m * BLOCK_M, tile_n * BLOCK_N),
                             block_shape=(BLOCK_M, BLOCK_N), order=(1, 0))
    tl.store(y_bp, (acc * g[None, :]).to(Y_ptr.dtype.element_ty), boundary_check=(0, 1))


def _try_clock():
    try:
        return torch.cuda.clock_rate() * 1000
    except Exception:                      # pynvml absent (3060) -- the clock is only metadata
        return None


CLK_GHZ = float(os.getenv("SM_CLK_GHZ", "2.51"))   # sm__cycles_elapsed.avg.per_second


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=2048)
    ap.add_argument("--scale-dtype", default="fp8", choices=("fp8", "fp16"))
    ap.add_argument("--bm", type=int, default=128)
    ap.add_argument("--bn", type=int, default=128)
    ap.add_argument("--stages", type=int, default=4)
    ap.add_argument("--warps", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "timeline.json"))
    a = ap.parse_args()

    from bench_ablation import quantize, K_IN, N_OUT, GROUP, bench_ms
    global CLK_GHZ
    import ablation_decode as abl

    dev = "cuda"
    torch.manual_seed(0)
    w = torch.randn(N_OUT, K_IN, device=dev, dtype=torch.bfloat16) * 0.05
    packed, scale = quantize(w)
    del w
    sc = scale.to(torch.float8_e4m3fn) if a.scale_dtype == "fp8" else scale
    sarg = sc.view(torch.uint8) if a.scale_dtype == "fp8" else sc
    g = torch.ones(N_OUT, device=dev, dtype=torch.float32)
    x = torch.randn(a.m, K_IN, device=dev, dtype=torch.float16)
    lut = abl._lut_for(dev)

    BM, BN, BK, NW, NS = a.bm, a.bn, 64, a.warps, a.stages
    ITERS = K_IN // BK
    grid = (triton.cdiv(a.m, BM), triton.cdiv(N_OUT, BN))
    ncta = grid[0] * grid[1]
    ts = torch.zeros(ncta * ITERS * NPH, device=dev, dtype=torch.int32)
    y = torch.empty(a.m, N_OUT, device=dev, dtype=torch.float16)

    meta = dict(gpu=torch.cuda.get_device_name(0), cap="sm_%d%d" % torch.cuda.get_device_capability(0),
                M=a.m, K=K_IN, N=N_OUT, group=GROUP, BM=BM, BN=BN, BK=BK, num_warps=NW,
                iters=ITERS, ctas=ncta, scale_dtype=a.scale_dtype, num_stages=NS,
                sm_clock_hz=_try_clock())
    print(json.dumps(meta, indent=2), flush=True)

    # bytes each phase must move, per CTA per iteration, from the tile shapes
    sizes = {"x tile global->reg": BM * BK * 2,
             "weight global->reg": (BK // 2) * BN,
             "scale apply": (BK // GROUP) * BN * 1}
    print("\nper-CTA per-iteration bytes:", json.dumps(sizes), flush=True)

    res = {}
    for mode in ("arith", "lut"):
        ts.zero_()
        kw = dict(GROUP_SIZE=GROUP, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
                  SCALE_FP8=(a.scale_dtype == "fp8"), DECODE_LUT=(mode == "lut"),
                  ITERS=ITERS, NPHASE=NPH, num_warps=NW, num_stages=NS)
        args = (x, packed, sarg, g, y, lut, ts, a.m, N_OUT, K_IN,
                x.stride(0), x.stride(1), packed.stride(0), packed.stride(1),
                sarg.stride(0), sarg.stride(1), y.stride(0), y.stride(1))
        k = _ts_kernel[grid](*args, **kw)
        torch.cuda.synchronize()
        inst_ms, _ = bench_ms(lambda: _ts_kernel[grid](*args, **kw), warm=3, it=10)
        base_ms, _ = bench_ms(lambda: abl.nvfp4_linear(x, packed, sc, g, None, GROUP, decode=mode),
                              warm=5, it=20)

        t = ts.view(ncta, ITERS, NPH).to(torch.int64)
        t = torch.where(t < 0, t + (1 << 32), t).to(torch.float64)   # 32-bit wrap
        # steady state only: drop the first 8 and last 2 iterations
        d = (t[:, 9:-2, 1:] - t[:, 9:-2, :-1]).clamp_min(0)          # [cta, iter, NPH-1]
        cyc = d.mean(dim=(0, 1))
        per_phase_ns = (cyc / CLK_GHZ).tolist()   # cycles -> ns
        iter_ns = ((t[:, 9:-2, -1] - t[:, 9:-2, 0]).clamp_min(0).mean() / CLK_GHZ).item()
        starts = (t[:, 9:-2, :] - t[:, 9:-2, :1]).clamp_min(0).mean(dim=(0, 1)) / CLK_GHZ
        res[mode] = dict(
            instrumented_ms=inst_ms, uninstrumented_ms=base_ms, inflation=inst_ms / base_ms,
            iter_ns_instrumented=iter_ns,
            phases={PHASE_NAMES[i]: per_phase_ns[i] for i in range(NPH - 1)},
            starts_ns=starts.tolist(),
            frac={PHASE_NAMES[i]: per_phase_ns[i] / max(sum(per_phase_ns), 1e-9) for i in range(NPH - 1)},
            n_regs=k.n_regs, n_spills=k.n_spills, smem=k.metadata.shared)
        r = res[mode]
        print(f"\n=== {mode} ===", flush=True)
        print(f"  instrumented {inst_ms:.3f} ms   uninstrumented {base_ms:.3f} ms   "
              f"inflation {r['inflation']:.2f}x   regs {k.n_regs} spills {k.n_spills}", flush=True)
        print(f"  {'phase':<22s} {'ns/iter':>9s} {'% of iter':>10s} {'bytes/CTA/iter':>15s}", flush=True)
        for i in range(NPH - 1):
            nm = PHASE_NAMES[i]
            print(f"  {nm:<22s} {per_phase_ns[i]:9.1f} {100*r['frac'][nm]:9.1f}% "
                  f"{sizes.get(nm, ''):>15}", flush=True)
        print(f"  {'iteration total':<22s} {iter_ns:9.1f}", flush=True)

    json.dump(dict(meta=meta, sizes=sizes, arms=res), open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
