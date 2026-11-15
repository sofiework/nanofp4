#!/usr/bin/env python3
"""Decode gate_up (M 1, N 51200, K 5120) with a bf16 weight, no dequant: cuBLAS (torch.matmul) and a Triton
kernel with the same tiling as the nvfp4 decode GEMM (BM 16, BN 64, BK 64, 4 warps, 3 stages, split-K 4,
fp32 atomic-add) -- isolates the cost of the fp4 dequant from the kernel structure."""
import torch, triton
import triton.language as tl


@triton.jit
def gemv_bf16(X, W, Y, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr):
    pm, pn, ps = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    kper = K // SPLIT
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(ps * kper, (ps + 1) * kper, BK):
        rk = k0 + tl.arange(0, BK)
        x = tl.load(X + rm[:, None] * K + rk[None, :], mask=rm[:, None] < M, other=0.)
        w = tl.load(W + rn[None, :] * K + rk[:, None])          # [BK, BN] of W [N, K]
        acc += tl.dot(x, w)
    tl.atomic_add(Y + rm[:, None] * N + rn[None, :], acc, mask=rm[:, None] < M)


N, K = 51200, 5120
w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
x = torch.randn(1, K, device="cuda", dtype=torch.bfloat16)
gb = w.numel() * 2 / 1e9
print(f"bf16 weight {gb * 1e3:.0f} MB")
t = triton.testing.do_bench_cudagraph(lambda: x @ w.t(), rep=200) * 1e3
print(f"cuBLAS x @ W^T                       {t:8.1f} us {gb / t * 1e6:6.0f} GB/s")
ref = (x @ w.t()).float()
for bn, s in ((64, 4), (128, 8), (256, 8)):
    def run():
        y = torch.zeros((1, N), device="cuda", dtype=torch.float32)
        gemv_bf16[(1, N // bn, s)](x, w, y, 1, N, K, BM=16, BN=bn, BK=64, SPLIT=s, num_warps=4, num_stages=3)
        return y
    err = (run() - ref).abs().max().item()
    t = triton.testing.do_bench_cudagraph(run, rep=200) * 1e3
    print(f"Triton BM16 BN{bn:<3d} BK64 split {s}       {t:8.1f} us {gb / t * 1e6:6.0f} GB/s  max|diff| {err:.1e}")
