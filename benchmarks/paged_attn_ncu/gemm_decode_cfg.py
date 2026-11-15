"""Decode (small-M) tiling for nanovllm/layers/nvfp4_gemm.py, set by estimate instead of a sweep; the file
is not edited (install() wraps nvfp4_linear).

M = 1 decode is weight-bandwidth bound, so the knob is how many programs stream the weight:
  - tile BM 16 (tl.dot minimum) x BN 64 x BK 64, 4 warps, 3 stages: one stage = 64 x 32 B = 2 KB of fp4
    weight, ~6 KB in flight per program -- one resident program per SM already covers ~4.7 KB/SM of
    Little's-law bytes (1 TB/s x ~0.6 us / 128 SMs), so the grid just needs a few waves for balance
  - split_k = next pow2 of TARGET_PROGRAMS / n_tiles (~4 programs per SM), capped so each split keeps
    >= MIN_K_TILES BK tiles to amortise its prologue + atomic-add epilogue; split 1 skips the atomics
    Qwen3-32B: qkv N 10240 K 5120 -> 160 tiles, split 4 | o N 5120 K 8192 -> 80 tiles, split 8
               gate_up N 51200 K 5120 -> 800 tiles, split 1 by the rule, but measured ~276 GB/s at M = 1 vs ~700 for
               the split shapes -> SPLIT_OVERRIDE 4, as qkv (same K 5120, 20 BK tiles per split)
               down N 5120 K 25600 -> 80 tiles, split 8
Prefill (M > GEMV_MAX_M) keeps nvfp4_gemm.py's own tiles.
install(decode="lut") routes every nvfp4 Linear (prefill and decode) through
nanovllm/layers/gemm_playground/ablation_decode.py with the LUT E2M1 decode (16-entry fp16 table gathered per
nibble); same kernel otherwise, same tiles / split-K as above. decode="arith" keeps nvfp4_gemm.py.
"""
import sys
from pathlib import Path
import torch
import triton
from nanovllm.layers import nvfp4_gemm as NG

N_SM, TARGET_PROGRAMS, MIN_K_TILES = 128, 512, 8
DECODE_TILE = dict(BLOCK_M=16, BLOCK_N=64, BLOCK_K=64, num_warps=4, num_stages=3)
SPLIT_OVERRIDE = {(51200, 5120): 4}           # (N, K) -> split_k: gate_up
_ORIG_LINEAR, _ORIG_SELECT = NG.nvfp4_linear, NG._select_config


def split_k(N, K):
    if (N, K) in SPLIT_OVERRIDE:
        return SPLIT_OVERRIDE[(N, K)]
    n_tiles = triton.cdiv(N, DECODE_TILE["BLOCK_N"])
    cap = max(1, triton.cdiv(K, DECODE_TILE["BLOCK_K"]) // MIN_K_TILES)
    s = triton.next_power_of_2(max(1, triton.cdiv(TARGET_PROGRAMS, n_tiles)))
    while s > cap:
        s //= 2
    return s


def _linear(x, w_packed, w_scale, w_scale_2, bias, group_size):
    M = x.numel() // x.shape[-1]
    if M <= NG._GEMV_MAX_M:
        NG._GEMV_SPLIT_K = split_k(w_packed.shape[0], x.shape[-1])
    return _ORIG_LINEAR(x, w_packed, w_scale, w_scale_2, bias, group_size)


def _select(m):
    return dict(DECODE_TILE) if m <= 16 else _ORIG_SELECT(m)


def install(decode="arith"):
    fn = _linear
    if decode == "lut":
        sys.path.insert(0, str(Path(NG.__file__).resolve().parent / "gemm_playground"))
        import ablation_decode as abl
        abl._lut_for(torch.device("cuda"))      # materialise the table before CUDA-graph capture
        abl._select_config = _select

        def fn(x, w_packed, w_scale, w_scale_2, bias, group_size):
            M = x.numel() // x.shape[-1]
            if M <= abl._GEMV_MAX_M:
                abl._GEMV_SPLIT_K = split_k(w_packed.shape[0], x.shape[-1])
            return abl.nvfp4_linear(x, w_packed, w_scale, w_scale_2, bias, group_size, decode="lut")
    NG.nvfp4_linear, NG._select_config = fn, _select
    for mod in list(sys.modules.values()):     # modules that did `from nvfp4_gemm import nvfp4_linear`
        if mod is not None and getattr(mod, "nvfp4_linear", None) is _ORIG_LINEAR:
            mod.nvfp4_linear = fn
