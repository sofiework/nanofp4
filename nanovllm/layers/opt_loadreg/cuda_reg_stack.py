"""CUDA fp4 register-dequant stack (gemm.cu -> fp4_gemm, attn.cu -> fp4_attn; build with build.sh). nanovllm is not
edited: install() swaps its NVFP4 linear and Triton paged-attention entry points.
  linear : fp4_gemm.linear -- M == 1 GEMV (KS chosen in gemm.cu), M > 1 GEMM 128 x 128 x 64
  attn   : fp4_attn.paged_attn -- prefill rows 2 (each row pair one seq), decode rows 1 + split-KV SPLITS"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import fp4_attn, fp4_gemm
from nanovllm.layers import nvfp4_gemm as NG

SPLITS = 32
_ORIG_LINEAR = NG.nvfp4_linear


def linear(x, w_packed, w_scale, w_scale_2, bias, group_size):
    assert group_size == 16 and w_scale.dtype == torch.float8_e4m3fn, "NVFP4 e4m3 scales only"
    K, N = x.shape[-1], w_packed.shape[0]
    x2 = x.reshape(-1, K).to(torch.bfloat16).contiguous()
    y = fp4_gemm.linear(x2, w_packed, w_scale.view(torch.uint8), w_scale_2)
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y.to(x.dtype).view(*x.shape[:-1], N)


def paged_attn(q, k_cache, v_cache, block_tables, q_seq, q_ctx, scale, fmt="", k_scale=None, v_scale=None, rows=1):
    assert fmt == "fp4" and k_scale.dtype == torch.float8_e4m3fn, "fp4 KV + e4m3 scale only"
    if rows > 1:
        n = q.shape[0] // 2
        assert bool((q_seq[0:2 * n:2] == q_seq[1:2 * n:2]).all()), "rows 2: each row pair must be one seq"
    return fp4_attn.paged_attn(q, k_cache, v_cache, block_tables, q_seq, q_ctx, scale, k_scale.view(torch.uint8),
                               v_scale.view(torch.uint8), 2 if rows > 1 else 1, 1 if rows > 1 else SPLITS)


def install():
    from nanovllm.layers import paged_attn_triton
    paged_attn_triton.paged_attn = paged_attn
    NG.nvfp4_linear = linear
    for mod in list(sys.modules.values()):     # modules that did `from nvfp4_gemm import nvfp4_linear`
        if mod is not None and getattr(mod, "nvfp4_linear", None) is _ORIG_LINEAR:
            mod.nvfp4_linear = linear
