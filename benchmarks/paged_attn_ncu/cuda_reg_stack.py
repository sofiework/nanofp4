"""CUDA fp4 register-dequant stack for e2e runs (fp4_reg.cu + gemv_fp4_mma.cu; nanovllm is not edited, install()
swaps the entry points):
  GEMM  M == 1 : gemv_mma.gemv -- 16 weight rows per warp, KS warps of a block split K: KS 1 when N / 16 rows
                 already give >= 2048 warps (16 per SM), else KS 4 (qkv / o / down 4, gate_up 1); U 2
        M  > 1 : fp4_reg.gemm_prefill -- 128 x 128 x 64 tile, 8 warps split N, 3 stages
  attn  prefill: fp4_reg.paged_attn rows 2 (2 query rows x 8 GQA heads per block, 4 warps split the KV range)
        decode : rows 1, split-KV 32 + merge kernel"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import fp4_reg, gemv_mma
from nanovllm.layers import nvfp4_gemm as NG

SPLITS, GEMV_U, MIN_WARPS = 32, 2, 2048
_ORIG_LINEAR = NG.nvfp4_linear


def gemv_ks(N):
    return 1 if N // 16 >= MIN_WARPS else 4


def linear(x, w_packed, w_scale, w_scale_2, bias, group_size):
    assert group_size == 16 and w_scale.dtype == torch.float8_e4m3fn, "NVFP4 e4m3 scales only"
    K, N = x.shape[-1], w_packed.shape[0]
    x2 = x.reshape(-1, K)
    x2 = (x2 if x2.dtype == torch.bfloat16 else x2.to(torch.bfloat16)).contiguous()
    su = w_scale.view(torch.uint8)
    if x2.shape[0] == 1:
        y = gemv_mma.gemv(x2, w_packed, su, w_scale_2, gemv_ks(N), GEMV_U)
    else:
        y = fp4_reg.gemm_prefill(x2, w_packed, su, w_scale_2)
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y.to(x.dtype).view(*x.shape[:-1], N)


def paged_attn(q, k_cache, v_cache, block_tables, q_seq, q_ctx, scale, fmt="", k_scale=None, v_scale=None, rows=1):
    assert fmt == "fp4" and k_scale.dtype == torch.float8_e4m3fn, "fp4 KV + e4m3 scale only"
    ks, vs = k_scale.view(torch.uint8), v_scale.view(torch.uint8)
    if rows > 1:
        n = q.shape[0] // 2
        assert bool((q_seq[0:2 * n:2] == q_seq[1:2 * n:2]).all()), "rows 2: each row pair must be one seq"
        return fp4_reg.paged_attn(q, k_cache, v_cache, block_tables, q_seq, q_ctx, scale, ks, vs, 2, 1)
    return fp4_reg.paged_attn(q, k_cache, v_cache, block_tables, q_seq, q_ctx, scale, ks, vs, 1, SPLITS)


def install():
    from nanovllm.layers import paged_attn_triton
    paged_attn_triton.paged_attn = paged_attn
    NG.nvfp4_linear = linear
    for mod in list(sys.modules.values()):     # modules that did `from nvfp4_gemm import nvfp4_linear`
        if mod is not None and getattr(mod, "nvfp4_linear", None) is _ORIG_LINEAR:
            mod.nvfp4_linear = linear
