"""NVFP4 GEMM with the E2M1 LUT loaded ONCE per program: gemm_playground/ablation_decode.py's kernel (decode="lut")
with one change -- the 16-entry fp16 table is tl.load-ed into registers before the K loop and each nibble is
decoded by tl.gather from that register tensor (as paged_attn_triton_fast.py does), instead of one global
tl.load(LUT_ptr + code) per nibble inside the loop. ablation_decode.py is not edited.
Same launch, tiles, split-K and wrapper as ablation_decode.nvfp4_linear."""
import sys
from pathlib import Path
import torch
import triton
import triton.language as tl
from nanovllm.layers import nvfp4_gemm as NG
sys.path.insert(0, str(Path(NG.__file__).resolve().parent / "gemm_playground"))
import ablation_decode as abl

_GEMV_MAX_M = abl._GEMV_MAX_M
_GEMV_SPLIT_K = abl._GEMV_SPLIT_K
_select_config = abl._select_config
_lut_for = abl._lut_for


@triton.jit
def _dec(code, lut):
    shape: tl.constexpr = code.shape
    return tl.reshape(tl.gather(lut, tl.reshape(code, (code.numel,)).to(tl.int32), 0), shape)


@triton.jit
def _reg_lut_gemm_kernel(
    X_ptr, W_ptr, WS_ptr, WG_ptr, Y_ptr, LUT_ptr, M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk, stride_sn, stride_sk, stride_ym, stride_yn,
    GROUP_SIZE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr, SCALE_FP8: tl.constexpr,
):
    lut = tl.load(LUT_ptr + tl.arange(0, 16))          # fp16 E2M1 table, once per program
    tile_m = tl.program_id(0)
    tile_n = tl.program_id(1)
    split_index = tl.program_id(2)
    k_blocks = tl.cdiv(tl.cdiv(K, BLOCK_K), SPLIT_K)
    k_start = split_index * k_blocks * BLOCK_K
    k_end = tl.minimum(k_start + k_blocks * BLOCK_K, K)
    x_block_ptr = tl.make_block_ptr(
        X_ptr, shape=(M, K), strides=(stride_xm, stride_xk),
        offsets=(tile_m * BLOCK_M, k_start), block_shape=(BLOCK_M, BLOCK_K), order=(1, 0),
    )
    w_block_ptr = tl.make_block_ptr(
        W_ptr, shape=(K // 2, N), strides=(stride_wk, stride_wn),
        offsets=(k_start // 2, tile_n * BLOCK_N), block_shape=(BLOCK_K // 2, BLOCK_N), order=(0, 1),
    )
    s_block_ptr = tl.make_block_ptr(
        WS_ptr, shape=(K // GROUP_SIZE, N), strides=(stride_sk, stride_sn),
        offsets=(k_start // GROUP_SIZE, tile_n * BLOCK_N),
        block_shape=(BLOCK_K // GROUP_SIZE, BLOCK_N), order=(0, 1),
    )
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_tile_index in range(0, tl.cdiv(k_end - k_start, BLOCK_K)):
        x_tile = tl.load(x_block_ptr, boundary_check=(0, 1), padding_option="zero").to(tl.float16)
        w_bytes = tl.load(w_block_ptr, boundary_check=(0, 1), padding_option="zero")
        low_nib = w_bytes & 0x0F
        high_nib = w_bytes >> 4
        w_even = _dec(low_nib, lut)                      # code -> value from the register table
        w_odd = _dec(high_nib, lut)
        w_unit = tl.reshape(tl.trans(tl.join(w_even, w_odd), 0, 2, 1), (BLOCK_K, BLOCK_N))
        group_scale = abl._load_scale(s_block_ptr, SCALE_FP8)
        group_scale = tl.reshape(
            tl.broadcast_to(group_scale[:, None, :], (BLOCK_K // GROUP_SIZE, GROUP_SIZE, BLOCK_N)),
            (BLOCK_K, BLOCK_N))
        acc += tl.dot(x_tile, w_unit * group_scale)
        x_block_ptr = tl.advance(x_block_ptr, (0, BLOCK_K))
        w_block_ptr = tl.advance(w_block_ptr, (BLOCK_K // 2, 0))
        s_block_ptr = tl.advance(s_block_ptr, (BLOCK_K // GROUP_SIZE, 0))
    cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    global_scale = tl.load(WG_ptr + cols, mask=cols < N, other=1.).to(tl.float32)
    acc = acc * global_scale[None, :]
    y = acc.to(Y_ptr.dtype.element_ty)
    if SPLIT_K == 1:
        y_block_ptr = tl.make_block_ptr(
            Y_ptr, shape=(M, N), strides=(stride_ym, stride_yn),
            offsets=(tile_m * BLOCK_M, tile_n * BLOCK_N), block_shape=(BLOCK_M, BLOCK_N), order=(1, 0),
        )
        tl.store(y_block_ptr, y, boundary_check=(0, 1))
    else:
        rows = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
        tl.atomic_add(Y_ptr + rows[:, None] * stride_ym + cols[None, :] * stride_yn, y,
                      mask=(rows < M)[:, None] & (cols < N)[None, :])


def nvfp4_linear(x, w_packed, w_scale, w_scale_2, bias, group_size, decode=None):
    """same interface as ablation_decode.nvfp4_linear; decode is ignored (always the register LUT)"""
    out_dtype = x.dtype
    x_half = x if x.dtype in (torch.float16, torch.bfloat16) else x.to(torch.float16)
    x_2d = x_half.reshape(-1, x_half.shape[-1])
    M, K = x_2d.shape
    N = w_packed.shape[0]
    scale_fp8 = w_scale.dtype == torch.float8_e4m3fn
    scale_arg = w_scale.view(torch.uint8) if scale_fp8 else w_scale
    split_k = _GEMV_SPLIT_K if M <= _GEMV_MAX_M else 1
    cfg = _select_config(16 if split_k > 1 else M)
    assert cfg["BLOCK_K"] % group_size == 0
    y = (torch.zeros((M, N), device=x.device, dtype=torch.float32) if split_k > 1
         else torch.empty((M, N), device=x.device, dtype=torch.float16))
    grid = (triton.cdiv(M, cfg["BLOCK_M"]), triton.cdiv(N, cfg["BLOCK_N"]), split_k)
    _reg_lut_gemm_kernel[grid](
        x_2d, w_packed, scale_arg, w_scale_2, y, _lut_for(x.device), M, N, K,
        x_2d.stride(0), x_2d.stride(1), w_packed.stride(0), w_packed.stride(1),
        scale_arg.stride(0), scale_arg.stride(1), y.stride(0), y.stride(1),
        GROUP_SIZE=group_size, BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], BLOCK_K=cfg["BLOCK_K"],
        SPLIT_K=split_k, SCALE_FP8=scale_fp8, num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    y = y.to(torch.float16)
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y.to(out_dtype).view(*x.shape[:-1], N)
