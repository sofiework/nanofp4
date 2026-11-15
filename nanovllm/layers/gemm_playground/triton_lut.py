"""NVFP4 weight-only GEMM, split-K removed AND arithmetic E2M1 decode replaced by a LOOKUP TABLE.
Identical to triton_nosplitk.py apart from the decode: the 16-entry E2M1 grid is a device tensor
gathered once per nibble (tl.load at a data-dependent offset), instead of being computed
branch-free from the code bits. This is the "naive version" dequant from gemm_opt.md.

Weights stay packed 4-bit in VRAM and are dequantized to fp16 inside the
GEMM, which is what fits a 32B model on a 24 GB 4090. No fp4 tensor cores — a plain fp16 tl.dot.

The format's
two-level scale (per-group e4m3 * per-tensor fp32 global) is kept split, not pre-multiplied:
nano-vllm merges qkv_proj / gate_up_proj along the output dim and each sub-range has its own global,
so the global is a per-output-column vector applied in the epilogue.

Weight layout (modelopt / compressed-tensors NVFP4, e.g. AngelSlim/Qwen3-32B_nvfp4):
    weight         : uint8      [N, K//2]            two E2M1 codes per byte (low nibble = even K)
    weight_scale   : fp16|e4m3  [N, K//GROUP_SIZE]   per-group scale
    weight_scale_2 : fp32       [N]                  per-output global scale (all 1.0 when folded in)
E2M1 code bits: bit3 = sign, bits[2:1] = exp, bit0 = mantissa -> magnitudes {0,.5,1,1.5,2,3,4,6}.

One kernel covers both shapes. Prefill has enough M tiles to fill the GPU; decode does not, and
without split-K it has no second axis of parallelism to fall back on -- that is the point here.
Tiles are walked with block pointers, which load each packed byte once and unpack both nibbles. That
is 2x the decode throughput of indexing byte f // 2 per in-feature, which reads every byte twice; the
interleave it needs costs ~1.25x on prefill (sm_86).
e4m3 scales need sm_89. They arrive as a uint8 view, since Triton can't reinterpret a pointer's dtype.
"""
import torch
import triton
import triton.language as tl

# E2M1 magnitude grid (index == the code's low 3 bits); code = magnitude_index | (sign << 3).
_E2M1_GRID = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.])
_E2M1_MAX = 6.0
_E2M1_LUT = torch.cat([_E2M1_GRID, -_E2M1_GRID])      # code 0..15 -> value

_lut_cache = {}


def _lut_for(device):
    """The gathered table, fp16 on device. Cached so the A/B does not time an H2D copy."""
    key = str(device)
    if key not in _lut_cache:
        _lut_cache[key] = _E2M1_LUT.to(device, torch.float16).contiguous()
    return _lut_cache[key]

# no split-K: the K loop is never divided, so there are no partials and no atomics.


@triton.jit
def _load_scale(S_block_ptr, SCALE_FP8: tl.constexpr):
    # the fp8 scale arrives as a uint8 view, so load bytes and bitcast (sm_89). fp16 loads directly.
    s = tl.load(S_block_ptr, boundary_check=(0, 1), padding_option="zero")
    if SCALE_FP8:
        return s.to(tl.float8e4nv, bitcast=True).to(tl.float16)
    return s.to(tl.float16)      # explicit: triton type-checks both constexpr arms


# E2M1 code -> fp16 by LOOKUP: one gather per nibble at a data-dependent offset.
@triton.jit
def _e2m1_decode_lut(LUT_ptr, code):
    return tl.load(LUT_ptr + code).to(tl.float16)


@triton.jit
def _lut_gemm_kernel(
    X_ptr, W_ptr, WS_ptr, WG_ptr, Y_ptr, LUT_ptr, M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk, stride_sn, stride_sk, stride_ym, stride_yn,
    GROUP_SIZE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SCALE_FP8: tl.constexpr,
):
    # arg: x/y stride = (token_row, feature). w stride = (out_column, packed_byte). s stride =
    # (out_column, group). WS = per-group scale, WG = per-output global scale (scale_2).

    # one program per (M tile, N tile). no split-K: every program walks all of K.
    tile_m = tl.program_id(0)
    tile_n = tl.program_id(1)

    k_start = 0
    k_end = K

    # boundary_check + zero padding replaces the offset masks. a zero code decodes to 0.0 and a zero
    # scale kills its group, so padded lanes add nothing to the dot.
    # x [M, K] is row-major -> order (1, 0). the packed weight and the scale are walked as (K//2, N)
    # and (K//group, N); their fast dim is the K one -> order (0, 1).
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

        # byte r holds in-features 2r (low nibble) and 2r+1 (high), so the tile is BLOCK_K // 2 rows.
        # decode both nibbles, then interleave the rows back into K order:
        # join -> [BK//2, BN, 2], trans -> [BK//2, 2, BN], reshape -> [BK, BN].
        # keep the nibbles named: folding them into one _e2m1_decode(tl.where(...)) makes triton
        # allocate fewer registers and spill instead, 2.2x slower in paged_attn.py.
        low_nib = w_bytes & 0x0F
        high_nib = w_bytes >> 4
        w_even = _e2m1_decode_lut(LUT_ptr, low_nib)      # code -> value in grid units (scale == 1)
        w_odd = _e2m1_decode_lut(LUT_ptr, high_nib)
        w_unit = tl.reshape(tl.trans(tl.join(w_even, w_odd), 0, 2, 1), (BLOCK_K, BLOCK_N))

        # one scale per GROUP_SIZE in-features -> stretch [BK//GROUP_SIZE, BN] to the full K tile
        group_scale = _load_scale(s_block_ptr, SCALE_FP8)
        group_scale = tl.reshape(
            tl.broadcast_to(group_scale[:, None, :], (BLOCK_K // GROUP_SIZE, GROUP_SIZE, BLOCK_N)),
            (BLOCK_K, BLOCK_N))

        acc += tl.dot(x_tile, w_unit * group_scale)      # fp16 tl.dot, fp32 accumulator
        x_block_ptr = tl.advance(x_block_ptr, (0, BLOCK_K))
        w_block_ptr = tl.advance(w_block_ptr, (BLOCK_K // 2, 0))
        s_block_ptr = tl.advance(s_block_ptr, (BLOCK_K // GROUP_SIZE, 0))

    # the global scale factors out of the K sum. applying it once here in fp32 is exact, and more
    # precise than folding it into the per-group fp16 multiply.
    cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)      # output columns of this tile
    global_scale = tl.load(WG_ptr + cols, mask=cols < N, other=1.).to(tl.float32)
    acc = acc * global_scale[None, :]
    y = acc.to(Y_ptr.dtype.element_ty)

    # the program owns its whole output tile, so a single store -- no partials, no atomics.
    y_block_ptr = tl.make_block_ptr(
        Y_ptr, shape=(M, N), strides=(stride_ym, stride_yn),
        offsets=(tile_m * BLOCK_M, tile_n * BLOCK_N), block_shape=(BLOCK_M, BLOCK_N), order=(1, 0),
    )
    tl.store(y_block_ptr, y, boundary_check=(0, 1))


def _select_config(m: int) -> dict:
    # tile shape by M. split-K only runs at small M, so it always takes the first row.
    if m <= 16:
        return dict(BLOCK_M=16, BLOCK_N=64, BLOCK_K=64, num_warps=4, num_stages=3)
    if m <= 64:
        return dict(BLOCK_M=64, BLOCK_N=128, BLOCK_K=64, num_warps=4, num_stages=4)
    return dict(BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, num_warps=8, num_stages=4)


def nvfp4_linear(x: torch.Tensor, w_packed: torch.Tensor, w_scale: torch.Tensor,
                 w_scale_2: torch.Tensor, bias: torch.Tensor | None, group_size: int) -> torch.Tensor:
    """x: [..., K] -> [..., N]. w_packed: uint8 [N, K//2]; w_scale: fp16|fp8_e4m3 [N, K//group_size];
    w_scale_2: fp32 [N] per-output global scale (all-ones when it is folded into w_scale)."""
    out_dtype = x.dtype
    x_half = x if x.dtype in (torch.float16, torch.bfloat16) else x.to(torch.float16)
    x_2d = x_half.reshape(-1, x_half.shape[-1])
    M, K = x_2d.shape
    N = w_packed.shape[0]
    assert w_packed.shape[1] * 2 == K, f"packed {w_packed.shape} vs K={K}"

    scale_fp8 = w_scale.dtype == torch.float8_e4m3fn
    scale_arg = w_scale.view(torch.uint8) if scale_fp8 else w_scale   # 1 byte either way, same strides
    cfg = _select_config(M)
    # the weight and scale tiles are BLOCK_K // 2 and BLOCK_K // GROUP_SIZE rows tall, so a K block
    # must cover whole bytes and whole groups
    assert cfg["BLOCK_K"] % group_size == 0, f"BLOCK_K {cfg['BLOCK_K']} vs group {group_size}"
    # each program owns its tile outright, so Y is written once in fp16 -- no zeroing needed.
    y = torch.empty((M, N), device=x.device, dtype=torch.float16)
    lut = _lut_for(x.device)

    # launch grid (num_m_tiles, num_n_tiles)
    grid = (triton.cdiv(M, cfg["BLOCK_M"]), triton.cdiv(N, cfg["BLOCK_N"]))
    _lut_gemm_kernel[grid](
        x_2d, w_packed, scale_arg, w_scale_2, y, lut, M, N, K,
        x_2d.stride(0), x_2d.stride(1), w_packed.stride(0), w_packed.stride(1),
        scale_arg.stride(0), scale_arg.stride(1), y.stride(0), y.stride(1),
        GROUP_SIZE=group_size, BLOCK_M=cfg["BLOCK_M"], BLOCK_N=cfg["BLOCK_N"], BLOCK_K=cfg["BLOCK_K"],
        SCALE_FP8=scale_fp8,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    y = y.to(torch.float16)
    if bias is not None:
        y = y + bias.to(y.dtype)
    return y.to(out_dtype).view(*x.shape[:-1], N)


@torch.no_grad()
def quantize_nvfp4(w: torch.Tensor, group_size: int = 16, fp8_scale: bool = True):
    """bf16 weight [out, in] -> (packed uint8 [out, in//2], per-group scale fp16 [out, in//group_size]).
    Packs a bf16 checkpoint on the fly, and is the reference encoder. fp8_scale rounds the scale to
    e4m3 like a real NVFP4 checkpoint; set False where the cast is unavailable."""
    out_features, in_features = w.shape
    assert in_features % group_size == 0
    num_groups = in_features // group_size
    w_groups = w.float().reshape(out_features, num_groups, group_size)
    scale = (w_groups.abs().amax(-1, keepdim=True) / _E2M1_MAX).clamp_min(1e-12)
    if fp8_scale:
        scale = scale.to(torch.float8_e4m3fn).float().clamp_min(1e-12)

    w_unit = w_groups / scale                                   # weight in grid units
    grid = _E2M1_GRID.to(w.device)
    midpoints = (grid[1:] + grid[:-1]) / 2                      # nearest-grid-point boundaries
    mag_index = torch.bucketize(w_unit.abs(), midpoints)        # 0..7
    code = (mag_index + (w_unit < 0).to(mag_index.dtype) * 8).reshape(out_features, in_features).to(torch.uint8)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()
    return packed, scale.reshape(out_features, num_groups).to(torch.float16).contiguous()


@torch.no_grad()
def dequant_nvfp4(w_packed: torch.Tensor, w_scale: torch.Tensor, w_scale_2: torch.Tensor | None = None,
                  group_size: int = 16, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Reference dequant (tests / non-kernel fallback): packed uint8 -> dense [out, in]. w_scale_2:
    per-output global scale, or None when it is already folded into w_scale."""
    lut = _E2M1_LUT.to(w_packed.device, torch.float32)
    out_features, packed_in = w_packed.shape
    in_features = packed_in * 2
    w = torch.empty(out_features, in_features, device=w_packed.device, dtype=torch.float32)
    w[:, 0::2] = lut[(w_packed & 0x0F).long()]                  # low nibble = even in-index
    w[:, 1::2] = lut[(w_packed >> 4).long()]

    num_groups = in_features // group_size
    w = w.reshape(out_features, num_groups, group_size) * w_scale.float().reshape(out_features, num_groups, 1)
    w = w.reshape(out_features, in_features)
    if w_scale_2 is not None:
        w = w * w_scale_2.float().reshape(out_features, 1)
    return w.to(dtype)
