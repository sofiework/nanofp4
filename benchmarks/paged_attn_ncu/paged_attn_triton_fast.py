"""Fastest Triton paged-KV attention read so far (fp4 KV + e4m3 scale), for e2e runs; nanovllm/layers/
paged_attn_triton.py is not edited (install() swaps it in).
  - E2M1 nibble -> value through a 16-entry fp16 LUT (tl.gather), dequant fused in the tile loop
    (paged_attn_triton_ablation.py, decode="lut")
  - prefill (rows > 1): BM = rows * group, BN 32, 4 warps (opt_paged.md v2 best: BM 32, BN 32, 4 warps)
  - decode (rows == 1): split-KV -- grid (Nq, KVH, SPLITS); each program walks one contiguous token range
    of its row's ctx and writes an unnormalised partial O + (m, l); a second kernel merges the splits:
        m = max_i m_i,  l = sum_i l_i exp(m_i - m),  O = sum_i O_i exp(m_i - m) / l
    BM 8 -> 16, BN 64, 4 warps (4090 LUT decode best); fixed grid, so CUDA-graph capturable.
"""
import torch
import triton
import triton.language as tl

E2M1_LUT = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)
MMA_M = 16      # tl.dot minimum M
PREFILL = dict(rows=4, BN=32, num_warps=4)
DECODE = dict(BN=64, num_warps=4, splits=32)
_LUT = {}


@triton.jit
def _dec(code, lut):
    shape: tl.constexpr = code.shape
    return tl.reshape(tl.gather(lut, tl.reshape(code, (code.numel,)).to(tl.int32), 0), shape)


@triton.jit
def paged_attn_kernel(
    Q_ptr, LUT_ptr, K_ptr, V_ptr, Kscale_ptr, Vscale_ptr, BT_ptr, QSEQ_ptr, QCTX_ptr, O_ptr, OP_ptr, ML_ptr,
    stride_qm, stride_qk, stride_om, stride_on, stride_bt,
    scale, Nq, H, splits,
    KVH: tl.constexpr, D: tl.constexpr, block_size: tl.constexpr, group: tl.constexpr, ROWS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, SPLIT: tl.constexpr,
):
    lut = tl.load(LUT_ptr + tl.arange(0, 16))      # fp16 E2M1 table

    row0 = tl.program_id(0) * ROWS
    kv_head_index = tl.program_id(1)
    seq_index = tl.load(QSEQ_ptr + row0) # seq_id of each row

    r = tl.arange(0, BM)
    qi = row0 + r // group # q tile's global row idx
    head = kv_head_index * group + r % group # qhead idx

    # row valid - < Nq, BM padding boundary check
    valid = (r < ROWS * group) & (qi < Nq)
    ctx = tl.load(QCTX_ptr + qi, mask=valid, other=1) # each row's causal len
    row_max = tl.max(tl.where(valid, ctx, 0), axis=0) # max(ctx)

    # this program's token range [t_begin, t_end): all of [0, row_max), or one split of it
    t_begin = 0
    t_end = row_max
    if SPLIT:
        chunk = tl.cdiv(row_max, splits)
        t_begin = tl.program_id(2) * chunk
        t_end = tl.minimum(row_max, t_begin + chunk)

    d = tl.arange(0, D)

    # load q tile - bf16 [BM, D]
    q = tl.load(Q_ptr + qi[:, None] * stride_qm + head[:, None] * stride_qk + d[None, :],
                mask=valid[:, None], other=0.)

    m = tl.full([BM], float("-inf"), dtype=tl.float32)
    l = tl.zeros([BM], dtype=tl.float32)
    o = tl.zeros([BM, D], dtype=tl.float32)

    n = tl.arange(0, BN)
    c = tl.arange(0, D // 2)                 # byte c holds d = 2c (low nibble), 2c + 1 (high)
    sg = tl.arange(0, D // 16)

    # loop KV tiles of [t_begin, t_end), each tile [BN, D]
    for tok0 in range(t_begin, t_end, BN):
        tok = tok0 + n # tile's idx over BN
        tok_mask = tok < t_end # boundary mask

        # logical token -> physical slot -> (slot, kv head) row of the cache
        phys = tl.load(BT_ptr + seq_index * stride_bt + tok // block_size, mask=tok_mask, other=0)
        kv_row = ((phys * block_size + tok % block_size) * KVH + kv_head_index).to(tl.int64)

        # load one [BN, D] K/V tile, dequant to bf16
        k_bytes = tl.load(K_ptr + kv_row[:, None] * (D // 2) + c[None, :], mask=tok_mask[:, None], other=0)
        v_bytes = tl.load(V_ptr + kv_row[:, None] * (D // 2) + c[None, :], mask=tok_mask[:, None], other=0)
        k_lo = k_bytes & 0x0F
        k_hi = k_bytes >> 4
        v_lo = v_bytes & 0x0F
        v_hi = v_bytes >> 4
        # [BN, D//2, 2] -> [BN, D]: lo, hi, lo, hi, ... == d order
        k_unit = tl.reshape(tl.join(_dec(k_lo, lut), _dec(k_hi, lut)), (BN, D))
        v_unit = tl.reshape(tl.join(_dec(v_lo, lut), _dec(v_hi, lut)), (BN, D))

        # one e4m3 scale per 16 d (uint8 view, bitcast) -> stretch [BN, D//16] to [BN, D]
        s_off = kv_row[:, None] * (D // 16) + sg[None, :]
        k_s = tl.load(Kscale_ptr + s_off, mask=tok_mask[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        v_s = tl.load(Vscale_ptr + s_off, mask=tok_mask[:, None], other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        k_s = tl.reshape(tl.broadcast_to(k_s[:, :, None], (BN, D // 16, 16)), (BN, D))
        v_s = tl.reshape(tl.broadcast_to(v_s[:, :, None], (BN, D // 16, 16)), (BN, D))
        k = (k_unit.to(tl.float32) * k_s).to(tl.bfloat16)
        v = (v_unit.to(tl.float32) * v_s).to(tl.bfloat16)

        # S = q K^T: bf16 mma, fp32 acc
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where((tok[None, :] < ctx[:, None]) & tok_mask[None, :], s, float("-inf"))   # causal mask

        # online softmax: tile row max, delta = exp(m - m_new)
        m_tile = tl.max(s, axis=1)
        m_new = tl.maximum(m, m_tile)
        delta = tl.exp(m - m_new)
        m = m_new

        # P = exp(S - m) in bf16; l = l * delta + rowsum of the rounded P
        p = tl.exp(s - m[:, None]).to(tl.bfloat16)
        l = l * delta + tl.sum(p.to(tl.float32), axis=1)

        # O = O * delta + P V: bf16 mma, fp32 acc
        o = o * delta[:, None] + tl.dot(p, v)

    if SPLIT:
        # partial: unnormalised O [splits, Nq, H, D], (m, l) [splits, Nq, H, 2]; empty range: m -inf, l 0, O 0
        pi = (tl.program_id(2) * Nq + qi) * H + head
        tl.store(OP_ptr + pi[:, None] * D + d[None, :], o, mask=valid[:, None])
        tl.store(ML_ptr + pi * 2, m, mask=valid)
        tl.store(ML_ptr + pi * 2 + 1, l, mask=valid)
    else:
        # O / l, wb to global in bf16
        tl.store(O_ptr + qi[:, None] * stride_om + head[:, None] * stride_on + d[None, :],
                 (o / l[:, None]).to(O_ptr.dtype.element_ty), mask=valid[:, None])


@triton.jit
def merge_kernel(OP_ptr, ML_ptr, O_ptr, stride_om, stride_on, Nq, H, splits,
                 D: tl.constexpr, SPLITS_P2: tl.constexpr):
    # one program per (query row, q head): all splits' (m, l) and partial O rows at once
    idx = tl.program_id(0)
    qi = idx // H
    head = idx % H
    sp = tl.arange(0, SPLITS_P2)
    smask = sp < splits
    pi = sp * Nq * H + idx
    m = tl.load(ML_ptr + pi * 2, mask=smask, other=float("-inf"))
    l = tl.load(ML_ptr + pi * 2 + 1, mask=smask, other=0.)
    mx = tl.max(m, axis=0)
    w = tl.where(l > 0, tl.exp(m - mx), 0.)
    d = tl.arange(0, D)
    op = tl.load(OP_ptr + pi[:, None] * D + d[None, :], mask=smask[:, None], other=0.)
    o = tl.sum(op * w[:, None], axis=0) / tl.sum(l * w, axis=0)
    tl.store(O_ptr + qi * stride_om + head * stride_on + d, o.to(O_ptr.dtype.element_ty))


def paged_attn(q, k_cache, v_cache, block_tables, q_seq, q_ctx, scale,
               fmt="", k_scale=None, v_scale=None, rows=1):
    """Same interface as paged_attn_triton.paged_attn; fp4 KV + e4m3 scale only.
    rows > 1 (prefill) -> PREFILL rows / BN / warps; rows == 1 (decode) -> split-KV with DECODE."""
    assert fmt == "fp4" and k_scale.dtype == torch.float8_e4m3fn, "fp4 KV + e4m3 scale only"
    Nq, H, D = q.shape
    block_size, KVH = k_cache.shape[1], k_cache.shape[2]
    group = H // KVH
    assert q.dtype == torch.bfloat16 and q.stride(2) == 1, "q: bf16, unit-stride head_dim"
    assert k_cache.is_contiguous() and v_cache.is_contiguous(), "contiguous cache"
    split = rows == 1
    if not split:
        rows = PREFILL["rows"]
        pad = q_seq.new_full(((Nq + rows - 1) // rows * rows - Nq,), -1)   # each group of rows one seq
        grp = torch.cat([q_seq, pad]).view(-1, rows)
        assert ((grp == grp.max(1).values[:, None]) | (grp == -1)).all(), "each group of rows must be one seq"
    cfg = DECODE if split else PREFILL
    splits = DECODE["splits"] if split else 1

    o = torch.empty_like(q)
    if split:
        o_part = torch.empty((splits, Nq, H, D), device=q.device, dtype=torch.float32)
        ml = torch.empty((splits, Nq, H, 2), device=q.device, dtype=torch.float32)
    else:
        o_part = ml = o     # unused, any pointer
    if q.device not in _LUT:
        _LUT[q.device] = torch.tensor(E2M1_LUT, dtype=torch.float16, device=q.device)

    # launch grid (row groups, num_kv_heads, splits)
    paged_attn_kernel[(triton.cdiv(Nq, rows), KVH, splits)](
        q, _LUT[q.device], k_cache, v_cache, k_scale.view(torch.uint8), v_scale.view(torch.uint8),
        block_tables, q_seq, q_ctx, o, o_part, ml,
        q.stride(0), q.stride(1), o.stride(0), o.stride(1), block_tables.stride(0),
        scale, Nq, H, splits,
        KVH=KVH, D=D, block_size=block_size, group=group, ROWS=rows, BM=max(MMA_M, rows * group), BN=cfg["BN"],
        SPLIT=split, num_warps=cfg["num_warps"],
    )
    if split:
        merge_kernel[(Nq * H,)](o_part, ml, o, o.stride(0), o.stride(1), Nq, H, splits,
                                D=D, SPLITS_P2=triton.next_power_of_2(splits), num_warps=4)
    return o


def install():
    """route nanovllm's Triton attention (attention.py calls paged_attn_triton.paged_attn) here"""
    from nanovllm.layers import paged_attn_triton
    paged_attn_triton.paged_attn = paged_attn
