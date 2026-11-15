"""Dequant-once variant of nanovllm/layers/paged_attn_triton.py (that file is not edited).

The production kernel dequantizes every [BN, D] K/V tile inside every program, so a 2048-row chunk at
BM = 32 decodes each KV tile 2048 / 4 = 512 times per KV head (once per row group). Here it is split:
  1. dequant_kv_kernel : paged fp4 KV of each seq -> contiguous bf16 scratch [seq, kv_head, token, D], once
                         (same E2M1 decode + per-16 scale + bf16 rounding as the production kernel)
  2. attn_bf16_kernel  : the production kernel with the K/V source swapped to plain bf16 scratch tiles
"""
import torch
import triton
import triton.language as tl

from nanovllm.layers.nvfp4_gemm import _e2m1_decode
from nanovllm.layers.paged_attn_triton import _load_kv_scale, MMA_M

BN = 32         # k / v tile [BN, D]
DQ_TOK = 32     # tokens per dequant program


@triton.jit
def dequant_kv_kernel(
    K_ptr, V_ptr, Kscale_ptr, Vscale_ptr, BT_ptr, KVLEN_ptr, Kd_ptr, Vd_ptr,
    stride_bt, Tmax,
    KVH: tl.constexpr, D: tl.constexpr, block_size: tl.constexpr, BT: tl.constexpr, SCALE_FP8: tl.constexpr,
):
    tok0 = tl.program_id(0) * BT
    seq_index = tl.program_id(1)
    kv_head_index = tl.program_id(2)
    kv_len = tl.load(KVLEN_ptr + seq_index)
    if tok0 >= kv_len:
        return
    tok = tok0 + tl.arange(0, BT)
    tok_mask = tok < kv_len
    phys = tl.load(BT_ptr + seq_index * stride_bt + tok // block_size, mask=tok_mask, other=0)
    kv_row = ((phys * block_size + tok % block_size) * KVH + kv_head_index).to(tl.int64)

    # identical decode to paged_attn_triton.py
    c = tl.arange(0, D // 2)
    k_bytes = tl.load(K_ptr + kv_row[:, None] * (D // 2) + c[None, :], mask=tok_mask[:, None], other=0)
    v_bytes = tl.load(V_ptr + kv_row[:, None] * (D // 2) + c[None, :], mask=tok_mask[:, None], other=0)
    k_lo = k_bytes & 0x0F
    k_hi = k_bytes >> 4
    v_lo = v_bytes & 0x0F
    v_hi = v_bytes >> 4
    k_unit = tl.reshape(tl.join(_e2m1_decode(k_lo), _e2m1_decode(k_hi)), (BT, D))
    v_unit = tl.reshape(tl.join(_e2m1_decode(v_lo), _e2m1_decode(v_hi)), (BT, D))
    sg = tl.arange(0, D // 16)
    s_off = kv_row[:, None] * (D // 16) + sg[None, :]
    k_s = _load_kv_scale(Kscale_ptr, s_off, tok_mask[:, None], SCALE_FP8)
    v_s = _load_kv_scale(Vscale_ptr, s_off, tok_mask[:, None], SCALE_FP8)
    k_s = tl.reshape(tl.broadcast_to(k_s[:, :, None], (BT, D // 16, 16)), (BT, D))
    v_s = tl.reshape(tl.broadcast_to(v_s[:, :, None], (BT, D // 16, 16)), (BT, D))
    k = (k_unit.to(tl.float32) * k_s).to(tl.bfloat16)
    v = (v_unit.to(tl.float32) * v_s).to(tl.bfloat16)

    d = tl.arange(0, D)
    out = (((seq_index * KVH + kv_head_index) * Tmax).to(tl.int64) + tok)[:, None] * D + d[None, :]
    tl.store(Kd_ptr + out, k, mask=tok_mask[:, None])
    tl.store(Vd_ptr + out, v, mask=tok_mask[:, None])


@triton.jit
def attn_bf16_kernel(
    Q_ptr, Kd_ptr, Vd_ptr, QSEQ_ptr, QCTX_ptr, O_ptr,
    stride_qm, stride_qk, stride_om, stride_on,
    scale, Nq, Tmax,
    KVH: tl.constexpr, D: tl.constexpr, group: tl.constexpr, ROWS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    row0 = tl.program_id(0) * ROWS
    kv_head_index = tl.program_id(1)
    seq_index = tl.load(QSEQ_ptr + row0)

    r = tl.arange(0, BM)
    qi = row0 + r // group
    head = kv_head_index * group + r % group
    valid = (r < ROWS * group) & (qi < Nq)
    ctx = tl.load(QCTX_ptr + qi, mask=valid, other=1)
    row_max = tl.max(tl.where(valid, ctx, 0), axis=0)

    d = tl.arange(0, D)
    q = tl.load(Q_ptr + qi[:, None] * stride_qm + head[:, None] * stride_qk + d[None, :],
                mask=valid[:, None], other=0.)
    m = tl.full([BM], float("-inf"), dtype=tl.float32)
    l = tl.zeros([BM], dtype=tl.float32)
    o = tl.zeros([BM, D], dtype=tl.float32)
    n = tl.arange(0, BN)
    base = ((seq_index * KVH + kv_head_index) * Tmax).to(tl.int64)

    for tok0 in range(0, row_max, BN):
        tok = tok0 + n
        tok_mask = tok < row_max
        # bf16 K/V straight from the dequantized scratch, contiguous along D
        k = tl.load(Kd_ptr + (base + tok)[:, None] * D + d[None, :], mask=tok_mask[:, None], other=0.)
        v = tl.load(Vd_ptr + (base + tok)[:, None] * D + d[None, :], mask=tok_mask[:, None], other=0.)

        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(tok[None, :] < ctx[:, None], s, float("-inf"))
        m_tile = tl.max(s, axis=1)
        m_new = tl.maximum(m, m_tile)
        delta = tl.exp(m - m_new)
        m = m_new
        p = tl.exp(s - m[:, None]).to(tl.bfloat16)
        l = l * delta + tl.sum(p.to(tl.float32), axis=1)
        o = o * delta[:, None] + tl.dot(p, v)

    tl.store(O_ptr + qi[:, None] * stride_om + head[:, None] * stride_on + d[None, :],
             (o / l[:, None]).to(O_ptr.dtype.element_ty), mask=valid[:, None])


def paged_attn_dq(q, k_cache, v_cache, block_tables, q_seq, q_ctx, scale,
                  fmt="fp4", k_scale=None, v_scale=None, rows=4, num_warps=4, kv_len=None, max_kv=None):
    """Same interface as paged_attn_triton.paged_attn (fp4 only). kv_len [num_seqs]: tokens of KV each seq
    attends to (default: max q_ctx per seq, a host sync); max_kv: its max (scratch length)."""
    assert fmt == "fp4"
    Nq, H, D = q.shape
    block_size, KVH = k_cache.shape[1], k_cache.shape[2]
    group = H // KVH
    B = block_tables.shape[0]
    if kv_len is None:
        kv_len = torch.zeros(B, dtype=torch.int32, device=q.device).scatter_reduce(0, q_seq.long(), q_ctx, "amax")
    if max_kv is None:
        max_kv = int(kv_len.max())
    scale_fp8 = k_scale.dtype == torch.float8_e4m3fn
    ks, vs = (k_scale.view(torch.uint8), v_scale.view(torch.uint8)) if scale_fp8 else (k_scale, v_scale)
    kd = torch.empty(B, KVH, max_kv, D, dtype=torch.bfloat16, device=q.device)
    vd = torch.empty_like(kd)
    dequant_kv_kernel[(triton.cdiv(max_kv, DQ_TOK), B, KVH)](
        k_cache, v_cache, ks, vs, block_tables, kv_len, kd, vd, block_tables.stride(0), max_kv,
        KVH=KVH, D=D, block_size=block_size, BT=DQ_TOK, SCALE_FP8=scale_fp8, num_warps=4)
    o = torch.empty_like(q)
    attn_bf16_kernel[(triton.cdiv(Nq, rows), KVH)](
        q, kd, vd, q_seq, q_ctx, o, q.stride(0), q.stride(1), o.stride(0), o.stride(1),
        scale, Nq, max_kv,
        KVH=KVH, D=D, group=group, ROWS=rows, BM=max(MMA_M, rows * group), BN=BN, num_warps=num_warps)
    return o
