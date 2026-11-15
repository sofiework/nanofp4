"""Decode ablation copy of nanovllm/layers/paged_attn_triton.py (that file is not edited): one
DECODE_LUT constexpr picks the E2M1 nibble -> value path, everything else byte-identical.
  arith: _e2m1_decode (sign / exp / mant arithmetic, the production path)
  lut  : 16-entry fp16 table loaded once per program, indexed with tl.gather (lowered through SMEM)

Original docstring:
Triton port of paged_attn_minimal.cu: paged-KV attention read, fp4 / bf16 KV cache, bf16 tensor-core
dot with fp32 accumulation, online softmax.

Same algorithm as the CUDA kernel:
  - program = (ROWS query rows, KV head); its q tile is the ROWS * group (query row, GQA head) pairs,
    row r -> query row row0 + r // group, q head kv_head_index * group + r % group, padded to BM >= 16 rows
  - walk KV tiles of [0, row_max) BN = 32 tokens at a time; each [BN, D] K/V tile is dequantized to
    bf16 once (fp4: both nibbles of each byte decoded, times the per-16 scale) and shared by all rows
  - S = q K^T and O += P V are bf16 tl.dot (tensor core mma) with fp32 accumulators; P is rounded to
    bf16 before the dot and the row sum l is taken over the rounded P
  - per-row causal mask (token >= that row's ctx -> -inf); pad rows get ctx 1 so they never go NaN
The CUDA kernel's warp split (warp_row_idx / warp_col_idx) and smem fragment loads are Triton's job.
"""
import torch
import triton
import triton.language as tl

from nanovllm.layers.nvfp4_gemm import _e2m1_decode
BN = 32         # k / v tile [BN, D]
E2M1_LUT = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)
_LUT = {}


@triton.jit
def _dec(code, lut, DECODE_LUT: tl.constexpr):
    if DECODE_LUT:
        shape: tl.constexpr = code.shape
        return tl.reshape(tl.gather(lut, tl.reshape(code, (code.numel,)).to(tl.int32), 0), shape)
    return _e2m1_decode(code)
MMA_M = 16      # tl.dot minimum M


@triton.jit
def _load_kv_scale(S_ptr, off, mask, SCALE_FP8: tl.constexpr):
    # e4m3 scale arrives as a uint8 view (Triton can't reinterpret a passed-in pointer's dtype) ->
    # load the bytes and bitcast (sm_89 only); fp32 loads straight through
    s = tl.load(S_ptr + off, mask=mask, other=0)
    if SCALE_FP8:
        return s.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    return s.to(tl.float32)      # explicit: triton type-checks both arms of the constexpr branch


@triton.jit
def paged_attn_kernel(
    Q_ptr, LUT_ptr, K_ptr, V_ptr, Kscale_ptr, Vscale_ptr, BT_ptr, QSEQ_ptr, QCTX_ptr, O_ptr,
    stride_qm, stride_qk, stride_om, stride_on, stride_bt,
    scale, Nq,
    KVH: tl.constexpr, D: tl.constexpr, block_size: tl.constexpr, group: tl.constexpr, ROWS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, FP4: tl.constexpr, SCALE_FP8: tl.constexpr, DECODE_LUT: tl.constexpr,
):
    lut = tl.load(LUT_ptr + tl.arange(0, 16))      # fp16 E2M1 table (unused on the arith arm)
    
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

    d = tl.arange(0, D)

    # load q tile - bf16 [BM, D]
    q = tl.load(Q_ptr + qi[:, None] * stride_qm + head[:, None] * stride_qk + d[None, :],
                mask=valid[:, None], other=0.)       

    m = tl.full([BM], float("-inf"), dtype=tl.float32)
    l = tl.zeros([BM], dtype=tl.float32)
    o = tl.zeros([BM, D], dtype=tl.float32)

    n = tl.arange(0, BN)

    # loop KV tiles of [0, row_max), each tile [BN, D]
    for tok0 in range(0, row_max, BN):
        tok = tok0 + n # tile's idx over BN
        tok_mask = tok < row_max # boundary mask
        
        # logical token -> physical slot -> (slot, kv head) row of the cache
        phys = tl.load(BT_ptr + seq_index * stride_bt + tok // block_size, mask=tok_mask, other=0)
        kv_row = ((phys * block_size + tok % block_size) * KVH + kv_head_index).to(tl.int64)

        # load one [BN, D] K/V tile, dequant to bf16
        if FP4:
            c = tl.arange(0, D // 2)                 # byte c holds d = 2c (low nibble), 2c + 1 (high)
            k_bytes = tl.load(K_ptr + kv_row[:, None] * (D // 2) + c[None, :], mask=tok_mask[:, None], other=0)
            v_bytes = tl.load(V_ptr + kv_row[:, None] * (D // 2) + c[None, :], mask=tok_mask[:, None], other=0)
            
            # keep the nibbles named (inlining them into _e2m1_decode spills, see paged_attn.py)
            k_lo = k_bytes & 0x0F
            k_hi = k_bytes >> 4
            v_lo = v_bytes & 0x0F
            v_hi = v_bytes >> 4

            # [BN, D//2, 2] -> [BN, D]: lo, hi, lo, hi, ... == d order
            k_unit = tl.reshape(tl.join(_dec(k_lo, lut, DECODE_LUT), _dec(k_hi, lut, DECODE_LUT)), (BN, D))
            v_unit = tl.reshape(tl.join(_dec(v_lo, lut, DECODE_LUT), _dec(v_hi, lut, DECODE_LUT)), (BN, D))

            # one scale per 16 d -> stretch [BN, D//16] to [BN, D]
            sg = tl.arange(0, D // 16)
            s_off = kv_row[:, None] * (D // 16) + sg[None, :]
            k_s = _load_kv_scale(Kscale_ptr, s_off, tok_mask[:, None], SCALE_FP8)
            v_s = _load_kv_scale(Vscale_ptr, s_off, tok_mask[:, None], SCALE_FP8)
            k_s = tl.reshape(tl.broadcast_to(k_s[:, :, None], (BN, D // 16, 16)), (BN, D))
            v_s = tl.reshape(tl.broadcast_to(v_s[:, :, None], (BN, D // 16, 16)), (BN, D))
            k = (k_unit.to(tl.float32) * k_s).to(tl.bfloat16)
            v = (v_unit.to(tl.float32) * v_s).to(tl.bfloat16)
        else:
            k = tl.load(K_ptr + kv_row[:, None] * D + d[None, :], mask=tok_mask[:, None], other=0.)
            v = tl.load(V_ptr + kv_row[:, None] * D + d[None, :], mask=tok_mask[:, None], other=0.)

        # S = q K^T: bf16 mma, fp32 acc
        s = tl.dot(q, tl.trans(k)) * scale
        s = tl.where(tok[None, :] < ctx[:, None], s, float("-inf"))   # causal mask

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

    # O / l, wb to global in bf16
    tl.store(O_ptr + qi[:, None] * stride_om + head[:, None] * stride_on + d[None, :],
             (o / l[:, None]).to(O_ptr.dtype.element_ty), mask=valid[:, None])


def paged_attn(q, k_cache, v_cache, block_tables, q_seq, q_ctx, scale,
               fmt="", k_scale=None, v_scale=None, rows=1, decode="arith", num_warps=4):
    """Same interface as paged_attn_minimal.cu. q: [Nq, H, D] bf16 -> o: [Nq, H, D].
    k_cache/v_cache: [num_blocks, block_size, KVH, D//PACK] (+ scale [.., D//16], fp32 or e4m3, if fmt == "fp4").
    rows: query rows per program (BM = rows * group); rows > 1 needs every group of rows in one seq."""
    assert fmt in ("", "fp4"), f"unsupported kv quant fmt: {fmt!r}"
    Nq, H, D = q.shape
    block_size, KVH = k_cache.shape[1], k_cache.shape[2]
    group = H // KVH
    assert q.dtype == torch.bfloat16 and q.stride(2) == 1, "q: bf16, unit-stride head_dim"
    assert k_cache.is_contiguous() and v_cache.is_contiguous(), "contiguous cache"
    assert D % 16 == 0 and D & (D - 1) == 0, "head_dim must be a power of 2 >= 16"
    assert group & (group - 1) == 0 and rows & (rows - 1) == 0, "group and rows must be powers of 2"
    if rows > 1:    # each group of rows must be one seq (host sync)
        pad = q_seq.new_full(((Nq + rows - 1) // rows * rows - Nq,), -1)
        grp = torch.cat([q_seq, pad]).view(-1, rows)
        last = grp.max(1).values
        assert ((grp == last[:, None]) | (grp == -1)).all(), "rows > 1: each group of rows must belong to one seq"

    o = torch.empty_like(q)
    fp4 = fmt == "fp4"
    scale_fp8 = fp4 and k_scale.dtype == torch.float8_e4m3fn
    ks, vs = (k_scale.view(torch.uint8), v_scale.view(torch.uint8)) if scale_fp8 else (k_scale, v_scale)
    if not fp4:
        ks = vs = q     # unused, any pointer

    # launch grid (row groups, num_kv_heads); 4 warps like the CUDA kernel's 128 threads
    if q.device not in _LUT:
        _LUT[q.device] = torch.tensor(E2M1_LUT, dtype=torch.float16, device=q.device)
    paged_attn_kernel[(triton.cdiv(Nq, rows), KVH)](
        q, _LUT[q.device], k_cache, v_cache, ks, vs, block_tables, q_seq, q_ctx, o,
        q.stride(0), q.stride(1), o.stride(0), o.stride(1), block_tables.stride(0),
        scale, Nq,
        KVH=KVH, D=D, block_size=block_size, group=group, ROWS=rows, BM=max(MMA_M, rows * group), BN=BN,
        FP4=fp4, SCALE_FP8=scale_fp8, DECODE_LUT=decode == "lut",
        num_warps=num_warps,
    )
    return o
