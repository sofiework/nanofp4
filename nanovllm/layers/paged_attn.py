"""Paged-KV attention read + fp4 quant store for a quantized (NVFP4) KV cache.

flash-attn (FA2) can't read a quantized paged KV cache, so with KV quant on we replace BOTH read
paths with one Triton kernel that dequantizes in-loop:
  - decode         : one query row per seq
  - verify/prefill : several query rows per seq (chunked prefill / spec-verify / prefix cache)
Both are the same shape — query rows attending to their causal history [0, ctx) in the paged cache —
so one kernel covers them: program = (query row, KV head) — the G = H // KVH query heads sharing that
KV head ride along in one tl.dot, so K/V is read once instead of G times; the row's seq index (q_seq)
and causal length (q_ctx) come from the host, then walk that seq's block table with an online softmax.

Cache layout ([block, token, kv_head, ..], allocated by ModelRunner.allocate_kv_cache):
  ""    : cache bf16  [.., D]      no scale                (reference path only — FA2 owns real bf16)
  "fp4" : cache uint8 [.., D//2]   scale [.., D//16]        (E2M1, per-(token,head,16-block) amax/6)
The scale pool is fp32 or fp8_e4m3 (a quarter of the KV bytes: 96 -> 72 KB per token on Qwen3-32B);
the kernels switch on its dtype, so ModelRunner decides. e4m3 needs sm_89 (Triton can't compile it on
sm_86) and is passed as a uint8 view, since Triton can't reinterpret a passed-in pointer's dtype.
The fp4 store matches utils/kv_quant.fake_quant_kv("fp4") bit for bit (so accept rate == the
fake-quant measurement) and runs on a fixed grid, so the decode step stays CUDA-graph-capturable.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from nanovllm.layers.nvfp4_gemm import _e2m1_decode

_E4M3_MIN = 2. ** -9      # smallest positive e4m3 (subnormal); a smaller scale would flush to 0
_E4M3_MAX = 448.


@triton.jit
def _load_kv_scale(S_ptr, off, mask, SCALE_FP8: tl.constexpr):
    # fp8 scale arrives as a uint8 view (Triton can't reinterpret a passed-in pointer's dtype), so
    # load the bytes and bitcast; fp32 loads straight through.
    s = tl.load(S_ptr + off, mask=mask, other=0)
    if SCALE_FP8:
        return s.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    return s.to(tl.float32)      # explicit: triton type-checks both arms of the constexpr branch


@triton.jit
def paged_attn_kernel(
    Q_ptr, K_ptr, V_ptr, KS_ptr, VS_ptr, BT_ptr, QSEQ_ptr, QCTX_ptr, O_ptr,
    stride_qn, stride_qh, stride_on, stride_oh, stride_bt,
    scale,
    KVH: tl.constexpr, D: tl.constexpr, D_POW2: tl.constexpr, BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr, G: tl.constexpr, G_PAD: tl.constexpr,
    PACK: tl.constexpr, IS_FP4: tl.constexpr, SCALE_FP8: tl.constexpr,
):
    # arg: q/o stride = (token_stride, head_stride); bt stride = per-seq row of the block table

    # Program indices — one program per (query row, KV head), grid = (Nq, KVH). the G = H // KVH query
    # heads of that GQA group are handled together so their shared K/V is read once, not G times.
    query_index = tl.program_id(0)   # ranges S
    kv_head_index = tl.program_id(1) # ranges KVH

    seq_index = tl.load(QSEQ_ptr + query_index)      # which seq this row belongs to
    ctx = tl.load(QCTX_ptr + query_index)            # its causal length: attend over [0, ctx)

    # arange must be a power of 2 -> pad head_dim to D_POW2 and mask d < D (no-op at D=128, needed
    # for the eagle3 draft head_dim 80). padded lanes load 0, add 0 to the dot, are not stored.
    # the group dim is padded to G_PAD >= 16 because that is tl.dot's minimum M.
    d = tl.arange(0, D_POW2)
    dm = d < D
    g = tl.arange(0, G_PAD)
    gm = g < G
    qh = kv_head_index * G + g                       # the query heads this program owns
    qi = tl.load(Q_ptr + query_index * stride_qn + qh[:, None] * stride_qh + d[None, :],
                 mask=gm[:, None] & dm[None, :], other=0.).to(tl.float32) * scale

    # fp4 packs 2 codes per byte -> a cache row is D // PACK wide and lane d reads byte d // 2 (low
    # nibble = even d), with one scale per 16 lanes. PACK == 1 for bf16, so the indexing is shared.
    CACHE_D: tl.constexpr = D // PACK
    SCALE_D: tl.constexpr = D // 16
    d_byte = (d // PACK)[None, :]
    d_grp = (d // 16)[None, :]
    odd = ((d & 1) == 1)[None, :]

    # fp32 only inside the kernel, input/output in bf16
    mi = tl.full([G_PAD], float("-inf"), dtype=tl.float32)
    li = tl.zeros([G_PAD], dtype=tl.float32)
    oi = tl.zeros([G_PAD, D_POW2], dtype=tl.float32)

    offs = tl.arange(0, BLOCK_N)
    # walk BLOCK_N tokens at a time (BLOCK_N divides the paged block, so a tile never straddles two
    # blocks): a whole [BLOCK, D] tile per step would blow the register budget once G rows ride along.
    for j in range(0, tl.cdiv(ctx, BLOCK_N)):
        tok0 = j * BLOCK_N
        phys = tl.load(BT_ptr + seq_index * stride_bt + tok0 // BLOCK)   # logical -> physical block
        in_blk = tok0 % BLOCK + offs                                     # token-in-block
        mask = tok0 + offs < ctx                                         # tail of the context
        kvmask = mask[:, None] & dm[None, :]                             # token-in-ctx AND head_dim-in-D
        # phys * BLOCK + token-in-block == the flat slot index store_kv_quant wrote to
        kv_off = (phys * BLOCK + in_blk[:, None]) * (KVH * CACHE_D) + kv_head_index * CACHE_D + d_byte
        kj = tl.load(K_ptr + kv_off, mask=kvmask, other=0)
        vj = tl.load(V_ptr + kv_off, mask=kvmask, other=0)

        if IS_FP4:
            # arithmetic E2M1 decode, no LUT gather: bit-identical to tl.load(LUT + code) and 1.10x
            # (batch 1-8) to 1.31x (batch 32 / prefill) faster on a 4090 — see bench_paged_attn.py.
            # keep the nibbles in their own names: inlining them into _e2m1_decode(tl.where(...)) makes
            # triton allocate 40 regs instead of 168 (more spill traffic), measured 2.2x slower.
            k_code = tl.where(odd, kj >> 4, kj & 0x0F)
            v_code = tl.where(odd, vj >> 4, vj & 0x0F)
            kj = _e2m1_decode(k_code)
            vj = _e2m1_decode(v_code)
            s_off = (phys * BLOCK + in_blk[:, None]) * (KVH * SCALE_D) + kv_head_index * SCALE_D + d_grp
            kj = kj * _load_kv_scale(KS_ptr, s_off, kvmask, SCALE_FP8)   # fp16 code * fp32 scale
            vj = vj * _load_kv_scale(VS_ptr, s_off, kvmask, SCALE_FP8)
        else:
            kj = kj.to(tl.float32)
            vj = vj.to(tl.float32)

        # qkT / un-normalized softmax for the whole group at once (q already scaled). ieee: keep the
        # fp32 accumulation exact — tf32 would drop the dequantized K to a 10-bit mantissa.
        s = tl.dot(qi, tl.trans(kj), input_precision="ieee")
        s = tl.where(mask[None, :], s, float("-inf"))    # exp(-inf - m) = 0 -> no contribution

        m_new = tl.maximum(mi, tl.max(s, axis=1))
        delta = tl.exp(mi - m_new)
        p = tl.exp(s - m_new[:, None])
        li = li * delta + tl.sum(p, axis=1)
        oi = oi * delta[:, None] + tl.dot(p, vj, input_precision="ieee")
        mi = m_new

    tl.store(O_ptr + query_index * stride_on + qh[:, None] * stride_oh + d[None, :],
             (oi / li[:, None]).to(O_ptr.dtype.element_ty), mask=gm[:, None] & dm[None, :])


def paged_attn(q, k_cache, v_cache, block_tables, q_seq, q_ctx, scale,
               fmt="", k_scale=None, v_scale=None):
    """q: [Nq, H, D] -> o: [Nq, H, D]. k_cache/v_cache: [num_blocks, BLOCK, KVH, D//PACK] (+ fp32
    scale [.., D//16] when fmt == "fp4"). block_tables: [B, max_blocks] int32. q_seq/q_ctx: [Nq]
    int32 — each query row's seq index and causal length. fmt in {"", "fp4"}."""
    assert fmt in ("", "fp4"), f"unsupported kv quant fmt: {fmt!r}"
    Nq, H, D = q.shape
    BLOCK, KVH = k_cache.shape[1], k_cache.shape[2]
    o = torch.empty_like(q)
    scale_fp8 = k_scale is not None and k_scale.dtype == torch.float8_e4m3fn
    ks, vs = (k_scale.view(torch.uint8), v_scale.view(torch.uint8)) if scale_fp8 else (k_scale, v_scale)

    # launch grid (num_query_rows, num_kv_heads) — each program covers one GQA group of q heads
    paged_attn_kernel[(Nq, KVH)](
        q, k_cache, v_cache, ks, vs, block_tables, q_seq, q_ctx, o,
        q.stride(0), q.stride(1), o.stride(0), o.stride(1), block_tables.stride(0),
        scale,
        KVH=KVH, D=D, D_POW2=triton.next_power_of_2(D), BLOCK=BLOCK, BLOCK_N=min(BLOCK, 32),
        G=H // KVH, G_PAD=max(16, triton.next_power_of_2(H // KVH)),
        PACK=2 if fmt == "fp4" else 1, IS_FP4=fmt == "fp4", SCALE_FP8=scale_fp8,
        num_stages=2,      # 3 stages of [BLOCK_N, D] fp32 K/V tiles overflow the 100 KB smem limit
    )
    return o

# fp32 -> nib
@triton.jit
def _fp4_encode(xs):
    # normalized value -> E2M1 code 0..15: magnitude by nearest-grid thresholds, then the sign bit.
    # counting boundaries below |xs| == torch.bucketize(|xs|, midpoints) in kv_quant.fake_quant_kv.
    a = tl.abs(xs)
    idx = ((a > 0.25).to(tl.int32) + (a > 0.75).to(tl.int32) + (a > 1.25).to(tl.int32)
           + (a > 1.75).to(tl.int32) + (a > 2.5).to(tl.int32) + (a > 3.5).to(tl.int32) + (a > 5.0).to(tl.int32))
    return idx + tl.where(xs < 0, 8, 0).to(tl.int32)

# fuse 2 nib -> 1 uint8
@triton.jit
def _fp4_pack(even, odd, SCALE_FP8: tl.constexpr):
    # even/odd: [NB, 8] halves of each 16-wide block -> packed [NB, 8] (2 codes/byte) + scale [NB]
    # divide-by-6 stays plain `/`: a constant divisor folds to a reciprocal multiply in both triton and
    # torch, so the scales come out bit-identical. the per-element divide must be div_rn — triton's `/`
    # is ~1 ulp loose there (fdiv ieee_rounding=True does not help), which lifts a value sitting exactly
    # on a grid midpoint just above it and rounds it the wrong way vs kv_quant.fake_quant_kv.

    amax = tl.max(tl.maximum(tl.abs(even), tl.abs(odd)), axis=1)
    scale = tl.maximum(amax / 6.0, 1e-12)                       # E2M1 max = 6
    if SCALE_FP8:
        # round the scale to what the pool actually stores (and clamp into e4m3's range) BEFORE encoding,
        # or the codes would be normalized by a scale the reader never sees — up to 6% off per block.
        scale = tl.minimum(tl.maximum(scale, 2. ** -9), 448.)
        scale = scale.to(tl.float8e4nv).to(tl.float32)
    ce = _fp4_encode(libdevice.div_rn(even, scale[:, None]))
    co = _fp4_encode(libdevice.div_rn(odd, scale[:, None]))
    return (ce | (co << 4)).to(tl.uint8), scale


@triton.jit
def store_kv_fp4_kernel(
    K_ptr, V_ptr, KC_ptr, VC_ptr, KS_ptr, VS_ptr, SLOT_ptr,
    stride_kn, stride_kh, stride_cn, stride_ch, stride_sn, stride_sh,
    NB: tl.constexpr, NB_POW2: tl.constexpr, SCALE_FP8: tl.constexpr,
):
    # arg: (token_stride, kv_head_stride) for k/v in, for the packed cache, for the scale

    # one program per (token, kv head): a fixed [n, KVH] grid with slot == -1 skipped in-kernel, so
    # there is no host-side boolean mask / sync and the launch is CUDA-graph-capturable.
    token_index = tl.program_id(0)
    head_index = tl.program_id(1)
    slot = tl.load(SLOT_ptr + token_index)
    if slot == -1:
        return

    # NB = head_dim / 16 micro-blocks. arange must be a power of 2 -> pad to NB_POW2, mask nb < NB
    # (no-op at head_dim 128 -> 8; needed for the eagle3 draft head_dim 80 -> 5).
    nb = tl.arange(0, NB_POW2)[:, None]
    pair = tl.arange(0, 8)[None, :]
    m = nb < NB
    even = nb * 16 + pair * 2
    odd = even + 1
    in_off = token_index * stride_kn + head_index * stride_kh
    byte_off = slot * stride_cn + head_index * stride_ch + nb * 8 + pair
    s_off = slot * stride_sn + head_index * stride_sh + nb

    kp, ks = _fp4_pack(tl.load(K_ptr + in_off + even, mask=m, other=0.).to(tl.float32),
                       tl.load(K_ptr + in_off + odd, mask=m, other=0.).to(tl.float32), SCALE_FP8)
    vp, vs = _fp4_pack(tl.load(V_ptr + in_off + even, mask=m, other=0.).to(tl.float32),
                       tl.load(V_ptr + in_off + odd, mask=m, other=0.).to(tl.float32), SCALE_FP8)
    if SCALE_FP8:      # the pool is passed as a uint8 view, so write the e4m3 bytes
        ks = ks.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
        vs = vs.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    tl.store(KC_ptr + byte_off, kp, mask=m)
    tl.store(VC_ptr + byte_off, vp, mask=m)
    tl.store(KS_ptr + s_off, ks[:, None], mask=m)
    tl.store(VS_ptr + s_off, vs[:, None], mask=m)


@torch.no_grad()
def store_kv_quant(k, v, k_cache, v_cache, k_scale, v_scale, slot_mapping, fmt):
    """Write quantized k,v (+ per-16-block scales) into the paged cache at slot_mapping (-1 = skip).
    k,v: [n, KVH, D]. Only fmt == "fp4" exists."""
    assert fmt == "fp4", f"unsupported kv quant fmt: {fmt!r}"
    n, KVH, D = k.shape
    # the kernel indexes head_dim as unit-stride, but decode k/v arrive as qkv-split views -> force
    # contiguous (cheap: k,v hold one step's tokens) or the pack reads the wrong lanes.
    k, v = k.contiguous(), v.contiguous()
    kc, vc = k_cache.view(-1, KVH, D // 2), v_cache.view(-1, KVH, D // 2)

    scale_fp8 = k_scale.dtype == torch.float8_e4m3fn
    ks, vs = k_scale.view(-1, KVH, D // 16), v_scale.view(-1, KVH, D // 16)
    if scale_fp8:
        ks, vs = ks.view(torch.uint8), vs.view(torch.uint8)

    # launch grid (num_tokens, num_kv_heads)
    store_kv_fp4_kernel[(n, KVH)](
        k, v, kc, vc, ks, vs, slot_mapping,
        k.stride(0), k.stride(1), kc.stride(0), kc.stride(1), ks.stride(0), ks.stride(1),
        NB=D // 16, NB_POW2=triton.next_power_of_2(D // 16), SCALE_FP8=scale_fp8,
    )
