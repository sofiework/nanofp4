"""FP8 (e4m3) KV cache for the KL benchmark only — quality, not speed. Lives outside nanovllm/ so the
shipped kernels (layers/paged_attn.py, layers/attention.py) stay untouched.

Format: e4m3 codes (stored as uint8 bytes) + one fp32 scale per (token, kv head), scale = amax / 448 —
the same recipe as utils/kv_quant.fake_quant_kv("fp8") and the fp8 KV path removed in the 2026-08-12
paged_attn.py rewrite.
  - store: quantize the step's k/v and write codes + scale at slot_mapping (-1 = skip)
  - read : gather the seq's blocks, dequantize them to a temp bf16 paged cache, and run the same paged
    flash_attn decode call the bf16 reference uses, so the only difference from bf16 KV is the
    quantization error
Decode only: the benchmark feeds every token as a 1-token decode step.
"""
import torch
from flash_attn import flash_attn_with_kvcache

from nanovllm.utils.context import get_context

E4M3_MAX = 448.0


def make_pool(n_layers, num_blocks, block_size, kvh, hd):
    # cache [2, L, num_blocks, BS, KVH, D] e4m3 bytes, scale [2, L, num_blocks, BS, KVH] fp32
    cache = torch.zeros(2, n_layers, num_blocks, block_size, kvh, hd, dtype=torch.uint8)
    scale = torch.ones(2, n_layers, num_blocks, block_size, kvh, dtype=torch.float32)
    return cache, scale


def _store(x, cache, scale, slot_mapping):
    # x [n, KVH, D] -> e4m3 codes + per-(token, head) scale at the flat slot index
    n, kvh, d = x.shape
    keep = slot_mapping >= 0
    xf = x.float()
    s = (xf.abs().amax(dim=-1) / E4M3_MAX).clamp_min(1e-12)
    codes = (xf / s.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8)
    slots = slot_mapping[keep].long()
    cache.view(-1, kvh, d)[slots] = codes[keep]
    scale.view(-1, kvh)[slots] = s[keep]


def _gather(cache, scale, block_tables, num_blocks):
    # each seq's first num_blocks blocks dequantized to bf16, packed as a paged cache [B * nb, BS, KVH, D]
    blocks = block_tables[:, :num_blocks].long()
    c = cache[blocks]                                   # [B, nb, BS, KVH, D]
    s = scale[blocks]                                   # [B, nb, BS, KVH]
    x = c.view(torch.float8_e4m3fn).float() * s.unsqueeze(-1)
    return x.to(torch.bfloat16).flatten(0, 1)


def attention_decode(module, q, k, v):
    """Attention.forward replacement for kv_quant_fmt == "fp8" (decode only)."""
    context = get_context()
    assert not context.is_prefill, "fp8 KL path is decode-only"
    _store(k, module.k_cache, module.k_scale, context.slot_mapping)
    _store(v, module.v_cache, module.v_scale, context.slot_mapping)
    block_size = module.k_cache.size(1)
    num_blocks = (int(context.context_lens.max()) + block_size - 1) // block_size
    k_deq = _gather(module.k_cache, module.k_scale, context.block_tables, num_blocks)
    v_deq = _gather(module.v_cache, module.v_scale, context.block_tables, num_blocks)
    B = q.size(0)
    temp_tables = torch.arange(B * num_blocks, dtype=torch.int32, device=q.device).view(B, num_blocks)
    return flash_attn_with_kvcache(q.unsqueeze(1), k_deq, v_deq, cache_seqlens=context.context_lens,
                                   block_table=temp_tables, softmax_scale=module.scale, causal=True)
