#!/usr/bin/env python3
"""Qwen3-32B NVFP4 on the 4090: 10 prefills x 2048 real-text tokens. Hooks every Attention layer and measures the
k (after k_norm + RoPE) / v (raw) that the fp4 store kernel sees: per-16 block scale amax/6 vs the e4m3 range
(single level, no global scale) + fake-quant NRMSE of single level vs two level (oracle per-layer-call global
g = amax / (6 * 448)). Writes kv_range.json and prints a summary."""
import glob, json
from pathlib import Path
import torch
from transformers import AutoTokenizer
from nanovllm import LLM, SamplingParams
from nanovllm.layers.attention import Attention
from nanovllm.utils.context import get_context

MODEL, PLEN, NPROMPT = "/root/huggingface/Qwen3-32B_nvfp4", 2048, 10
E4M3_MAX, E4M3_MIN_NORMAL, E4M3_MIN = 448., 2. ** -6, 2. ** -9
LO, HI, BINS = -24., 12., 36                                      # log2(scale) histogram, 1 bin per octave
GRID = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device="cuda")
MID = (GRID[1:] + GRID[:-1]) / 2


def fake_quant(b, g=None):
    """b [.., 16] fp32 blocks -> dequantized, NVFP4 with e4m3 block scale (and optional fp32 global g)."""
    x = b / g if g is not None else b
    s = (x.abs().amax(-1, keepdim=True) / 6).clamp(E4M3_MIN, E4M3_MAX).to(torch.float8_e4m3fn).float()
    u = x / s
    q = GRID[torch.bucketize(u.abs(), MID)] * u.sign()
    return q * s * (g if g is not None else 1.)


stats = {}                                                          # (layer, "k"/"v") -> accumulators


def record(layer, name, t):
    b = t.float().reshape(-1, 16)                                   # [N * KVH * D/16, 16], head_dim-contiguous
    s = b.abs().amax(-1) / 6                                        # raw single-level block scale
    st = stats.setdefault((layer, name), dict(blocks=0, zero=0, below_min=0, subnormal=0, overflow=0,
                                              max_scale=0., min_nz_scale=float("inf"), amax=0.,
                                              err1=0., err2=0., ref=0., hist=[0.] * BINS))
    nz = s > 0
    st["blocks"] += s.numel(); st["zero"] += int((~nz).sum())
    st["below_min"] += int((nz & (s < E4M3_MIN)).sum())
    st["subnormal"] += int(((s >= E4M3_MIN) & (s < E4M3_MIN_NORMAL)).sum())
    st["overflow"] += int((s > E4M3_MAX).sum())
    st["max_scale"] = max(st["max_scale"], float(s.max()))
    if nz.any(): st["min_nz_scale"] = min(st["min_nz_scale"], float(s[nz].min()))
    st["amax"] = max(st["amax"], float(b.abs().max()))
    h = torch.histc(torch.log2(s[nz]).clamp(LO, HI - 1e-3), BINS, LO, HI).tolist()
    st["hist"] = [a + c for a, c in zip(st["hist"], h)]
    g = b.abs().max() / (6 * E4M3_MAX)
    st["ref"] += float((b * b).sum())
    st["err1"] += float(((fake_quant(b) - b) ** 2).sum())
    st["err2"] += float(((fake_quant(b, g) - b) ** 2).sum())


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    text = "\n\n".join(Path(f).read_text(errors="ignore") for f in
                       sorted(glob.glob("/root/nano-vllm/**/*.md", recursive=True) +
                              glob.glob("/root/nano-vllm/nanovllm/**/*.py", recursive=True)))
    ids = tok(text)["input_ids"]
    assert len(ids) >= PLEN * NPROMPT, f"only {len(ids)} tokens of text"
    stride = len(ids) // NPROMPT
    prompts = [ids[i * stride: i * stride + PLEN] for i in range(NPROMPT)]

    llm = LLM(MODEL, max_model_len=4096, max_num_batched_tokens=PLEN, max_num_seqs=1, kv_quant_target="fp4",
              paged_attn_impl="triton", weight_quant="nvfp4", weight_scale_fp8=True, gpu_memory_utilization=0.9,
              enforce_eager=False)
    attns = [m for m in llm.model_runner.model.modules() if isinstance(m, Attention)]
    assert len(attns) == 64, len(attns)
    for layer, m in enumerate(attns):
        orig = m.forward
        def hooked(q, k, v, _orig=orig, _layer=layer):
            if get_context().is_prefill:
                record(_layer, "k", k); record(_layer, "v", v)
            return _orig(q, k, v)
        m.forward = hooked

    llm.generate(prompts, SamplingParams(temperature=0.6, max_tokens=1), use_tqdm=False)

    out = {f"{l}_{n}": st for (l, n), st in sorted(stats.items())}
    Path("kv_range.json").write_text(json.dumps(dict(prompts=NPROMPT, prompt_len=PLEN, layers=out), indent=1))
    for n in ("k", "v"):
        rows = [(l, st) for (l, nn), st in sorted(stats.items()) if nn == n]
        tot = lambda key: sum(st[key] for _, st in rows)
        B = tot("blocks")
        print(f"\n== {n.upper()}  ({B:,} blocks over {len(rows)} layers, {NPROMPT} x {PLEN} tok)")
        print(f"  zero {tot('zero') / B:.3%} | below e4m3 min (clamped up) {tot('below_min') / B:.3%} | "
              f"e4m3 subnormal {tot('subnormal') / B:.3%} | overflow >448 {tot('overflow') / B:.4%}")
        print(f"  max block scale {max(st['max_scale'] for _, st in rows):.3g} (e4m3 max 448) | "
              f"max |x| {max(st['amax'] for _, st in rows):.3g} (single-level ceiling 2688) | "
              f"min nonzero scale {min(st['min_nz_scale'] for _, st in rows):.3g}")
        print(f"  NRMSE single-level {(tot('err1') / tot('ref')) ** .5:.4f} | two-level {(tot('err2') / tot('ref')) ** .5:.4f}")
        worst = sorted(rows, key=lambda r: -(r[1]["below_min"] + r[1]["subnormal"]) / r[1]["blocks"])[:5]
        print("  worst layers (below-min + subnormal %, NRMSE 1lvl / 2lvl):")
        for l, st in worst:
            print(f"    L{l:<2d} {(st['below_min'] + st['subnormal']) / st['blocks']:7.2%}  "
                  f"{(st['err1'] / st['ref']) ** .5:.4f} / {(st['err2'] / st['ref']) ** .5:.4f}  "
                  f"max|x| {st['amax']:.3g}")


if __name__ == "__main__":
    main()
