"""Weight-quantization KL baseline that fits a 47 GB MIG slice: KL(P_bf16-weights || Q_NVFP4-weights), bf16 KV.

Teacher forcing as one causal prefill per reference (flash_attn varlen, no KV cache) instead of token-by-token
decode: under a causal mask every position sees exactly the same inputs, so the logits are the same up to kernel
rounding (bf16 noise, far below the weight-quant effect being measured).
  1. bf16 model lives on the CPU; each layer is moved to the GPU once, run over all refs, and moved back
     (GPU holds one layer + the refs' hidden states, a few GB).
  2. The bf16 model is freed; the NVFP4 model is built on the GPU and prefills each ref.
  3. KL / top-1 / NLL from each model's own lm_head, over the full vocab, in position chunks.

Run (from the repo root; ~80 GB host RAM for the bf16 weights):
  python benchmarks/kv_kl/bench_w_kl_prefill.py --ref-model <Qwen3-32B bf16> --model <Qwen3-32B_nvfp4> \
      --refs benchmarks/kv_kl/refs --out benchmarks/results/kv_kl_weights
"""
import os, sys, time, socket, argparse
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from transformers import AutoConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.quant import set_weight_quant
from nanovllm.layers import rotary_embedding
from nanovllm.utils.loader import load_model
from nanovllm.utils.context import set_context, reset_context
from bench_kv_kl import load_refs

CHUNK = 2048    # positions per lm_head / KL chunk


def prefill_context(n):
    cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
    set_context(True, cu, cu, n, n)


@torch.inference_mode()
def bf16_hidden(path, token_lists):
    """Final hidden states [S, H] per ref from the bf16 model, run layer by layer from host memory."""
    torch.set_default_device("cpu")
    set_weight_quant(False)
    model = Qwen3ForCausalLM(AutoConfig.from_pretrained(path))
    t0 = time.time()
    load_model(model, path)
    print(f"bf16 weights loaded to host in {time.time() - t0:.0f}s", flush=True)
    torch.set_default_device("cuda")    # params stay on the host; anything created during forward goes to the GPU
    m = model.model
    m.embed_tokens.cuda()
    ids = [torch.tensor(t, dtype=torch.int64, device="cuda") for t in token_lists]
    pos = [torch.arange(len(t), dtype=torch.int64, device="cuda") for t in token_lists]
    hidden = [m.embed_tokens(x) for x in ids]
    residual = [None] * len(ids)
    m.embed_tokens.cpu()
    t0 = time.time()
    for li, layer in enumerate(m.layers):
        layer.cuda()
        for i in range(len(ids)):
            prefill_context(len(ids[i]))
            hidden[i], residual[i] = layer(pos[i], hidden[i], residual[i])
            reset_context()
        layer.cpu()
        if (li + 1) % 8 == 0:
            print(f"  bf16 layer {li + 1}/{len(m.layers)} ({time.time() - t0:.0f}s)", flush=True)
    m.norm.cuda()
    hidden = [m.norm(h, r)[0] for h, r in zip(hidden, residual)]
    lm_head = model.lm_head.weight.data.cuda()
    del model, m
    return hidden, lm_head


@torch.inference_mode()
def nvfp4_hidden(path, token_lists):
    hf_config = AutoConfig.from_pretrained(path)
    qc = getattr(hf_config, "quantization_config", None)
    try:
        group_size = int(qc["config_groups"]["group_0"]["weights"]["group_size"])
    except Exception:
        group_size = 16
    # NVFP4 weights as bench_fp4_4090.py (weight_quant="nvfp4", weight_scale_fp8=True). The e4m3 scale load needs
    # sm_89+; below that keep the scale in fp16, which holds every e4m3 value exactly (same weights, bit for bit)
    scale_fp8 = torch.cuda.get_device_capability() >= (8, 9)
    set_weight_quant(True, group_size, scale_fp8)
    model = Qwen3ForCausalLM(hf_config)
    model.nvfp4_group_size, model.nvfp4_scale_fp8 = group_size, scale_fp8
    set_weight_quant(False)
    load_model(model, path)
    hidden = []
    for t in token_lists:
        x = torch.tensor(t, dtype=torch.int64)
        prefill_context(len(t))
        hidden.append(model.model(x, torch.arange(len(t), dtype=torch.int64)))
        reset_context()
    return hidden, model.lm_head.weight.data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-model", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--refs", default="benchmarks/kv_kl/refs")
    ap.add_argument("--out", default="benchmarks/results/kv_kl_weights")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    refs = load_refs(args.refs, args.seq_len)
    if args.limit:
        refs = refs[:args.limit]
    tokens = [r["token_ids"] for r in refs]
    print(f"{len(refs)} refs x {args.seq_len} tokens (prefill teacher forcing)", flush=True)

    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    dist.init_process_group("nccl", f"tcp://localhost:{port}", world_size=1, rank=0)
    torch.cuda.set_device(0)
    torch.set_default_dtype(torch.bfloat16)

    h_ref, w_ref = bf16_hidden(args.ref_model, tokens)
    torch.cuda.empty_cache()
    rotary_embedding.get_rope.cache_clear()    # the cached rope lives on the CPU with the bf16 model
    h_q, w_q = nvfp4_hidden(args.model, tokens)
    print(f"GPU peak {torch.cuda.max_memory_allocated() / (1 << 30):.1f}G on {torch.cuda.get_device_name(0)}", flush=True)

    out = {k: np.zeros((len(refs), args.seq_len), dtype=np.float32) for k in ("kl_w", "top1_w", "nll_bf16w", "nll_nvfp4w")}
    with torch.inference_mode():
        for i, t in enumerate(tokens):
            nxt = torch.tensor(t[1:] + [0], dtype=torch.int64, device="cuda")
            for s in range(0, args.seq_len, CHUNK):
                p = torch.log_softmax(F.linear(h_ref[i][s:s + CHUNK], w_ref).float(), dim=-1)
                q = torch.log_softmax(F.linear(h_q[i][s:s + CHUNK], w_q).float(), dim=-1)
                rows = torch.arange(p.size(0), device="cuda")
                n = nxt[s:s + CHUNK]
                out["kl_w"][i, s:s + CHUNK] = (p.exp() * (p - q)).sum(-1).cpu().numpy()
                out["top1_w"][i, s:s + CHUNK] = (p.argmax(-1) == q.argmax(-1)).float().cpu().numpy()
                out["nll_bf16w"][i, s:s + CHUNK] = (-p[rows, n]).cpu().numpy()
                out["nll_nvfp4w"][i, s:s + CHUNK] = (-q[rows, n]).cpu().numpy()
            out["nll_bf16w"][i, -1] = out["nll_nvfp4w"][i, -1] = np.nan    # no next reference token
            print(f"  {refs[i]['name']}: mean KL {out['kl_w'][i].mean():.4e}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, "per_token_prefill.npz"), names=np.array([r["name"] for r in refs]),
             domains=np.array([r["domain"] for r in refs]), **out)
    print(f"mean KL(bf16 weights || NVFP4 weights) = {out['kl_w'].mean():.4e}, top-1 agreement "
          f"{100 * out['top1_w'].mean():.2f}%, NLL bf16 {np.nanmean(out['nll_bf16w']):.4f} -> "
          f"NVFP4 {np.nanmean(out['nll_nvfp4w']):.4f}  ({out['kl_w'].size} positions)")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
