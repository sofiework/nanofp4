"""Weight-quantization KL baseline for the KV KL benchmark: KL(P_bf16-weights || Q_NVFP4-weights), both with bf16 KV.

Same refs, same teacher-forced pure decode as bench_kv_kl.py; only the weights differ. Both models are resident
in one process (bf16 ~65 GB + NVFP4 ~19.5 GB -> needs an H200), each with its own bf16 KV pool, and every step
feeds the same reference token to both.

Run (from the repo root):
  NVFP4_SPLIT_K=1 python benchmarks/kv_kl/bench_w_kl.py --ref-model <Qwen3-32B bf16> --model <Qwen3-32B_nvfp4> \
      --refs benchmarks/kv_kl/refs --out benchmarks/results/kv_kl_weights --batch 4 [--shard 0/3]
"""
import os, sys, time, socket, argparse
import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nanovllm.models.qwen3 import Qwen3ForCausalLM
from nanovllm.layers.quant import set_weight_quant
from nanovllm.layers.attention import Attention
from nanovllm.utils.loader import load_model
from nanovllm.utils.context import set_context, reset_context
from bench_kv_kl import BLOCK, make_pool, mount, load_refs


def build(path, nvfp4):
    hf_config = AutoConfig.from_pretrained(path)
    group_size = 16
    if nvfp4:
        qc = getattr(hf_config, "quantization_config", None)
        try:
            group_size = int(qc["config_groups"]["group_0"]["weights"]["group_size"])
        except Exception:
            pass
        # NVFP4 weights exactly as bench_fp4_4090.py (weight_quant="nvfp4", weight_scale_fp8=True)
        set_weight_quant(True, group_size, True)
    model = Qwen3ForCausalLM(hf_config)
    model.nvfp4_group_size, model.nvfp4_scale_fp8 = group_size, nvfp4
    set_weight_quant(False)
    load_model(model, path)
    return model, hf_config


@torch.inference_mode()
def run_batch(models, tokens, seq_len, log_every):
    """models: {"ref": model, "q": model}, each with its bf16 pool mounted. Returns {metric: [B, seq_len]}."""
    B = tokens.size(0)
    nblk = seq_len // BLOCK
    block_tables = torch.arange(B * nblk, dtype=torch.int32).view(B, nblk)
    out = {k: torch.zeros(B, seq_len, dtype=torch.float32) for k in ("kl_w", "top1_w", "nll_bf16w", "nll_nvfp4w")}
    rows = torch.arange(B)
    t0 = time.time()
    for t in range(seq_len):
        positions = torch.full((B,), t, dtype=torch.int64)
        slot_mapping = block_tables[:, t // BLOCK] * BLOCK + t % BLOCK
        context_lens = torch.full((B,), t + 1, dtype=torch.int32)
        logp = {}
        for name, model in models.items():
            set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
            logp[name] = torch.log_softmax(model.compute_logits(model(tokens[:, t], positions)).float(), dim=-1)
            reset_context()
        p, q = logp["ref"], logp["q"]
        out["kl_w"][:, t] = (p.exp() * (p - q)).sum(dim=-1)
        out["top1_w"][:, t] = (p.argmax(dim=-1) == q.argmax(dim=-1)).float()
        if t + 1 < seq_len:
            nxt = tokens[:, t + 1]
            out["nll_bf16w"][:, t] = -p[rows, nxt]
            out["nll_nvfp4w"][:, t] = -q[rows, nxt]
        if (t + 1) % log_every == 0 or t + 1 == seq_len:
            print(f"  t={t + 1}/{seq_len} {(time.time() - t0) / (t + 1) * 1e3:.0f} ms/step | "
                  f"weights: kl={out['kl_w'][:, :t + 1].mean():.3e} top1={out['top1_w'][:, :t + 1].mean():.4f}", flush=True)
    return {k: v.cpu() for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-model", required=True, help="bf16 checkpoint (reference P)")
    ap.add_argument("--model", required=True, help="NVFP4 checkpoint (Q)")
    ap.add_argument("--refs", default="benchmarks/kv_kl/refs")
    ap.add_argument("--out", default="benchmarks/results/kv_kl_weights")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--log-every", type=int, default=512)
    args = ap.parse_args()
    assert args.seq_len % BLOCK == 0
    if os.environ.get("NVFP4_SPLIT_K") != "1":
        print("WARNING: NVFP4_SPLIT_K != 1 -> the split-K decode GEMM is non-deterministic and adds noise to KL")

    refs = load_refs(args.refs, args.seq_len)
    shard, num_shards = map(int, args.shard.split("/"))
    refs = refs[shard::num_shards]
    if args.limit:
        refs = refs[:args.limit]
    print(f"{len(refs)} refs x {args.seq_len} tokens, batch={args.batch}")

    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    dist.init_process_group("nccl", f"tcp://localhost:{port}", world_size=1, rank=0)
    torch.set_default_dtype(torch.bfloat16)
    torch.set_default_device("cuda")
    models = {}
    models["ref"], hf_config = build(args.ref_model, nvfp4=False)
    models["q"], _ = build(args.model, nvfp4=True)

    L = hf_config.num_hidden_layers
    kvh = hf_config.num_key_value_heads
    hd = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
    B = min(args.batch, len(refs))
    nb = B * (args.seq_len // BLOCK)
    for model in models.values():
        cache, _ = make_pool("bf16", L, nb, kvh, hd, torch.bfloat16)
        mount([m for m in model.modules() if isinstance(m, Attention)], "bf16", cache, None)
    G = 1 << 30
    print(f"weights+pools allocated {torch.cuda.memory_allocated() / G:.1f}G of "
          f"{torch.cuda.get_device_properties(0).total_memory / G:.1f}G on {torch.cuda.get_device_name(0)}")

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"per_token_shard{shard}of{num_shards}.npz")
    results = {}
    for i in range(0, len(refs), B):
        chunk = refs[i:i + B]
        print(f"batch {i // B}: {[r['name'] for r in chunk]}", flush=True)
        tokens = torch.tensor([r["token_ids"] for r in chunk], dtype=torch.int64)
        res = run_batch(models, tokens, args.seq_len, args.log_every)
        for k, v in res.items():
            results.setdefault(k, []).append(v.numpy())
        done = refs[:i + len(chunk)]
        np.savez(out_path, names=np.array([r["name"] for r in done]), domains=np.array([r["domain"] for r in done]),
                 **{k: np.concatenate(v) for k, v in results.items()})
    kl = np.concatenate(results["kl_w"])
    print(f"mean KL(bf16 weights || NVFP4 weights) = {kl.mean():.4e} over {kl.size} positions")
    print("done ->", out_path)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
