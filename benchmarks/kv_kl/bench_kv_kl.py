"""KV-cache quantization KL benchmark (spec + plan: kv_quant_kl_plan.md at the repo root).

Qwen3-32B NVFP4 weights, loaded once. One KV pool per config:
  - bf16 : nano-vllm's bf16 paged cache + flash_attn decode            (reference P)
  - fp8  : benchmarks/kv_kl/fp8_kv.py (e4m3 + per-(token, head) fp32 scale, test-only)
  - fp4  : nano-vllm's shipped NVFP4 KV (store_kv_quant + paged_attn, per-16 e4m3 scale)
  - bf16_repeat : a second bf16 pool; KL(bf16 || bf16_repeat) must be exactly 0 (determinism check)

Teacher forcing, pure decode: every reference token, prompt included, goes in as a 1-token decode step
at position t (no prefill), so every attention read comes from the stored cache. At each step the same
token goes through every pool and the per-token scalars are computed on the GPU in fp32:
  KL(P_bf16 || Q_x) over the full vocab, top-1 agreement, and -log Q_x(next reference token).
Full-vocab log-probs are never stored. B reference sequences are batched per step.

Run (from the repo root, one GPU >= 48 GB, sm_89+ for the e4m3 fp4 scale):
  NVFP4_SPLIT_K=1 python benchmarks/kv_kl/bench_kv_kl.py --model <Qwen3-32B_nvfp4> \
      --refs benchmarks/kv_kl/refs --out benchmarks/results/kv_kl --batch 4 [--shard 0/2]
"""
import os, sys, json, glob, time, socket, argparse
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
import fp8_kv

BLOCK = 256

# route kv_quant_fmt == "fp8" to the test-only fp8 path; everything else is the shipped Attention.forward
_attention_forward = Attention.forward


def _forward(self, q, k, v):
    if self.kv_quant_fmt == "fp8":
        return fp8_kv.attention_decode(self, q, k, v)
    return _attention_forward(self, q, k, v)


Attention.forward = _forward


def make_pool(fmt, n_layers, nb, kvh, hd, dtype):
    # (cache, scale) shaped like ModelRunner.allocate_kv_cache: [2, L, nb, BS, KVH, d]
    if fmt == "fp8":
        return fp8_kv.make_pool(n_layers, nb, BLOCK, kvh, hd)
    if fmt == "fp4":
        cache = torch.zeros(2, n_layers, nb, BLOCK, kvh, hd // 2, dtype=torch.uint8)
        scale = torch.zeros(2, n_layers, nb, BLOCK, kvh, hd // 16, dtype=torch.uint8).view(torch.float8_e4m3fn)
        return cache, scale
    return torch.zeros(2, n_layers, nb, BLOCK, kvh, hd, dtype=dtype), None


def mount(attns, fmt, cache, scale):
    for i, a in enumerate(attns):
        a.k_cache, a.v_cache = cache[0, i], cache[1, i]
        a.kv_quant_fmt = "" if fmt == "bf16" else fmt
        a.paged_attn_impl = ""
        a.k_scale, a.v_scale = (scale[0, i], scale[1, i]) if scale is not None else (None, None)


def load_refs(refs_dir, seq_len):
    refs = []
    for path in sorted(glob.glob(os.path.join(refs_dir, "*.json"))):
        r = json.load(open(path))
        assert len(r["token_ids"]) >= seq_len, f"{path}: {len(r['token_ids'])} < {seq_len} tokens"
        r["token_ids"] = r["token_ids"][:seq_len]
        refs.append(r)
    return refs


@torch.inference_mode()
def run_batch(model, attns, pools, configs, tokens, seq_len, log_every):
    """tokens [B, seq_len] int64 (cuda). Returns {metric: [B, seq_len] fp32 cpu}."""
    B = tokens.size(0)
    nblk = seq_len // BLOCK
    block_tables = torch.arange(B * nblk, dtype=torch.int32).view(B, nblk)
    others = [c for c in configs if c != "bf16"]
    gpu = {f"{m}_{c}": torch.zeros(B, seq_len, dtype=torch.float32) for c in others for m in ("kl", "top1")}
    gpu.update({f"nll_{c}": torch.zeros(B, seq_len, dtype=torch.float32) for c in configs})
    rows = torch.arange(B)
    t0 = time.time()
    for t in range(seq_len):
        positions = torch.full((B,), t, dtype=torch.int64)
        slot_mapping = block_tables[:, t // BLOCK] * BLOCK + t % BLOCK
        context_lens = torch.full((B,), t + 1, dtype=torch.int32)
        logp = {}
        for c in configs:
            mount(attns, c.removesuffix("_repeat"), *pools[c])
            set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
            logits = model.compute_logits(model(tokens[:, t], positions))
            reset_context()
            logp[c] = torch.log_softmax(logits.float(), dim=-1)
        if t + 1 < seq_len:
            nxt = tokens[:, t + 1]
            for c in configs:
                gpu[f"nll_{c}"][:, t] = -logp[c][rows, nxt]
        p = logp["bf16"]
        top1_ref = p.argmax(dim=-1)
        for c in others:
            gpu[f"kl_{c}"][:, t] = (p.exp() * (p - logp[c])).sum(dim=-1)
            gpu[f"top1_{c}"][:, t] = (logp[c].argmax(dim=-1) == top1_ref).float()
        if (t + 1) % log_every == 0 or t + 1 == seq_len:
            dt = time.time() - t0
            msg = " ".join(f"{c}: kl={gpu[f'kl_{c}'][:, :t + 1].mean():.3e} "
                           f"top1={gpu[f'top1_{c}'][:, :t + 1].mean():.4f}" for c in others)
            print(f"  t={t + 1}/{seq_len} {dt / (t + 1) * 1e3:.0f} ms/step | {msg}", flush=True)
    return {k: v.cpu() for k, v in gpu.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--refs", default="benchmarks/kv_kl/refs")
    ap.add_argument("--out", default="benchmarks/results/kv_kl")
    ap.add_argument("--configs", default="bf16,fp8,fp4", help="comma list; bf16 first; add bf16_repeat to check determinism")
    ap.add_argument("--seq-len", type=int, default=16384)
    ap.add_argument("--batch", type=int, default=4, help="reference sequences per decode batch")
    ap.add_argument("--limit", type=int, default=0, help="only the first N refs (smoke test)")
    ap.add_argument("--names", default="", help="comma list of ref names to run (applied before --shard)")
    ap.add_argument("--shard", default="0/1", help="k/n: run refs k, k+n, k+2n, ... so n jobs split the refs "
                                                   "independently; each writes per_token_shard{k}of{n}.npz")
    ap.add_argument("--log-every", type=int, default=512)
    args = ap.parse_args()
    configs = args.configs.split(",")
    assert configs[0] == "bf16" and args.seq_len % BLOCK == 0
    if os.environ.get("NVFP4_SPLIT_K") != "1":
        print("WARNING: NVFP4_SPLIT_K != 1 -> the split-K decode GEMM is non-deterministic and adds noise to KL")

    refs = load_refs(args.refs, args.seq_len)
    if args.names:
        keep = args.names.split(",")
        refs = [r for r in refs if r["name"] in keep]
        assert len(refs) == len(keep), f"unknown ref name in {keep}"
    shard, num_shards = map(int, args.shard.split("/"))
    refs = refs[shard::num_shards]
    if args.limit:
        refs = refs[:args.limit]
    print(f"{len(refs)} refs x {args.seq_len} tokens, configs={configs}, batch={args.batch}")

    # free port: several shards can share a node (MIG slices), so a fixed port collides (EADDRINUSE)
    with socket.socket() as sock:
        sock.bind(("localhost", 0))
        port = sock.getsockname()[1]
    dist.init_process_group("nccl", f"tcp://localhost:{port}", world_size=1, rank=0)
    hf_config = AutoConfig.from_pretrained(args.model)
    torch.set_default_dtype(hf_config.dtype)
    torch.set_default_device("cuda")
    qc = getattr(hf_config, "quantization_config", None)
    try:
        group_size = int(qc["config_groups"]["group_0"]["weights"]["group_size"])
    except Exception:
        group_size = 16
    # NVFP4 weights exactly as bench_fp4_4090.py (weight_quant="nvfp4", weight_scale_fp8=True)
    set_weight_quant(True, group_size, True)
    model = Qwen3ForCausalLM(hf_config)
    model.nvfp4_group_size, model.nvfp4_scale_fp8 = group_size, True
    set_weight_quant(False)
    load_model(model, args.model)
    attns = [m for m in model.modules() if isinstance(m, Attention)]

    L = hf_config.num_hidden_layers
    kvh = hf_config.num_key_value_heads
    hd = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
    B = min(args.batch, len(refs))
    nb = B * (args.seq_len // BLOCK)
    pools = {c: make_pool(c.removesuffix("_repeat"), L, nb, kvh, hd, hf_config.dtype) for c in configs}
    G = 1 << 30
    print(f"weights+pools allocated {torch.cuda.memory_allocated() / G:.1f}G of "
          f"{torch.cuda.get_device_properties(0).total_memory / G:.1f}G on {torch.cuda.get_device_name(0)}")

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"per_token_shard{shard}of{num_shards}.npz")
    results = {}
    for i in range(0, len(refs), B):
        chunk = refs[i:i + B]
        print(f"batch {i // B}: {[r['name'] for r in chunk]}", flush=True)
        # pools are not cleared between batches: every slot < t is rewritten before it is read, and the
        # stale entries past t are finite (pools start zeroed), so the masked tail contributes exactly 0
        tokens = torch.tensor([r["token_ids"] for r in chunk], dtype=torch.int64)
        res = run_batch(model, attns, pools, configs, tokens, args.seq_len, args.log_every)
        for k, v in res.items():
            results.setdefault(k, []).append(v.numpy())
        # write after every batch so a killed job keeps what finished
        names = [r["name"] for r in refs[:i + len(chunk)]]
        domains = [r["domain"] for r in refs[:i + len(chunk)]]
        np.savez(out_path, names=np.array(names), domains=np.array(domains),
                 configs=np.array(configs), **{k: np.concatenate(v) for k, v in results.items()})
    print("done ->", out_path)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
