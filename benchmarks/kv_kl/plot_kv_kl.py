"""Summary table + KL-by-position plot from bench_kv_kl.py's per_token_shard*.npz, all shards merged
(spec: kv_quant_kl_plan.md).

  summary.md          : mean / median / p99 / max KL and top-1 agreement, columns bf16 vs FP8, bf16 vs NVFP4
                        (+ per-domain mean KL, and the bf16_repeat determinism check if it was run)
  kl_by_position.png  : 1K-token buckets, mean KL (log y), one line per config, error bars = std across
                        the reference sequences of the per-sequence bucket means
The last position has no next reference token, so it is kept for KL / top-1 (both only need P and Q).

Run: python benchmarks/kv_kl/plot_kv_kl.py --out benchmarks/results/kv_kl
"""
import os, glob, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABEL = {"fp8": "FP8", "fp4": "NVFP4", "bf16_repeat": "bf16 (repeat)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="benchmarks/results/kv_kl")
    ap.add_argument("--bucket", type=int, default=1024)
    args = ap.parse_args()
    shards = [np.load(p) for p in sorted(glob.glob(os.path.join(args.out, "per_token_shard*.npz")))]
    assert shards, f"no per_token_shard*.npz in {args.out}"
    assert all(list(z["configs"]) == list(shards[0]["configs"]) for z in shards), "shards ran different configs"
    d = {k: np.concatenate([z[k] for z in shards]) for k in shards[0].files if k != "configs"}
    d["configs"] = shards[0]["configs"]
    configs = [c for c in d["configs"] if c != "bf16"]
    quant = [c for c in configs if c != "bf16_repeat"]
    names, domains = list(d["names"]), list(d["domains"])
    N, S = d[f"kl_{quant[0]}"].shape

    rows = [("mean KL", lambda kl, t1: f"{kl.mean():.3e}"),
            ("median KL", lambda kl, t1: f"{np.median(kl):.3e}"),
            ("p99 KL", lambda kl, t1: f"{np.percentile(kl, 99):.3e}"),
            ("max KL", lambda kl, t1: f"{kl.max():.3e}"),
            ("top-1 agreement", lambda kl, t1: f"{100 * t1.mean():.2f}%")]
    lines = [f"# KV cache quantization: KL vs bf16 KV", "",
             f"{N} sequences x {S} tokens = {N * S} positions per config; Qwen3-32B NVFP4 weights, teacher-forced decode.", "",
             "| metric | " + " | ".join(f"bf16 vs {LABEL[c]}" for c in quant) + " |",
             "|---|" + "---|" * len(quant)]
    for label, f in rows:
        lines.append(f"| {label} | " + " | ".join(f(d[f"kl_{c}"], d[f"top1_{c}"]) for c in quant) + " |")

    lines += ["", "Mean KL per domain:", "",
              "| domain | n | " + " | ".join(LABEL[c] for c in quant) + " |", "|---|---|" + "---|" * len(quant)]
    for dom in dict.fromkeys(domains):
        idx = [i for i, x in enumerate(domains) if x == dom]
        lines.append(f"| {dom} | {len(idx)} | " + " | ".join(f"{d[f'kl_{c}'][idx].mean():.3e}" for c in quant) + " |")

    lines += ["", "Mean NLL of the next reference token (nats; last position excluded):", "",
              "| " + " | ".join(["bf16"] + [LABEL[c] for c in configs]) + " |", "|" + "---|" * (1 + len(configs)),
              "| " + " | ".join(f"{d[f'nll_{c}'][:, :-1].mean():.4f}" for c in ["bf16"] + configs) + " |"]
    if "bf16_repeat" in configs:
        kl = d["kl_bf16_repeat"]
        lines += ["", f"Determinism check: KL(bf16 || bf16 repeat) max = {kl.max():.3e}, "
                      f"top-1 agreement = {100 * d['top1_bf16_repeat'].mean():.2f}% (must be 0 / 100%)."]
    lines += ["", "Per sequence (mean KL):", "", "| sequence | domain | " + " | ".join(LABEL[c] for c in quant) + " |",
              "|---|---|" + "---|" * len(quant)]
    for i, (n, dom) in enumerate(zip(names, domains)):
        lines.append(f"| {n} | {dom} | " + " | ".join(f"{d[f'kl_{c}'][i].mean():.3e}" for c in quant) + " |")

    nb = S // args.bucket
    x = (np.arange(nb) + 0.5) * args.bucket / 1024
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c, color in zip(quant, ["#2a78d6", "#d95f02"]):
        per_seq = d[f"kl_{c}"][:, :nb * args.bucket].reshape(N, nb, args.bucket).mean(axis=2)   # [N, nb]
        mean, std = per_seq.mean(axis=0), per_seq.std(axis=0)
        # log axis: a whisker can't go below 0, so the lower one is clipped at 1% of the mean when std >= mean
        lower = np.minimum(std, 0.99 * mean)
        ax.errorbar(x, mean, yerr=[lower, std], marker="o", ms=4, capsize=3, color=color, label=f"bf16 vs {LABEL[c]}")
    ax.set_yscale("log")
    ax.set_xticks(np.arange(0, nb + 1, 2))
    ax.set_xlabel("position (K tokens, 1K buckets)")
    ax.set_ylabel("mean KL(P_bf16 || Q) [nats]")
    ax.set_title(f"KV quantization KL by position (Qwen3-32B NVFP4, {N} seqs, error bar = std across seqs)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "kl_by_position.png"), dpi=150)

    lines += ["", "![KL by position](kl_by_position.png)", "",
              "Error bars: std across sequences of the per-sequence 1K-bucket mean; the lower whisker is clipped at "
              "1% of the mean where std >= mean (log axis)."]
    open(os.path.join(args.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
