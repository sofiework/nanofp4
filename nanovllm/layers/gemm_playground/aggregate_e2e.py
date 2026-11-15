#!/usr/bin/env python3
"""Fold the per-(mode, round) E2E jsons into one paired table."""
import glob, json, os, statistics, sys

root = sys.argv[1] if len(sys.argv) > 1 else "."
runs = {}
for f in sorted(glob.glob(os.path.join(root, "e2e_*_r*.json"))):
    d = json.load(open(f))
    for r in d["rows"]:
        runs.setdefault((r["mode"], r["pid"]), []).append(r)

meta = json.load(open(sorted(glob.glob(os.path.join(root, "e2e_*_r*.json")))[0]))["meta"]
print(f"{meta['gpu']} ({meta['cap']})  {meta['model']}  max_tokens={meta['max_tokens']}  "
      f"cuda_graphs={meta['cuda_graphs']}  bs=1, no spec\n")

pids = sorted({p for _, p in runs}, key=lambda p: ["code", "qa", "math", "story"].index(p))
best = lambda m, p, k: min(r[k] for r in runs[(m, p)])
med = lambda m, p, k: statistics.median([r[k] for r in runs[(m, p)]])

print(f"{'prompt':>7s} {'n':>2s} | {'TTFT ms arith':>13s} {'lut':>9s} {'ratio':>7s} "
      f"| {'ITL p50 arith':>13s} {'lut':>9s} {'ratio':>7s} | {'ITL p99 arith':>13s} {'lut':>9s} "
      f"| {'tok/s arith':>11s} {'lut':>9s} {'ratio':>7s} | same text")
print("-" * 142)
agg = {m: {k: [] for k in ("ttft_ms", "itl_p50_ms", "itl_p99_ms", "decode_tok_s")} for m in ("arith", "lut")}
for p in pids:
    if ("arith", p) not in runs or ("lut", p) not in runs:
        continue
    n = len(runs[("arith", p)])
    shas = {r["text_sha"] for m in ("arith", "lut") for r in runs[(m, p)]}
    same = "yes" if len(shas) == 1 else f"NO {sorted(shas)}"
    ta, tl = best("arith", p, "ttft_ms"), best("lut", p, "ttft_ms")
    ia, il = med("arith", p, "itl_p50_ms"), med("lut", p, "itl_p50_ms")
    qa, ql = med("arith", p, "itl_p99_ms"), med("lut", p, "itl_p99_ms")
    sa, sl = med("arith", p, "decode_tok_s"), med("lut", p, "decode_tok_s")
    for m, vals in (("arith", (ta, ia, qa, sa)), ("lut", (tl, il, ql, sl))):
        for k, v in zip(("ttft_ms", "itl_p50_ms", "itl_p99_ms", "decode_tok_s"), vals):
            agg[m][k].append(v)
    print(f"{p:>7s} {n:2d} | {ta:13.2f} {tl:9.2f} {tl/ta:6.2f}x | {ia:13.3f} {il:9.3f} {il/ia:6.2f}x "
          f"| {qa:13.3f} {ql:9.3f} | {sa:11.2f} {sl:9.2f} {sl/sa:6.2f}x | {same}")

print("-" * 142)
m_ = lambda m, k: statistics.mean(agg[m][k])
print(f"{'MEAN':>7s}    | {m_('arith','ttft_ms'):13.2f} {m_('lut','ttft_ms'):9.2f} "
      f"{m_('lut','ttft_ms')/m_('arith','ttft_ms'):6.2f}x | "
      f"{m_('arith','itl_p50_ms'):13.3f} {m_('lut','itl_p50_ms'):9.3f} "
      f"{m_('lut','itl_p50_ms')/m_('arith','itl_p50_ms'):6.2f}x | "
      f"{m_('arith','itl_p99_ms'):13.3f} {m_('lut','itl_p99_ms'):9.3f} | "
      f"{m_('arith','decode_tok_s'):11.2f} {m_('lut','decode_tok_s'):9.2f} "
      f"{m_('lut','decode_tok_s')/m_('arith','decode_tok_s'):6.2f}x |")
print("\nTTFT = best of rounds (prefill is a single shot, so the min is the undisturbed one);")
print("ITL and tok/s = median across rounds. ratio < 1.00 means the LUT arm is faster.")
