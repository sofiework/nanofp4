#!/usr/bin/env python3
"""ncu_e2e_4090 report -> per-projection averages over the 64 layers, prefill chunk and decode step separately.
Per layer the launch order is qkv GEMM, attention (+ merge in decode), o GEMM, gate_up GEMM, down GEMM."""
import csv, subprocess, sys, statistics
NCU = "/usr/local/cuda-12.4/bin/ncu"
M = {"dur": "gpu__time_duration.sum", "sm": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
     "dram": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "gbs": "dram__bytes.sum.per_second",
     "tc": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
     "bc_ld": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
     "bc_st": "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"}
LAYERS = 64
SC = {"msecond": 1e3, "usecond": 1, "nsecond": 1e-3, "Tbyte/second": 1e3, "Gbyte/second": 1, "Mbyte/second": 1e-3}
r = list(csv.reader(subprocess.run([NCU, "-i", sys.argv[1], "--page", "raw", "--csv"], capture_output=True, text=True).stdout.splitlines()))
h, u = r[0], r[1]
rows = []
for v in r[2:]:
    d = dict(zip(h, v))
    x = {k: float(d[m].replace(",", "")) * SC.get(u[h.index(m)], 1) if m in d else float("nan") for k, m in M.items()}
    x["name"], x["grid"] = d["Kernel Name"], d["Grid Size"]
    rows.append(x)
# split into the two steps by grid: prefill GEMMs tile M (grid x > 1), decode GEMMs have grid x == 1;
# prefill attention has grid z == 1, decode attention grid z == splits (+ its merge kernel)
grid = lambda x: [int(g) for g in x["grid"].strip("()").split(",")]
seq_prefill, seq_decode = [], []
for x in rows:
    if "gemv" in x["name"]:
        prefill = False
    elif "gemm" in x["name"]:
        prefill = grid(x)[0] > 1
    elif "merge" in x["name"]:
        prefill = False
    else:
        prefill = grid(x)[2] == 1
    (seq_prefill if prefill else seq_decode).append(x)


def label(seq, order):
    out = {k: [] for k in order}
    i = 0
    while i < len(seq):
        for k in order:
            out[k].append(seq[i]); i += 1
    return out
pre = label(seq_prefill, ["qkv", "attn", "o", "gate_up", "down"])
dec = label(seq_decode, ["qkv", "attn", "attn merge", "o", "gate_up", "down"])
for name, grp in (("prefill (last chunk)", pre), ("decode", dec)):
    if not next(iter(grp.values())):
        continue
    print(f"\n## {name}: {len(next(iter(grp.values())))} layers")
    print("| kernel | grid | duration (us) | SM thru % | DRAM thru % | DRAM GB/s | tensor pipe % | smem bank conflicts ld / st | x64 layers (ms) |")
    print("|---|---|---|---|---|---|---|---|---|")
    tot = 0
    for k, xs in grp.items():
        mean = lambda f: statistics.mean(x[f] for x in xs)
        tot += mean("dur") * LAYERS
        print(f"| {k} | {xs[0]['grid']} | {mean('dur'):.1f} | {mean('sm'):.1f} | {mean('dram'):.1f} | {mean('gbs'):.0f} | "
              f"{mean('tc'):.1f} | {mean('bc_ld'):.0f} / {mean('bc_st'):.0f} | {mean('dur') * LAYERS / 1e3:.2f} |")
    print(f"| **sum** | | | | | | | **{tot / 1e3:.2f}** |")
