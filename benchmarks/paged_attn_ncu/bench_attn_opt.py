#!/usr/bin/env python3
"""attn_qsmem_opt.cu register-trim variants (fp4_attn_q_<tag>) vs current attn.cu prefill (fp4_attn, rows 2), synthetic
fp4 KV, Qwen3-32B shapes. Checks each variant vs a torch reference (small causal cases) and vs old at prefill 2048,
then times prefill 2048 (cuda events). --ncu TAG: one launch of that variant inside cudaProfilerStart/Stop."""
import sys, importlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import fp4_attn
# case() / reference() from bench_attn_qsmem.py (its definitions only, not its main part)
_src = (Path(__file__).parent / "bench_attn_qsmem.py").read_text()
exec(_src[_src.index("torch.manual_seed"):_src.index("new = lambda")].replace("import fp4_attn, fp4_attn_qsmem", ""))
TAGS = ["base", "all", "no_m", "no_l", "no_scal", "no_bn32", "m", "l", "scal", "bn32"]
mods = {t: importlib.import_module(f"fp4_attn_q_{t}") for t in TAGS if (Path(__file__).parent / f"fp4_attn_q_{t}.so").exists()}
call = lambda m, a: m.paged_attn_prefill(a[0], a[1], a[2], a[3], a[4], a[5], D ** -0.5, a[6], a[7])
old = lambda a: fp4_attn.paged_attn(a[0], a[1], a[2], a[3], a[4], a[5], D ** -0.5, a[6], a[7], 2, 1)

if "--ncu" in sys.argv:
    m = mods[sys.argv[sys.argv.index("--ncu") + 1]]
    a = case(2048, 2048)
    call(m, a); torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart(); call(m, a); torch.cuda.synchronize(); torch.cuda.cudart().cudaProfilerStop()
    sys.exit()

small = [case(300, 300), case(40, 700)]
refs = [reference(a[0], a[1], a[2], a[3], a[5], a[6], a[7]) for a in small]
big = case(2048, 2048)
o_old = old(big)


def bench(f, iters=50):
    for _ in range(5): f()
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters): f()
    en.record(); torch.cuda.synchronize()
    return st.elapsed_time(en) / iters * 1e3


flops = 4 * 64 * D * 2048 * 2049 / 2
print(f"{'variant':10s} {'err300':>8s} {'err40x700':>9s} {'vs_old':>7s} {'us':>8s} {'TFLOPS':>7s}")
print(f"{'old':10s} {'':>8s} {'':>9s} {'':>7s} {bench(lambda: old(big)):8.1f} {flops / bench(lambda: old(big)) / 1e6:7.1f}")
for t, m in mods.items():
    errs = [(call(m, a).float() - r).abs().max().item() for a, r in zip(small, refs)]
    d = (call(m, big).float() - o_old.float()).abs().max().item()
    us = bench(lambda: call(m, big))
    print(f"{t:10s} {errs[0]:8.4f} {errs[1]:9.4f} {d:7.4f} {us:8.1f} {flops / us / 1e6:7.1f}", flush=True)
