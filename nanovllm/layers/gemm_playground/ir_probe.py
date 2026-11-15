"""Where does the shared memory in the LUT arm come from? Count the smem ops Triton emits."""
import importlib, os, re, sys, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ablation_decode as abl
from bench_ablation import quantize, K_IN, N_OUT, GROUP

dev = "cuda"; torch.manual_seed(0)
w = torch.randn(N_OUT, K_IN, device=dev, dtype=torch.bfloat16) * 0.05
packed, scale = quantize(w); del w
g = torch.ones(N_OUT, device=dev, dtype=torch.float32)
x = torch.randn(2048, K_IN, device=dev, dtype=torch.float16)   # prefill tile 128x128x64

ks = {}
for mode in ("arith", "lut"):
    abl.nvfp4_linear(x, packed, scale, g, None, GROUP, decode=mode)
    for key, k in abl._abl_gemm_kernel.device_caches[0][0].items():
        if "'constexpr', 128" in str(key) and f"'constexpr', {mode == 'lut'}" in str(key).split("constexpr")[-1]:
            pass
    # take the two 128-tile entries and tell them apart by the final constexpr
for key, k in abl._abl_gemm_kernel.device_caches[0][0].items():
    cs = re.findall(r"\('constexpr', ([^)]*)\)", str(key))[-7:]
    if len(cs) != 7 or cs[1] != "128":
        continue
    ks["lut" if cs[-1] == "True" else "arith"] = k

for mode, k in sorted(ks.items()):
    ttgir = k.asm["ttgir"]
    ptx = k.asm["ptx"]
    print(f"\n==== {mode}  (regs={k.n_regs} spills={k.n_spills} smem={k.metadata.shared}) ====")
    for op in ("ttg.local_alloc", "ttg.local_load", "ttg.local_store", "ttg.convert_layout",
               "ttg.memdesc_", "tt.load", "tt.dot"):
        print(f"  {op:22s} {len(re.findall(re.escape(op), ttgir)):5d}")
    for inst in ("ld.shared", "st.shared", "ldmatrix", "ld.global"):
        print(f"  PTX {inst:18s} {len(re.findall(re.escape(inst), ptx)):5d}")
    open(os.path.join(HERE, f"ttgir_{mode}.mlir"), "w").write(ttgir)
