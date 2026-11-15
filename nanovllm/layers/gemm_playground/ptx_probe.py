import importlib, os, re, sys, torch
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import ablation_decode as abl
from bench_ablation import quantize, K_IN, N_OUT, GROUP
torch.manual_seed(0); dev="cuda"
w=torch.randn(N_OUT,K_IN,device=dev,dtype=torch.bfloat16)*0.05
packed,scale=quantize(w); del w
g=torch.ones(N_OUT,device=dev,dtype=torch.float32)
x=torch.randn(2048,K_IN,device=dev,dtype=torch.float16)
for m in ("arith","lut"): abl.nvfp4_linear(x,packed,scale,g,None,GROUP,decode=m)
ks={}
for key,k in abl._abl_gemm_kernel.device_caches[0][0].items():
    cs=re.findall(r"\('constexpr', ([^)]*)\)",str(key))[-7:]
    if len(cs)==7 and cs[1]=="128": ks["lut" if cs[-1]=="True" else "arith"]=k
PAT=["cp.async.cg","cp.async.ca","cp.async.commit","cp.async.wait","ldmatrix","ld.shared","st.shared",
     "ld.global.nc","ld.global","mma.sync","bar.sync","shf.l","lop3","prmt","selp","fma.rn.f16","mul.f16"]
for m,k in sorted(ks.items()):
    p=k.asm["ptx"]
    print(f"\n== {m}  regs={k.n_regs} spills={k.n_spills} smem={k.metadata.shared}B ==")
    for q in PAT: print(f"   {q:16s} {len(re.findall(re.escape(q),p)):5d}")
