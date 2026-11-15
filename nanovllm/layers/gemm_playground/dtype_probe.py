import sys, os, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importlib
from bench_prefill3 import quantize, dequant, block_m_for, K_IN, N_OUT, GROUP
tri = importlib.import_module("triton_nosplitk")
cu  = importlib.import_module("nosplit_cu")
dev = "cuda"; torch.manual_seed(0)
w = torch.randn(N_OUT, K_IN, device=dev, dtype=torch.bfloat16) * 0.05
packed, scale = quantize(w, GROUP)
sf8 = scale.to(torch.float8_e4m3fn); g = torch.ones(N_OUT, device=dev, dtype=torch.float32)
wd = dequant(packed, sf8, g, GROUP)
M = 512
base = torch.randn(M, K_IN, device=dev, dtype=torch.float32)
for xdt in (torch.float16, torch.bfloat16):
    x = base.to(xdt)
    ref = x.float() @ wd.t()                      # reference uses the SAME rounded x
    yt = tri.nvfp4_linear(x, packed, sf8, g, None, GROUP).float()
    yc = torch.empty(M, N_OUT, device=dev, dtype=torch.float16)
    cu.nosplitk_gemm(x, packed, sf8.view(torch.uint8), g, yc, block_m_for(M), GROUP)
    e = lambda y: ((y - ref).abs().mean() / ref.abs().mean()).item()
    print(f"x={str(xdt):18s} triton={e(yt):.3e}  cuda_arith={e(yc.float()):.3e}")
