#!/usr/bin/env python3
"""bench_e2e_4090.py --impl cuda with the nanovllm/layers/opt_loadreg stack as-is (gemm.cu -> fp4_gemm, attn.cu -> fp4_attn)."""
import importlib.util, sys
from pathlib import Path
REPO = Path("/root/nano-vllm")
BENCH = REPO / "benchmarks/paged_attn_ncu"
OPT = REPO / "nanovllm/layers/opt_loadreg"
sys.path.insert(0, str(BENCH))
import bench_e2e_4090                      # flash_attn stand-in before nanovllm loads
sys.path.insert(0, str(OPT))               # fp4_gemm / fp4_attn from opt_loadreg
spec = importlib.util.spec_from_file_location("cuda_reg_stack", OPT / "cuda_reg_stack.py")
stack = importlib.util.module_from_spec(spec); spec.loader.exec_module(stack)
assert Path(stack.fp4_gemm.__file__).parent == OPT and Path(stack.fp4_attn.__file__).parent == OPT
stack.gemv_ks = lambda N: "gemm.cu dispatch"


def install():   # stack.install(), skipping lazy modules whose getattr raises
    from nanovllm.layers import paged_attn_triton
    paged_attn_triton.paged_attn = stack.paged_attn
    stack.NG.nvfp4_linear = stack.linear
    for mod in list(sys.modules.values()):
        try:
            if mod is not None and getattr(mod, "nvfp4_linear", None) is stack._ORIG_LINEAR:
                mod.nvfp4_linear = stack.linear
        except Exception:
            pass


stack.install = install
sys.modules["cuda_reg_stack"] = stack
bench_e2e_4090.main()
