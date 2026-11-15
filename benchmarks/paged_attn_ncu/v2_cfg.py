"""opt_paged.md v2 sweep knobs for nanovllm/layers/paged_attn_triton.py, applied without editing it.

  BN        -> the module global paged_attn_triton.BN (paged_attn() reads it at call time)
  num_warps -> paged_attn_triton.paged_attn_kernel swapped for a proxy that overrides the launch kwarg
  BM        -> rows = BM // group passed to paged_attn() (prefill only; decode is one row, BM 8 -> 16)
"""
from nanovllm.layers import paged_attn_triton as PT

_KERNEL = PT.paged_attn_kernel
CFG = dict(BN=PT.BN, warps=4, rows=None)     # rows None = keep the caller's (engine: context.attn_rows)


class _KernelProxy:
    def __getitem__(self, grid):
        launch = _KERNEL[grid]
        return lambda *a, **kw: launch(*a, **{**kw, "num_warps": CFG["warps"]})


_ORIG_PAGED_ATTN = PT.paged_attn


def _paged_attn(*a, rows=1, **kw):
    if CFG["rows"] is not None and rows > 1:     # rows > 1 only on prefill; decode stays rows=1
        rows = CFG["rows"]
    return _ORIG_PAGED_ATTN(*a, rows=rows, **kw)


def install():
    PT.paged_attn_kernel = _KernelProxy()
    PT.paged_attn = _paged_attn


def set_cfg(BN=None, warps=None, rows="keep"):
    if BN is not None:
        CFG["BN"] = PT.BN = BN
    if warps is not None:
        CFG["warps"] = warps
    if rows != "keep":
        CFG["rows"] = rows


def tag():
    return f"BN{CFG['BN']}_w{CFG['warps']}" + (f"_rows{CFG['rows']}" if CFG["rows"] else "")
