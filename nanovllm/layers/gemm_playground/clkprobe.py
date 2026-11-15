"""Is %clock cheap enough to timestamp phases? %globaltimer is a serializing ~100-cycle read;
%clock (SR_CLOCKLO) is a few cycles. It is per-SM, which is fine: we only ever diff stamps
within one CTA, and a CTA lives on one SM."""
import os, sys, torch, triton, triton.language as tl
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


@triton.jit
def clk(z):
    return tl.inline_asm_elementwise("mov.u32 $0, %clock;", "=r,r", [z],
                                     dtype=tl.int32, is_pure=False, pack=1)


@triton.jit
def _probe(X, OUT, N: tl.constexpr):
    z = tl.zeros((1,), tl.int32)
    t0 = clk(z)
    acc = tl.sum(tl.load(X + tl.arange(0, N)))
    t1 = clk(z)
    i = tl.arange(0, 1)
    tl.store(OUT + i, t0)
    tl.store(OUT + 1 + i, t1 + acc.to(tl.int32) * 0)


x = torch.randn(256, device="cuda")
out = torch.zeros(2, device="cuda", dtype=torch.int32)
k = _probe[(1,)](x, out, N=256)
torch.cuda.synchronize()
a, b = out.tolist()
print("clock stamps:", a, b, "delta", (b - a) & 0xFFFFFFFF, "cycles   regs", k.n_regs)
print("PTX has clock:", "%clock" in k.asm["ptx"], " SASS CS2R/S2R:",
      sum(k.asm["sass"].count(s) for s in ("CS2R", "S2R")) if "sass" in k.asm else "n/a")
