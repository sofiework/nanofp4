#!/usr/bin/env python3
"""nvfp4_transfer_arrows.svg -- arrows between memory layers, endpoints = wall time.

LUT panel: start/end are measured. %clock (SR_CLOCKLO, ~2-cycle read) stamped at each phase
boundary; instrumented kernel 2.050 ms vs uninstrumented 2.047 ms = 1.00x, so the stamps are
free and the times are real. Cross-check: 2495 ns/iteration measured against 2899 ns/iteration
derived from ncu (2090 us / 721 iterations per SM at 1 CTA/SM).

arith panel: endpoints are NOT resolvable. Its loads are issued by cp.async three iterations
ahead, so phases overlap by construction; stamping the boundaries serialises them and inflates
the kernel 3.45x (10.234 ms vs 2.968 ms). Durations shown are ncu PC-sampled fractions of the
uninstrumented kernel; horizontal position is program order, not wall clock.
"""
import json, os, html

D = os.path.dirname(os.path.abspath(__file__))
TL = json.load(open(os.path.join(D, "timeline_l40s.json")))["arms"]
PH = json.load(open(os.path.join(D, "phases_m2048.json")))

ITER_NS_ARITH = 2960e3 / 721.1          # ncu kernel / iterations per SM
LANES = [("DRAM", "#eef1f5"), ("L2", "#e7ebf0"), ("L1 / TEX", "#eef1f5"),
         ("SMEM", "#e7ebf0"), ("REGISTERS", "#eef1f5"), ("TENSOR CORE", "#e7ebf0")]
iDRAM, iL2, iL1, iSMEM, iREG, iTC = range(6)

C = dict(x="#2f6fb3", w="#b9690b", s="#0f7a5f", lut="#7b4bab", dec="#4b4f58",
         bad="#c0392b", good="#1b7a46", ink="#15171c", sub="#6b7280", edge="#ccd2da")

PAD, LAB, LANE_H = 28, 168, 62
PLOT = 1420
W = PAD + LAB + PLOT + 150
PANEL_H = LANE_H * len(LANES)
PA, PB = 158, 158 + PANEL_H + 150
H = PB + PANEL_H + 108
TMAX = 4200.0

o = []; a = o.append; esc = html.escape
sx = lambda ns: PAD + LAB + (ns / TMAX) * PLOT


def rect(x, y, w, h, f, s="none", rx=4, sw=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    a(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w,0.5):.1f}" height="{h:.1f}" rx="{rx}" '
      f'fill="{f}" stroke="{s}" stroke-width="{sw}"{d}/>')


def txt(x, y, t, sz=11, f=C["ink"], an="start", wt="400", mono=False):
    fam = ("ui-monospace,SFMono-Regular,Menlo,monospace" if mono
           else "Inter,-apple-system,Segoe UI,Helvetica,Arial,sans-serif")
    a(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{sz}" fill="{f}" '
      f'text-anchor="{an}" font-weight="{wt}">{esc(str(t))}</text>')


def arrow(x0, x1, y0, y1, col, label, sub=None, dash=None, lift=0):
    """Transfer arrow: horizontal span = [start, end] wall time, vertical = memory edge."""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    a(f'<path d="M {x0:.1f} {y0:.1f} L {x1:.1f} {y0:.1f} L {x1:.1f} {y1:.1f}" fill="none" '
      f'stroke="{col}" stroke-width="2.6" marker-end="url(#h-{col[1:]})" stroke-linejoin="round"{d}/>')
    a(f'<circle cx="{x0:.1f}" cy="{y0:.1f}" r="3.4" fill="{col}"/>')
    rect(x0, y0 - 4, x1 - x0, 8, col + "33", "none", rx=4)
    txt((x0 + x1) / 2, y0 - 11 - lift, label, 10.6, col, an="middle", wt="700", mono=True)
    if sub:
        txt((x0 + x1) / 2, y0 + 17 + lift, sub, 9.8, C["sub"], an="middle")


a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
a('<defs>')
for col in set(C[k] for k in ("x", "w", "s", "lut", "dec", "bad", "good")):
    a(f'<marker id="h-{col[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" '
      f'markerHeight="6.5" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="{col}"/></marker>')
a('<pattern id="hz" width="8" height="8" patternTransform="rotate(45)" patternUnits="userSpaceOnUse">'
  '<line x1="0" y1="0" x2="0" y2="8" stroke="#c0392b" stroke-width="2" opacity="0.28"/></pattern>')
a('</defs>')
rect(0, 0, W, H, "#ffffff", rx=0)

txt(PAD, 42, "NVFP4 weight + scale → tensor core: transfers on a wall clock", 22, C["ink"], wt="700")
txt(PAD, 66, "L40S sm_89 · M=2048 · tile 128×128×64 · one K-loop iteration · x = nanoseconds", 12.5, C["sub"])
txt(PAD, 86, "Arrow span = [start, end]. Source: %clock (SR_CLOCKLO) stamped per phase boundary.", 12.5, C["sub"])


def lanes(y0):
    for i, (nm, bg) in enumerate(LANES):
        ly = y0 + i * LANE_H
        rect(PAD + LAB, ly, PLOT, LANE_H, bg, C["edge"], rx=0, sw=0.7)
        txt(PAD + LAB - 12, ly + LANE_H / 2 + 4, nm, 12, C["ink"], an="end", wt="700")
    t = 0
    while t <= TMAX:
        gx = sx(t)
        a(f'<line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y0+PANEL_H}" stroke="{C["edge"]}" '
          f'stroke-width="0.7" stroke-dasharray="2 4"/>')
        txt(gx, y0 + PANEL_H + 16, f"{t:g}", 9.6, C["sub"], an="middle", mono=True)
        t += 500
    txt(PAD + LAB + PLOT / 2, y0 + PANEL_H + 32, "ns", 10, C["sub"], an="middle")


def mid(y0, i):
    return y0 + i * LANE_H + LANE_H / 2


# ---------------- LUT: measured endpoints ----------------
txt(PAD, PA - 42, "LUT decode — endpoints measured", 15, C["lut"], wt="700")
txt(PAD, PA - 23, "instrumented 2.050 ms vs uninstrumented 2.047 ms = 1.00× — the stamps are free, "
    "because this arm has no software pipeline left to disturb", 11.5, C["sub"])
lanes(PA)
L = TL["lut"]["starts_ns"]
arrow(sx(L[0]), sx(L[1]), mid(PA, iDRAM), mid(PA, iSMEM), C["x"], "x tile  246 ns", "16 KB  cp.async")
arrow(sx(L[1]), sx(L[2]), mid(PA, iDRAM), mid(PA, iREG), C["w"], "packed weight  311 ns", "4 KB  LDG, blocking", lift=20)
arrow(sx(L[2]), sx(L[3]), mid(PA, iL1), mid(PA, iREG), C["lut"], "LUT gather  779 ns", "32 B table, 8192 reads")
arrow(sx(L[3]), sx(L[4]), mid(PA, iDRAM), mid(PA, iREG), C["s"], "per-group scale  324 ns", "512 B  LDG", lift=20)
arrow(sx(L[4]), sx(L[5]), mid(PA, iREG), mid(PA, iTC), C["good"], "mma.sync  836 ns", None)
a(f'<line x1="{sx(L[5]):.1f}" y1="{PA-6}" x2="{sx(L[5]):.1f}" y2="{PA+PANEL_H+4}" '
  f'stroke="{C["ink"]}" stroke-width="1.6"/>')
txt(sx(L[5]) + 8, PA + 14, "iteration = 2495 ns", 11, C["ink"], wt="700", mono=True)

# ---------------- arith: endpoints not resolvable ----------------
txt(PAD, PB - 42, "arithmetic decode — endpoints NOT resolvable", 15, C["bad"], wt="700")
txt(PAD, PB - 23, "loads are issued by cp.async three iterations ahead, so phases overlap; stamping the "
    "boundaries serialises them and inflates the kernel 3.45×", 11.5, C["sub"])
lanes(PB)
f = PH["arith"]["phases"]
tot = PH["arith"]["duration_ns"]
dur = lambda k: f[k]["frac"] * ITER_NS_ARITH
cur = 0.0
rect(sx(0), mid(PB, iDRAM) - 16, PLOT, LANE_H * 3 + 20, "#ffffff",
     C["bad"], rx=6, dash="5 4")
a(f'<rect x="{sx(0):.1f}" y="{mid(PB,iDRAM)-16:.1f}" width="{PLOT}" '
  f'height="{LANE_H*3+20:.1f}" rx="6" fill="url(#hz)"/>')
txt(sx(40), mid(PB, iDRAM) + 4, "cp.async in flight for iterations k+1 … k+3", 11, C["bad"], wt="700")
txt(sx(40), mid(PB, iL2) + 4, "issued ~3 iterations earlier — no start/end", 10.3, C["bad"])
txt(sx(40), mid(PB, iL1) + 4, "inside this iteration", 10.3, C["bad"])
for k, col, lab in (("smem->reg (lds)", C["x"], "LDS"), ("smem->reg (ldmatrix)", C["x"], "LDSM")):
    if k in f:
        d = dur(k); rect(sx(cur), mid(PB, iSMEM) - 9, sx(cur + d) - sx(cur), 18, col + "cc", col)
        cur += d
txt(sx(cur) + 8, mid(PB, iSMEM) + 4, f"SMEM→REG {dur('smem->reg (lds)')+dur('smem->reg (ldmatrix)'):.0f} ns",
    10.4, C["x"], mono=True, wt="700")
cur = dur('smem->reg (lds)') + dur('smem->reg (ldmatrix)')
for k, col in (("decode ALU", C["dec"]), ("control / addressing", "#aab1bb")):
    d = dur(k); rect(sx(cur), mid(PB, iREG) - 11, sx(cur + d) - sx(cur), 22, col + "cc", col)
    if k == "decode ALU":
        txt(sx(cur + d / 2), mid(PB, iREG) + 4, f"decode ALU  {d:,.0f} ns", 10.6, "#ffffff",
            an="middle", wt="700", mono=True)
    cur += d
d = dur("tensor core (hmma)")
rect(sx(cur), mid(PB, iTC) - 10, sx(cur + d) - sx(cur), 20, C["good"] + "cc", C["good"])
txt(sx(cur) + 8, mid(PB, iTC) + 4, f"mma.sync {d:,.0f} ns", 10.4, C["good"], mono=True, wt="700")
a(f'<line x1="{sx(ITER_NS_ARITH):.1f}" y1="{PB-6}" x2="{sx(ITER_NS_ARITH):.1f}" y2="{PB+PANEL_H+4}" '
  f'stroke="{C["ink"]}" stroke-width="1.6"/>')
txt(sx(ITER_NS_ARITH) + 8, PB + 14, f"iteration = {ITER_NS_ARITH:,.0f} ns", 11, C["ink"], wt="700", mono=True)
txt(sx(ITER_NS_ARITH) + 8, PB + 30, "durations ncu PC-sampled", 9.8, C["sub"])
txt(sx(ITER_NS_ARITH) + 8, PB + 44, "positions = program order", 9.8, C["bad"])
a('</svg>')
p = os.path.join(D, "nvfp4_transfer_arrows.svg")
open(p, "w").write("\n".join(o))
print("wrote", p, f"{W}x{H}")
