#!/usr/bin/env python3
"""nvfp4_weight_timeline.svg -- time-accurate, from ncu.

Bar widths are measured: time = (PC samples in the stage / total samples) x the kernel's
gpu__time_duration.sum, on an L40S at M=2048. Byte totals come from the same per-SASS table
(Instructions Executed x 32 lanes x Access Size) and identify each tensor by matching the tile
shapes. Stages are laid out in dataflow order; the kernel is pipelined, so x is cumulative
attributed time, not wall-clock concurrency.
"""
import json, os, html

D = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(D, "phases_m2048.json")))

# stage key -> (row, label, mnemonic, colour key, tensors carried)
ROWS = [("DRAM → SMEM", "LDGSTS"), ("DRAM → REG", "LDG"), ("SMEM → REG", "LDS / LDSM"),
        ("REG  (decode)", "ALU"), ("REG → SMEM", "STS"), ("REG → TENSOR CORE", "HMMA")]
STAGES = [  # (phase key in json, row index, colour, tensor annotation)
    ("global->smem (cp.async)", 0, "x",   None),
    ("cp.async wait",           0, "mut", None),
    ("global->reg (direct)",    1, "w",   None),
    ("smem->reg (lds)",         2, "x",   None),
    ("smem->reg (ldmatrix)",    2, "x",   None),
    ("decode ALU",              3, "alu",   None),
    ("control / addressing",    3, "mut", None),
    ("local (spill)",           3, "bad", None),
    ("reg->smem (layout fix)",  4, "bad", None),
    ("barrier",                 4, "mut", None),
    ("tensor core (hmma)",      5, "good", None),
]
C = dict(x="#2f6fb3", w="#b9690b", s="#0f7a5f", lut="#7b4bab", dec="#a85d0c", bad="#c0392b",
         good="#1b7a46", mut="#aab1bb", alu="#4b4f58", ink="#15171c", sub="#656d7a",
         la="#f6f7f9", lb="#edf0f3", edge="#d1d6dd")
TENSOR_C = {"x tile": C["x"], "packed weight": C["w"], "per-group scale": C["s"], "LUT gather": C["lut"]}

PAD, LAB, ROW_H = 26, 230, 52
PLOT_W = 1560
W = PAD + LAB + PLOT_W + 150
HEAD = 118
PANEL_H = ROW_H * len(ROWS)
PA, PB = HEAD + 56, HEAD + 56 + PANEL_H + 168
H = PB + PANEL_H + 110
TMAX = max(P[m]["duration_ns"] for m in P) / 1e3        # us

o = []
a = o.append
esc = html.escape
sx = lambda us: PAD + LAB + (us / TMAX) * PLOT_W


def rect(x, y, w, h, f, s="none", rx=3, sw=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    a(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w,0.6):.1f}" height="{h:.1f}" rx="{rx}" fill="{f}" '
      f'stroke="{s}" stroke-width="{sw}"{d}/>')


def txt(x, y, t, sz=11, f=C["ink"], an="start", wt="400", mono=False):
    fam = ("ui-monospace,SFMono-Regular,Menlo,monospace" if mono
           else "Inter,-apple-system,Segoe UI,Helvetica,Arial,sans-serif")
    a(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{sz}" fill="{f}" '
      f'text-anchor="{an}" font-weight="{wt}">{esc(str(t))}</text>')


a(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
rect(0, 0, W, H, "#ffffff")
txt(PAD, 40, "NVFP4 weight + per-group scale → tensor core", 22, C["ink"], wt="700")
txt(PAD, 64, "L40S sm_89 · M=2048 · tile 128×128×64 · bar width = ncu PC-sampled time · bytes = SASS × 32 lanes × access size",
    12, C["sub"])
lx = PAD
for name, col in TENSOR_C.items():
    rect(lx, 80, 11, 11, col, rx=2)
    txt(lx + 16, 90, name, 11, C["sub"])
    lx += 24 + len(name) * 6.4
for name, col in (("decode ALU", C["alu"]), ("addressing", C["mut"]),
                  ("layout fix / spill", C["bad"]), ("HMMA", C["good"])):
    rect(lx, 80, 11, 11, col, rx=2)
    txt(lx + 16, 90, name, 11, C["sub"])
    lx += 24 + len(name) * 6.4


def panel(y0, mode, title):
    d = P[mode]
    dur_us = d["duration_ns"] / 1e3
    txt(PAD, y0 - 22, title, 14, C["ink"], wt="700")
    txt(PAD + 250, y0 - 22, f"{dur_us:,.0f} µs", 14, C["ink"], wt="700", mono=True)
    for i, (rn, mn) in enumerate(ROWS):
        ry = y0 + i * ROW_H
        rect(PAD + LAB, ry, PLOT_W, ROW_H, C["la"] if i % 2 == 0 else C["lb"], C["edge"], rx=0, sw=0.7)
        txt(PAD + LAB - 12, ry + ROW_H / 2 - 1, rn, 11.5, C["ink"], an="end", wt="700")
        txt(PAD + LAB - 12, ry + ROW_H / 2 + 13, mn, 9.6, C["sub"], an="end", mono=True)
    # x grid
    step = 250
    t = 0
    while t <= TMAX:
        gx = sx(t)
        a(f'<line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y0 + PANEL_H}" stroke="{C["edge"]}" '
          f'stroke-width="0.7" stroke-dasharray="2 4"/>')
        txt(gx, y0 + PANEL_H + 15, f"{t:g}", 9.5, C["sub"], an="middle", mono=True)
        t += step
    txt(PAD + LAB + PLOT_W / 2, y0 + PANEL_H + 31, "µs", 10, C["sub"], an="middle")
    # end-of-kernel marker
    ex = sx(dur_us)
    a(f'<line x1="{ex:.1f}" y1="{y0 - 6}" x2="{ex:.1f}" y2="{y0 + PANEL_H + 4}" stroke="{C["ink"]}" '
      f'stroke-width="1.6"/>')

    cum = 0.0
    for key, row, ck, _ in STAGES:
        ph = d["phases"].get(key)
        if not ph or not ph["ns"]:
            continue
        us = ph["ns"] / 1e3
        x0, x1 = sx(cum), sx(cum + us)
        ry = y0 + row * ROW_H
        rect(x0, ry + 9, x1 - x0, ROW_H - 18, C[ck] + ("55" if ck == "mut" else "cc"), C[ck], rx=3)
        narrow = (x1 - x0) <= 46
        if x1 - x0 > 46:
            txt((x0 + x1) / 2, ry + ROW_H / 2 - 1, f"{us:,.0f}µs", 10.2, "#ffffff", an="middle",
                wt="700", mono=True)
            if ph["bytes"]:
                txt((x0 + x1) / 2, ry + ROW_H / 2 + 12, f"{ph['bytes']/1e6:,.0f} MB", 9.3, "#ffffff",
                    an="middle", mono=True)
        elif ck != "mut":
            lb2 = f"{us:,.1f}us" + (f"  {ph['bytes']/1e6:,.0f} MB" if ph["bytes"] else "")
            txt(x1 + 7, ry + ROW_H / 2 + 3, lb2, 9.8, C[ck], mono=True, wt="700")
        cum += us

    # tensor chips: which bytes crossed which global edge
    gb = d.get("global_buckets", {})
    chips, cy = [], y0 + PANEL_H + 44
    for k, b in sorted(gb.items(), key=lambda kv: -kv[1]):
        if "@128b" in k:
            nm, col = "x tile", C["x"]
        elif "@16b" in k:
            nm, col = "LUT gather", C["lut"]
        elif "@64b" in k and b > 1e8:
            nm, col = "packed weight", C["w"]
        elif "@8b" in k:
            nm, col = "per-group scale", C["s"]
        else:
            continue
        chips.append((nm, col, b, k.split("@")[0]))
    cxp = PAD + LAB
    for nm, col, b, edge in chips:
        wd = 250
        rect(cxp, cy, wd, 30, col + "1c", col, rx=4)
        txt(cxp + 9, cy + 13, nm, 10.6, col, wt="700")
        txt(cxp + 9, cy + 25, f"{b/1e6:,.0f} MB   {edge.replace('global','DRAM').replace('->',' → ').replace('smem','SMEM').replace('reg','REG').replace(' (cp.async)','').replace(' (direct)','')}",
            9.5, C["sub"], mono=True)
        cxp += wd + 10


panel(PA, "arith", "A · arithmetic decode")
panel(PB, "lut", "B · lookup table")
a('</svg>')
p = os.path.join(D, "nvfp4_weight_timeline.svg")
open(p, "w").write("\n".join(o))
print("wrote", p, f"{W}x{H}  TMAX={TMAX:.0f}us")
