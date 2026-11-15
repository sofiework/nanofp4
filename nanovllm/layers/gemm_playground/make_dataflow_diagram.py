#!/usr/bin/env python3
"""Emit nvfp4_weight_dataflow.svg -- how the weight tile, the per-group scale and (in the LUT arm)
the 16-entry table travel from DRAM to a tensor-core operand over one K-loop iteration.

Not a textbook memory-hierarchy picture: every arrow and every count below is read off the Triton
IR and PTX that `ablation_decode.py` compiles to at the prefill tile (BLOCK_M=128, BLOCK_N=128,
BLOCK_K=64, 8 warps), dumped by ir_probe.py / ptx_probe.py. Counts are per loop body.

y = memory hierarchy, x = time (named columns, left to right).
"""
import html, os

# ---------------------------------------------------------------- geometry
PAD, LAB_W, LANE_H = 28, 190, 66
COLS = [("prologue", 470), ("wait", 108), ("smem", 268), ("to-reg", 318),
        ("decode", 396), ("fix", 300), ("mma", 224)]
LANES = [("DRAM", "packed weight, x, scales"),
         ("L2", "the 26 MB weight is L2-resident"),
         ("L1 / TEX", "physically the same SRAM as SMEM"),
         ("SMEM", "compiler-managed: no user array"),
         ("REGISTERS", "where the decode happens"),
         ("TENSOR CORE", "mma.sync.m16n8k16.f16")]
PANEL_W = sum(w for _, w in COLS)
PANEL_H = LANE_H * len(LANES)
W = PAD + LAB_W + PANEL_W + PAD
HEAD, GAP, FOOT = 190, 150, 96
PA_Y = HEAD
PB_Y = PA_Y + PANEL_H + GAP
H = PB_Y + PANEL_H + FOOT

C = dict(x="#2f6fb3", w="#b9690b", s="#0f7a5f", lut="#7b4bab", dec="#a85d0c",
         bad="#c0392b", good="#1b7a46", ink="#15171c", mut="#656d7a",
         la="#f6f7f9", lb="#eaedf1", edge="#d1d6dd")

_x = PAD + LAB_W
CX = {}
for _n, _w in COLS:
    CX[_n] = (_x, _w)
    _x += _w

out, A = [], None
out = []
A = out.append
esc = html.escape


def rect(x, y, w, h, fill, stroke="none", rx=5, sw=1.2, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    A(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
      f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def text(x, y, s, size=12, fill=C["ink"], anchor="start", weight="400", mono=False):
    fam = ("ui-monospace,SFMono-Regular,Menlo,Consolas,monospace" if mono
           else "Inter,-apple-system,Segoe UI,Helvetica,Arial,sans-serif")
    A(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{fam}" font-size="{size}" fill="{fill}" '
      f'text-anchor="{anchor}" font-weight="{weight}">{esc(str(s))}</text>')


def hop(x, y0, y1, color, head, subs=(), width=2.3, dash=None):
    """Vertical transfer; label block always sits to the right of the arrow."""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    A(f'<path d="M {x:.1f} {y0:.1f} L {x:.1f} {y1:.1f}" fill="none" stroke="{color}" '
      f'stroke-width="{width}" marker-end="url(#ah-{color[1:]})"{d}/>')
    ty = (y0 + y1) / 2 - len(subs) * 7
    text(x + 10, ty, head, 11.4, color, weight="700", mono=True)
    for i, (s, col) in enumerate(subs):
        text(x + 10, ty + 15 + i * 13, s, 10.3, col)


def chip(x, y, w, h, color, label, sub=None):
    rect(x, y, w, h, color + "1c", color, rx=5)
    text(x + 10, y + (16 if sub else h / 2 + 4), label, 11.4, color, weight="700", mono=True)
    if sub:
        text(x + 10, y + 31, sub, 10.3, C["mut"])


def panel(y0, heading, sub, accent):
    text(PAD, y0 - 46, heading, 15.5, C["ink"], weight="700")
    text(PAD, y0 - 25, sub, 12.5, accent)
    for i, (name, note) in enumerate(LANES):
        ly = y0 + i * LANE_H
        rect(_xcol(0), ly, PANEL_W, LANE_H, C["la"] if i % 2 == 0 else C["lb"], C["edge"], rx=0, sw=0.8)
        text(_xcol(0) - 14, ly + LANE_H / 2 - 2, name, 12.5, C["ink"], anchor="end", weight="700")
        text(_xcol(0) - 14, ly + LANE_H / 2 + 13, note, 9.4, C["mut"], anchor="end")
    for n, (cx0, _) in CX.items():
        if cx0 > _xcol(0):
            A(f'<line x1="{cx0:.1f}" y1="{y0}" x2="{cx0:.1f}" y2="{y0 + PANEL_H}" '
              f'stroke="{C["edge"]}" stroke-width="0.9" stroke-dasharray="3 4"/>')
    return [y0 + i * LANE_H + LANE_H / 2 for i in range(len(LANES))]


def _xcol(_):
    return PAD + LAB_W


def barrier(y0, x):
    A(f'<line x1="{x:.1f}" y1="{y0 - PANEL_H / 2 + 6:.1f}" x2="{x:.1f}" '
      f'y2="{y0 + PANEL_H / 2 + 54:.1f}" stroke="{C["mut"]}" stroke-width="1.3" stroke-dasharray="3 3"/>')


# ---------------------------------------------------------------- header
A(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
A('<defs>')
for col in {C[k] for k in ("x", "w", "s", "lut", "dec", "bad", "good", "mut")}:
    A(f'<marker id="ah-{col[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" '
      f'markerHeight="6.5" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="{col}"/></marker>')
A('<pattern id="hatch" width="7" height="7" patternTransform="rotate(45)" '
  'patternUnits="userSpaceOnUse"><line x1="0" y1="0" x2="0" y2="7" stroke="#c0392b" '
  'stroke-width="2" opacity="0.4"/></pattern>')
A('</defs>')
rect(0, 0, W, H, "#ffffff")
text(PAD, 44, "NVFP4 weight tile: DRAM → tensor-core operand, one K-loop iteration", 23, C["ink"], weight="700")
text(PAD, 70, "Qwen3-32B merged QKV, K=5120 → N=10240, group 16   ·   prefill tile BLOCK_M=128, BLOCK_N=128, "
              "BLOCK_K=64, 8 warps   ·   y = memory hierarchy, x = time", 13, C["mut"])
text(PAD, 91, "Every arrow and instruction count is read off the compiled Triton IR + PTX (ir_probe.py / ptx_probe.py) — "
              "not an idealised schematic.", 13, C["mut"])
text(W - PAD, 70, "IR/PTX: Triton 3.5.1, sm_86", 10.5, C["mut"], anchor="end")
text(W - PAD, 88, "ncu counters: Triton 3.4, L40S sm_89", 10.5, C["mut"], anchor="end")

# ================================================================ PANEL A
DRAM, L2, L1, SM, REG, TC = panel(
    PA_Y, "A  ·  arithmetic decode — the stock nvfp4_gemm.py path",
    "the weight rides the cp.async pipeline: its latency is hidden, and the ALU pays for the decode", C["good"])
px, pw = CX["prologue"]
rect(px + 10, PA_Y + 8, pw - 20, LANE_H * 4 - 16, "#00000004", C["edge"], rx=6, dash="4 3")
text(px + 22, PA_Y + 24, "PROLOGUE — 3 stages issued ahead", 10.4, C["mut"], weight="700")
hop(px + 50, DRAM + 14, SM - 14, C["x"], "cp.async.cg ×16",
    [("x tile 128×64 fp16 = 16 KB", C["mut"]), ("triple-buffered", C["mut"])])
hop(px + 275, DRAM + 14, SM - 14, C["w"], "cp.async.ca ×8",
    [("packed w 32×128 u8 = 4 KB", C["mut"]), ("triple-buffered", C["mut"])])

wx = CX["wait"][0] + CX["wait"][1] / 2
barrier(PA_Y + PANEL_H / 2, wx)
text(wx, PA_Y + 22, "cp.async", 10.3, C["mut"], anchor="middle", weight="700", mono=True)
text(wx, PA_Y + 35, ".wait_group", 10.3, C["mut"], anchor="middle", weight="700", mono=True)

sx, sw = CX["smem"]
chip(sx + 16, SM - 30, sw - 32, 30, C["x"], "SMEM x[3][128×64]")
chip(sx + 16, SM + 4, sw - 32, 30, C["w"], "SMEM w[3][32×128]")
text(sx + 16, SM + 52, "48 KB + 12 KB of the 61 KB budget", 10.3, C["mut"])

tx, tw = CX["to-reg"]
hop(tx + 34, SM + 14, REG - 14, C["x"], "ldmatrix ×2", [("→ MMA A-operand", C["mut"])])
hop(tx + 196, SM + 14, REG - 14, C["w"], "ld.shared ×28", [("→ blocked u8", C["mut"])])

dx, dw = CX["decode"]
hop(dx + 30, DRAM + 14, REG - 36, C["s"], "ld.global ×6",
    [("per-group scale 4×128 fp8 = 1 KB", C["mut"]), ("never pipelined", C["mut"])], width=1.9, dash="5 3")
chip(dx + 14, REG - 30, dw - 28, 30, C["dec"], "ALU decode, in registers")
text(dx + 14, REG + 18, "prmt ×216  ·  selp ×251  ·  mul.f16 ×256  ·  fma ×64", 10.6, C["mut"], mono=True)
rect(dx + 14, REG + 26, dw - 28, 20, C["bad"] + "14", C["bad"], rx=4)
text(dx + 22, REG + 40, "255 registers · 32 B SPILLED to local", 10.4, C["bad"], weight="700", mono=True)

fx, fw = CX["fix"]
rect(fx + 16, REG - 30, fw - 32, 58, C["good"] + "12", C["good"], rx=5)
text(fx + 28, REG - 11, "no layout fix needed", 11.4, C["good"], weight="700", mono=True)
text(fx + 28, REG + 6, "the decode is elementwise, so it", 10.3, C["mut"])
text(fx + 28, REG + 20, "preserves the loaded layout", 10.3, C["mut"])

mx, mw = CX["mma"]
hop(mx + 26, REG + 14, TC - 14, C["dec"], "mma.sync ×64", [("fp16×fp16 → fp32", C["mut"])])
chip(mx + 16, TC + 14, mw - 32, 28, C["good"], "acc 128×128 f32")

# ================================================================ PANEL B
DRAM, L2, L1, SM, REG, TC = panel(
    PB_Y, "B  ·  lookup-table decode",
    "the 32 B gather frees the ALU — but its data-dependent address throws the weight OUT of the cp.async pipeline", C["lut"])
px, pw = CX["prologue"]
rect(px + 10, PB_Y + 8, pw - 20, LANE_H * 4 - 16, "#00000004", C["edge"], rx=6, dash="4 3")
text(px + 22, PB_Y + 24, "PROLOGUE — x tile only", 10.4, C["mut"], weight="700")
hop(px + 50, DRAM + 14, SM - 14, C["x"], "cp.async.cg ×16",
    [("x tile 16 KB", C["mut"]), ("still triple-buffered", C["mut"])])

bx, bw = px + 250, pw - 270
rect(bx, DRAM + 20, bw, LANE_H * 3 - 34, "#ffffff", C["bad"], rx=6, dash="5 4")
A(f'<rect x="{bx:.1f}" y="{DRAM + 20:.1f}" width="{bw:.1f}" height="{LANE_H * 3 - 34:.1f}" rx="6" '
  f'fill="url(#hatch)"/>')
text(bx + 14, DRAM + 44, "cp.async.ca ×0", 11.6, C["bad"], weight="700", mono=True)
text(bx + 14, DRAM + 63, "the gather's address depends on", 10.4, C["bad"])
text(bx + 14, DRAM + 77, "the weight bytes, so the pipeliner", 10.4, C["bad"])
text(bx + 14, DRAM + 91, "cannot hoist the weight load", 10.4, C["bad"])

barrier(PB_Y + PANEL_H / 2, wx)
text(wx, PB_Y + 22, "cp.async", 10.3, C["mut"], anchor="middle", weight="700", mono=True)
text(wx, PB_Y + 35, ".wait_group", 10.3, C["mut"], anchor="middle", weight="700", mono=True)

sx, sw = CX["smem"]
chip(sx + 16, SM - 15, sw - 32, 30, C["x"], "SMEM x[3][128×64]")
text(sx + 16, SM + 36, "the weight never lands here", 10.4, C["bad"])

tx, tw = CX["to-reg"]
hop(tx + 34, SM + 14, REG - 14, C["x"], "ldmatrix", [("→ MMA A-operand", C["mut"])])
hop(tx + 178, DRAM + 14, REG - 14, C["w"], "ld.global",
    [("packed w 4 KB — synchronous,", C["bad"]), ("blocking, latency exposed", C["bad"])], width=2.5)

dx, dw = CX["decode"]
chip(dx + 150, L1 - 15, 180, 30, C["lut"], "LUT: 16×fp16 = 32 B, L1-resident")
hop(dx + 34, L1 + 16, REG - 36, C["lut"], "ld.global ×40",
    [("gathered once per nibble", C["mut"]), ("(Triton has no __shared__)", C["mut"])], width=2.1)
chip(dx + 14, REG - 30, dw - 28, 30, C["dec"], "the gather IS the decode")
text(dx + 14, REG + 18, "prmt ×16  ·  selp ×44  ·  mul.f16 ×64  ·  fma ×0", 10.6, C["mut"], mono=True)
rect(dx + 14, REG + 26, dw - 28, 20, C["good"] + "14", C["good"], rx=4)
text(dx + 22, REG + 40, "217 registers · 0 spills", 10.4, C["good"], weight="700", mono=True)

fx, fw = CX["fix"]
A(f'<path d="M {fx + 44:.1f} {REG - 18:.1f} L {fx + 44:.1f} {SM + 16:.1f}" fill="none" '
  f'stroke="{C["bad"]}" stroke-width="2.2" marker-end="url(#ah-c0392b)"/>')
A(f'<path d="M {fx + 86:.1f} {SM + 16:.1f} L {fx + 86:.1f} {REG - 18:.1f}" fill="none" '
  f'stroke="{C["bad"]}" stroke-width="2.2" marker-end="url(#ah-c0392b)" stroke-dasharray="4 3"/>')
text(fx + 100, SM + 6, "4× ttg.convert_layout", 11.4, C["bad"], weight="700", mono=True)
text(fx + 100, SM + 22, "the gather result is not in the", 10.3, C["bad"])
text(fx + 100, SM + 35, "dot-operand layout, so it is", 10.3, C["bad"])
text(fx + 100, SM + 48, "round-tripped through SMEM", 10.3, C["bad"])
text(fx + 16, REG + 14, "st.shared ×14 · ldmatrix ×8", 10.5, C["bad"], mono=True)
text(fx + 16, REG + 29, "→ 52 M smem bank conflicts at M=2048", 10.3, C["bad"])

mx, mw = CX["mma"]
hop(mx + 26, REG + 14, TC - 14, C["dec"], "mma.sync ×64", [("identical MMA work", C["mut"])])
chip(mx + 16, TC + 14, mw - 32, 28, C["good"], "acc 128×128 f32")

# ---------------------------------------------------------------- footer
fy = H - FOOT + 14
rect(PAD, fy, W - 2 * PAD, 62, "#f7f8fa", C["edge"], rx=6)
text(PAD + 18, fy + 21, "The trade, in one line", 12.5, C["ink"], weight="700")
text(PAD + 18, fy + 39,
     "A keeps the weight on the async pipeline and pays in ALU: 251 selp + 256 mul.f16 per loop body, 255 registers, 32 B spilled to local memory.", 11.2, C["mut"])
text(PAD + 18, fy + 54,
     "B trades all of that for a 32 B L1 gather, then gives some back as exposed load latency and 4 layout conversions. "
     "Net on L40S at M=2048: B is 1.43× faster.", 11.2, C["mut"])
A('</svg>')

p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nvfp4_weight_dataflow.svg")
open(p, "w").write("\n".join(out))
print(f"wrote {p}  {W}x{H}")
