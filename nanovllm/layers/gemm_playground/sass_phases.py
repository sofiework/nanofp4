#!/usr/bin/env python3
"""Turn ncu's per-SASS source page into a grounded phase timeline.

Inputs are `ncu -i <rep> --page source --print-source sass --csv`, which carries, per SASS
instruction: PC-sampling counts (# Samples), Instructions Executed, Address Space, Access
Operation and Access Size. Time per phase = (samples in phase / total samples) x the kernel's
measured gpu__time_duration. Bytes per phase = sum over its instructions of
    Instructions Executed x 32 lanes x Access Size / 8
which is also how each transfer is attributed to a tensor: the byte total per instruction group
is matched against the tile shapes (x 128x64 fp16, packed w 32x128 u8, scale 4x128 fp8).
"""
import csv, json, os, re, sys, collections

LANE = 32

# SASS opcode -> (phase, memory edge). Order matters: first match wins.
RULES = [
    (r"^LDGSTS",              "global->smem (cp.async)", "DRAM->SMEM"),
    (r"^LDGDEPBAR|^DEPBAR",   "cp.async wait",           "-"),
    (r"^LDSM",                "smem->reg (ldmatrix)",    "SMEM->REG"),
    (r"^LDS\b|^LDS\.",        "smem->reg (lds)",         "SMEM->REG"),
    (r"^STS",                 "reg->smem (layout fix)",  "REG->SMEM"),
    (r"^LDL|^STL",            "local (spill)",           "REG->LOCAL"),
    (r"^LDG",                 "global->reg (direct)",    "DRAM->REG"),
    (r"^STG",                 "reg->global (epilogue)",  "REG->DRAM"),
    (r"^HMMA|^IMMA",          "tensor core (hmma)",      "-"),
    (r"^BAR|^BSSY|^BSYNC|^WARPSYNC", "barrier",          "-"),
    (r"^PRMT|^LOP3|^SHF|^SEL|^VIADD|^I2F|^F2F|^HADD2|^HMUL2|^HFMA2|^FMUL|^FADD|^FFMA|^MUFU",
                              "decode ALU",              "-"),
    (r"^IMAD|^IADD3|^ISETP|^MOV|^CS2R|^S2R|^PLOP3|^FSETP|^BRA|^EXIT|^NOP|^BRX|^RET|^SGXT|^LEA|^POPC|^FLO|^U(IADD3|ISETP|MOV|SEL|SHF|LEA|LDC|IMAD|PLOP3)|^S2UR",
                              "control / addressing",    "-"),
]
PHASE_ORDER = ["global->smem (cp.async)", "cp.async wait", "smem->reg (ldmatrix)", "smem->reg (lds)",
               "global->reg (direct)", "decode ALU", "reg->smem (layout fix)", "local (spill)",
               "tensor core (hmma)", "barrier", "control / addressing", "reg->global (epilogue)", "other"]


def classify(op):
    for pat, phase, edge in RULES:
        if re.match(pat, op):
            return phase, edge
    return "other", "-"


def parse_sass(path):
    rows = []
    with open(path, newline="") as f:
        rd = csv.reader(f)
        header = None
        for r in rd:
            if not r:
                continue
            if r[0] == "Address":
                header = r
                continue
            if header is None or len(r) < len(header) - 2:
                continue
            d = dict(zip(header, r))
            src = d.get("Source", "").strip()
            if not src:
                continue
            toks = src.split()
            if not toks:
                continue
            # a leading @P0 / @!P1 is a predicate guard, not the opcode
            op_full = toks[1] if toks[0].startswith("@") and len(toks) > 1 else toks[0]
            op = op_full.split(".")[0]
            num = lambda k: int(d[k].replace(",", "")) if d.get(k, "").replace(",", "").strip().isdigit() else 0
            acc = d.get("Access Size", "-").strip()
            acc_bits = int(re.sub(r"\D", "", acc)) if re.search(r"\d", acc) else 0
            rows.append(dict(op=op_full, base=op, samples=num("# Samples"),
                             inst=num("Instructions Executed"),
                             addrspace=d.get("Address Space", "-").strip(),
                             accop=d.get("Access Operation", "-").strip(),
                             acc_bits=acc_bits,
                             sectors=num("L2 Theoretical Sectors Global")))
    return rows


def duration_ns(path):
    txt = open(path, errors="replace").read()
    m = re.search(r"gpu__time_duration\.sum\s+(\w+)\s+([\d.,]+)", txt)
    if not m:
        return None
    unit, val = m.group(1), float(m.group(2).replace(",", ""))
    return val * {"nsecond": 1, "ns": 1, "usecond": 1e3, "us": 1e3, "msecond": 1e6, "ms": 1e6,
                  "second": 1e9, "s": 1e9}.get(unit, 1)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "."
    want = sys.argv[2] if len(sys.argv) > 2 else "m2048"
    tile = dict(x=128 * 64 * 2, w=(64 // 2) * 128, s=(64 // 16) * 128)
    out = {}
    for mode in ("arith", "lut"):
        sp = os.path.join(d, f"sass_{mode}_{want}.csv")
        dp = os.path.join(d, f"dur_{mode}_{want}.txt")
        if not os.path.exists(sp):
            continue
        rows = parse_sass(sp)
        dur = duration_ns(dp)
        tot_s = sum(r["samples"] for r in rows) or 1
        agg = collections.defaultdict(lambda: dict(samples=0, inst=0, bytes=0, ops=collections.Counter()))
        for r in rows:
            ph, edge = classify(r["base"])
            a = agg[ph]
            a["samples"] += r["samples"]
            a["inst"] += r["inst"]
            a["ops"][r["op"].split(".")[0]] += r["inst"]
            if r["acc_bits"]:
                a["bytes"] += r["inst"] * LANE * r["acc_bits"] // 8
            a["edge"] = edge
        out[mode] = dict(duration_ns=dur, total_samples=tot_s,
                         phases={k: dict(samples=v["samples"], frac=v["samples"] / tot_s,
                                         ns=(v["samples"] / tot_s) * dur if dur else None,
                                         inst=v["inst"], bytes=v["bytes"], edge=v.get("edge", "-"),
                                         top_ops=v["ops"].most_common(4))
                                 for k, v in agg.items()})
        print(f"\n================ {mode}   kernel {dur/1e3:.1f} us   {tot_s} PC samples ================")
        print(f"{'phase':<26s} {'edge':<12s} {'ns':>9s} {'% time':>7s} {'instructions':>13s} {'bytes moved':>14s}")
        print("-" * 92)
        for ph in PHASE_ORDER:
            if ph not in agg:
                continue
            v = out[mode]["phases"][ph]
            b = f"{v['bytes']/1e6:,.1f} MB" if v["bytes"] else ""
            print(f"{ph:<26s} {v['edge']:<12s} {v['ns'] or 0:9.0f} {100*v['frac']:6.1f}% "
                  f"{v['inst']:13,d} {b:>14s}")
        print("-" * 92)
        print(f"{'TOTAL':<26s} {'':<12s} {dur or 0:9.0f} {100.0:6.1f}%")
        # which tensor is which: group the global-side transfers by access width and match the
        # byte totals against the tile shapes.
        CTAS, ITERS = 1280, 80
        if want == "m1":
            CTAS, ITERS = 80 * 8, 10
        expect = {"x tile 128x64 fp16": tile["x"] * CTAS * ITERS,
                  "packed weight 32x128 u8": tile["w"] * CTAS * ITERS,
                  "per-group scale 4x128 fp8": tile["s"] * CTAS * ITERS}
        buck = collections.defaultdict(int)
        for r in rows:
            ph, _ = classify(r["base"])
            if ph in ("global->smem (cp.async)", "global->reg (direct)") and r["acc_bits"]:
                buck[(ph, r["acc_bits"])] += r["inst"] * LANE * r["acc_bits"] // 8
        print(f"\n  global-side transfers, identified by byte total:")
        print(f"  {'instruction group':<34s} {'bytes':>12s}  best match (within 10%)")
        for (ph, bits), b in sorted(buck.items(), key=lambda kv: -kv[1]):
            # the LUT gather is 16-bit and only exists in the lut arm; its request volume happens
            # to equal the x tile's, so pin it by access width instead of by byte total.
            if mode == "lut" and ph == "global->reg (direct)" and bits == 16:
                print(f"  {ph + ' @16b':<34s} {b/1e6:11,.1f}M  "
                      f"LUT gather, 32 B table (64x128 decoded elems x 2 B)")
                continue
            best = min(expect.items(), key=lambda kv: abs(kv[1] - b) / max(kv[1], 1))
            ok = abs(best[1] - b) / max(best[1], 1) < 0.10
            print(f"  {ph + ' @' + str(bits) + 'b':<34s} {b/1e6:11,.1f}M  "
                  f"{best[0] + f' (expect {best[1]/1e6:,.1f}M)' if ok else '-- no tile matches --'}")
        out[mode]["global_buckets"] = {f"{ph}@{bits}b": b for (ph, bits), b in buck.items()}
        out[mode]["expected_tile_bytes"] = expect
    json.dump(out, open(os.path.join(d, f"phases_{want}.json"), "w"), indent=2)
    print(f"\nreference tile bytes per CTA per iteration: x={tile['x']}  packed_w={tile['w']}  scale={tile['s']}")
    print(f"wrote phases_{want}.json")


if __name__ == "__main__":
    main()
