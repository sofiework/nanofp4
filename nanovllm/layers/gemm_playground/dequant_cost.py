#!/usr/bin/env python3
"""Analytic cost of dequantising one 64x128 weight tile, checked against the measured kernel.

Model:  t = instructions_on_pipe / (pipe_width x SMs x clock)
The decode is integer-pipe work (PRMT/LOP3/SEL), not FLOPs, so the denominator is ALU op/s,
not TFLOP/s. On sm_89 each SM issues 64 ALU thread-ops/clk and 128 FMA thread-ops/clk.
"""
SMS, CLK = 142, 2.51e9                 # L40S, sm__cycles_elapsed.avg.per_second
ALU_PER_SM, FMA_PER_SM = 64, 128       # thread-ops per clock per SM (sm_89)
LANES = 32
CTAS, ITERS = 1280, 80                 # M=2048 launch
TILES = CTAS * ITERS                   # 128x64 weight tiles decoded
ELEMS = 64 * 128                       # decoded weight elements per tile

ALU_CAP = ALU_PER_SM * SMS * CLK
FMA_CAP = FMA_PER_SM * SMS * CLK

# smsp__inst_executed_pipe_* (warp instructions), L40S M=2048
ARM = {
    "arith": dict(alu=1_292_011_520, fma=429_588_480, lsu=34_508_800,
                  measured_decode_us=1958, measured_kernel_us=2960),
    "lut":   dict(alu=174_428_160,   fma=261_304_320, lsu=136_744_960,
                  measured_decode_us=501,  measured_kernel_us=2090),
}

print(f"L40S: {SMS} SM x {CLK/1e9:.2f} GHz")
print(f"  ALU pipe capacity {ALU_CAP/1e12:6.1f} Top/s      FMA pipe capacity {FMA_CAP/1e12:6.1f} Top/s")
print(f"  {TILES:,} weight tiles of {ELEMS:,} elements\n")

print(f"{'':<8s} {'ALU ops/elem':>12s} {'FMA ops/elem':>12s} {'t_ALU(model)':>13s} {'t_FMA(model)':>13s} "
      f"{'model sum':>10s} {'measured':>9s}")
print("-" * 86)
for name, d in ARM.items():
    alu_ops = d["alu"] * LANES
    fma_ops = d["fma"] * LANES
    t_alu = alu_ops / ALU_CAP
    t_fma = fma_ops / FMA_CAP
    print(f"{name:<8s} {alu_ops/TILES/ELEMS:12.2f} {fma_ops/TILES/ELEMS:12.2f} "
          f"{t_alu*1e6:12.0f}us {t_fma*1e6:12.0f}us {(t_alu+t_fma)*1e6:9.0f}us "
          f"{d['measured_decode_us']:8d}us")
    d["t_alu"], d["t_fma"] = t_alu, t_fma

print("\nper 128x64 weight tile, on one SM:")
for name, d in ARM.items():
    per_tile_alu = (d["alu"] * LANES / TILES) / (ALU_PER_SM * CLK)
    per_tile_fma = (d["fma"] * LANES / TILES) / (FMA_PER_SM * CLK)
    print(f"  {name:<6s} ALU {per_tile_alu*1e9:8.0f} ns   FMA {per_tile_fma*1e9:7.0f} ns   "
          f"total {(per_tile_alu+per_tile_fma)*1e9:8.0f} ns")

# ---- measured stage deltas: everything the LUT arm pays beyond the gather itself ----
STAGE = {                                   # us, from ncu PC sampling
    "DRAM->REG  (LDG: gather + weight + scale)": (0.8, 160),
    "SMEM->REG  (LDS/LDSM)":                    (222, 490),
    "REG->SMEM  (STS, layout fix)":             (11, 194),
    "tensor core (HMMA, same 52.4M inst)":      (281, 366),
    "barrier":                                  (5, 16),
    "decode ALU":                               (1958, 501),
    "addressing / control":                     (450, 357),
    "local spill":                              (2.8, 0),
}
print("\nmeasured stage deltas, lut - arith (us):")
plus = minus = 0.0
for k, (a, l) in STAGE.items():
    d = l - a
    plus += max(d, 0); minus += min(d, 0)
    print(f"  {k:<44s} {a:8.1f} -> {l:8.1f}   {d:+9.1f}")
print(f"  {'costs':<44s} {'':8s}    {'':8s}   {plus:+9.1f}")
print(f"  {'savings':<44s} {'':8s}    {'':8s}   {minus:+9.1f}")
print(f"  {'net (measured kernel delta -870us)':<44s} {'':8s}    {'':8s}   {plus+minus:+9.1f}")
