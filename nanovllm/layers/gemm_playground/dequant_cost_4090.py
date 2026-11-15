#!/usr/bin/env python3
"""Dequant cost of one 64x128 NVFP4 weight tile on a GeForce RTX 4090.

Machine constants are from NVIDIA's own documents, not from memory:
  NVIDIA Ada GPU Architecture whitepaper, Table 1 "GeForce RTX 4090 vs RTX 3090 Ti / 2080 Ti":
      CUDA Cores 16384 | SMs 128 | GPU Boost Clock 2520 MHz | FP32 82.6 TFLOPS
      Memory 24 GB GDDR6X @ 21 Gbps | Memory Bandwidth 1008 GB/sec | L2 73728 KB
  Same whitepaper, SM section: "the AD10x SM is divided into four processing blocks ... 16 CUDA
  Cores that are dedicated for processing FP32 operations (up to 16 FP32 operations per clock),
  16 CUDA Cores that can process FP32 or INT32 operations (16 FP32 operations per clock OR 16
  INT32 operations per clock)"
  => per SM per clock: 128 FP32 lanes, 64 INT32 lanes.

Instruction counts are measured, and transfer unchanged: the 4090 and the L40S are both sm_89,
so Triton emits the identical SASS. Only the machine constants differ (128 SMs vs 142).
"""
SMS, CLK = 128, 2.52e9                      # whitepaper Table 1
INT32_PER_SM, FP32_PER_SM = 64, 128         # whitepaper SM section (4 partitions x 16 / x 32)
BW = 1008e9                                 # whitepaper Table 1
L2 = 73728 * 1024
LANES, TILES, ELEMS = 32, 1280 * 80, 64 * 128

ALU_CAP = INT32_PER_SM * SMS * CLK
FMA_CAP = FP32_PER_SM * SMS * CLK

# smsp__inst_executed_pipe_* measured on sm_89 at M=2048 (identical SASS on 4090)
ARM = {"arith": dict(alu=1_292_011_520, fma=429_588_480),
       "lut":   dict(alu=174_428_160,   fma=261_304_320)}

print("RTX 4090 (Ada whitepaper Table 1):")
print(f"  {SMS} SM x {CLK/1e9:.2f} GHz   INT32 {ALU_CAP/1e12:5.1f} Top/s   "
      f"FP32 {FMA_CAP/1e12:5.1f} Top/s  (= {2*FMA_CAP/1e12:.1f} TFLOPS, datasheet says 82.6)")
print(f"  DRAM {BW/1e9:.0f} GB/s   L2 {L2/2**20:.0f} MB\n")

print(f"{'':<7s} {'ALU/elem':>9s} {'FMA/elem':>9s} | {'per 128x64 tile, 1 SM':>24s} | "
      f"{'whole GEMM (102,400 tiles)':>28s}")
print(f"{'':<7s} {'':>9s} {'':>9s} | {'t_ALU':>9s} {'t_FMA':>8s} {'sum':>6s} | "
      f"{'t_ALU':>9s} {'t_FMA':>8s} {'sum':>8s}")
print("-" * 104)
for n, d in ARM.items():
    a_ops, f_ops = d["alu"] * LANES, d["fma"] * LANES
    ta_t = (a_ops / TILES) / (INT32_PER_SM * CLK)
    tf_t = (f_ops / TILES) / (FP32_PER_SM * CLK)
    ta, tf = a_ops / ALU_CAP, f_ops / FMA_CAP
    print(f"{n:<7s} {a_ops/TILES/ELEMS:9.2f} {f_ops/TILES/ELEMS:9.2f} | {ta_t*1e9:8.0f}ns "
          f"{tf_t*1e9:7.0f}ns {(ta_t+tf_t)*1e9:5.0f}ns | {ta*1e6:8.0f}us {tf*1e6:7.0f}us "
          f"{(ta+tf)*1e6:7.0f}us")

print("\nDRAM floor for this projection (K=5120 -> N=10240, group 16), at 1008 GB/s:")
wb, sb = 10240 * 5120 // 2, 10240 * (5120 // 16)
print(f"  packed weight {wb/2**20:6.1f} MB + fp8 scales {sb/2**20:4.1f} MB = {(wb+sb)/2**20:5.1f} MB"
      f"  -> {(wb+sb)/BW*1e6:6.1f} us")
print(f"  fits in {L2/2**20:.0f} MB L2, so at prefill it is read from L2, not DRAM")
print(f"  at decode (M=1) it must cross DRAM once per token: {(wb+sb)/BW*1e6:.1f} us floor "
      f"for this one GEMM")
print(f"\nridge point: FP32 {2*FMA_CAP/BW:5.1f} FLOP/B   fp16 tensor (165.2 TFLOPS dense) "
      f"{165.2e12/BW:5.1f} FLOP/B")
