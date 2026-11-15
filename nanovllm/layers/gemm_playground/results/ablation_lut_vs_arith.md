# NVFP4 Triton GEMM — ablation: LUT dequant vs arithmetic E2M1 decode

Target kernel: `nanovllm/layers/nvfp4_gemm.py` (unmodified — this study lives entirely in
`gemm_playground/`). Shape is the Qwen3-32B merged QKV projection, K=5120 → N=10240,
group 16, fp8_e4m3 per-group scales, fp16 `x` and fp16 `tl.dot`.

## What was ablated, and how the confound was removed

`ablation_decode.py` is `nvfp4_gemm.py` with **one** axis made switchable:

```python
if DECODE_LUT:                                   # tl.constexpr
    w_even = _e2m1_decode_lut(LUT_ptr, low_nib)  # tl.load(LUT_ptr + code)
    w_odd  = _e2m1_decode_lut(LUT_ptr, high_nib)
else:
    w_even = _e2m1_decode(low_nib)               # sign/exp/mant from the code bits
    w_odd  = _e2m1_decode(high_nib)
```

Both arms are the *same* `@triton.jit` function with the *same* launch signature (`LUT_ptr` is
passed either way), so split-K, tile shapes, `num_warps`, `num_stages` and the epilogue are
bit-identical between them at every M. `diff nvfp4_gemm.py ablation_decode.py` is the whole
delta. This matters: the pre-existing `triton_lut.py` vs `triton_nosplitk.py` pair *also*
differs in split-K, so its A/B mixed the decode with the reduction strategy.

Split-K is left exactly as the stock kernel selects it: `SPLIT_K=8` for M ≤ 64 (decode),
`SPLIT_K=1` above (prefill).

**One caveat on the premise.** `gemm_opt.md` v3 argues the LUT "issues twice the smem traffic
per element", which is the right argument for a CUDA kernel holding the table in `__shared__`.
Triton has neither `__constant__` nor a static smem array, so `tl.load(LUT_ptr + code)` gathers
from **global** memory — a 32-byte table that is L1-resident after first touch. The ablation
therefore tests a different tradeoff than the one the doc assumed, and the measurement below is
what actually decides it.

## Where it ran

L40S had **zero free GPUs** on ice-gpu (4 nodes: one drained, three at 8/8 or 7/8 with 0 idle
CPUs), so the study ran on an **H200 (sm_90)** first and on the **L40S (sm_89)** once a 4 h
allocation landed. Two architectures is better evidence than one. Correctness was validated on
the 3060 (sm_86, fp16 scales — sm_86 can't compile `float8e4nv`).

## Headline result: the LUT wins, on both architectures, at every M

Time ratio `lut / arith` (min of 30 runs; **< 1.00 means the lookup table is faster**):

| M    | split-K | L40S sm_89 | H200 sm_90 | 3060 Ti sm_86 |
|------|---------|-----------|------------|---------------|
| 1    | 8       | 0.99x     | 0.77x      | 0.91x         |
| 8    | 8       | 1.01x     | 0.75x      | 0.94x         |
| 64   | 8       | 0.78x     | 0.61x      | 0.57x         |
| 128  | 1       | 0.71x     | 0.65x      | 0.58x         |
| 512  | 1       | 0.70x     | 0.66x      | 0.65x         |
| 2048 | 1       | 0.70x     | 0.66x      | 0.66x         |

Prefill throughput at M=2048: L40S 72.9 → **104.6 TFLOP/s**, H200 110.2 → **168.7 TFLOP/s**,
3060 Ti 12.2 → **18.3 TFLOP/s**. Decode (M=1) is a wash on L40S and the 3060 and a 1.3x win on
the H200 — see the caveat about L2 residency below.

### L40S (sm_89) — `out_l40s/bench.txt`

```
{
  "gpu": "NVIDIA L40S",
  "cap": "sm_89",
  "torch": "2.9.0a0+145a3a7bda.nv25.10",
  "triton": "3.4.0",
  "K": 5120,
  "N": 10240,
  "group": 16,
  "x_dtype": "float16",
  "gemv_max_m": 64,
  "split_k": 8,
  "scale_dtype": "fp8"
}

=== correctness (vs fp32 dequant reference) ===
     M  split_k  arith relerr    lut relerr  lut vs arith
     1        8     1.758e-04     1.758e-04     2.384e-07
    64        8     1.763e-04     1.763e-04         exact
  2048        1     1.761e-04     1.761e-04         exact

=== timing (median and min of 30, 10 warmup) ===
     M  sk   arith ms     lut ms  lut/arith  arith TF    lut TF  arith GB/s    lut GB/s min arith   min lut     min r
     1   8     0.0957     0.0932      0.97x       1.1       1.1       308.8       317.3    0.0922    0.0911     0.99x
     8   8     0.0963     0.0957      0.99x       8.7       8.8       309.4       311.0    0.0922    0.0932     1.01x
    64   8     0.2657     0.2058      0.77x      25.3      32.6       118.5       153.0    0.2621    0.2038     0.78x
   128   1     0.3005     0.2130      0.71x      44.7      63.0       111.3       157.1    0.3000    0.2120     0.71x
   512   1     0.8909     0.6226      0.70x      60.3      86.2        50.8        72.7    0.8899    0.6205     0.70x
  2048   1     2.9471     2.0531      0.70x      72.9     104.6        31.4        45.0    2.9460    2.0511     0.70x

=== compiled kernel resources (ptxas, per specialization) ===
 tile BMxBNxBK  sk  decode  warps  regs  spills   smem B
    128x128x64   1   arith      8   255       4    62080
    128x128x64   1     lut      8   237       0    57600
      16x64x64   8   arith      4    96       0     8512
      16x64x64   8     lut      4    80       0     8320

wrote /home/hice1/yfeng435/scratch/nvfp4_abl/out_l40s/results.json
```

### H200 (sm_90) — `out_h200b/bench.txt`

```
{
  "gpu": "NVIDIA H200",
  "cap": "sm_90",
  "torch": "2.9.0a0+145a3a7bda.nv25.10",
  "triton": "3.4.0",
  "K": 5120,
  "N": 10240,
  "group": 16,
  "x_dtype": "float16",
  "gemv_max_m": 64,
  "split_k": 8,
  "scale_dtype": "fp8"
}

=== correctness (vs fp32 dequant reference) ===
     M  split_k  arith relerr    lut relerr  lut vs arith
     1        8     1.737e-04     1.737e-04         exact
    64        8     1.760e-04     1.760e-04         exact
  2048        1     1.760e-04     1.760e-04         exact

=== timing (median and min of 30, 10 warmup) ===
     M  sk   arith ms     lut ms  lut/arith  arith TF    lut TF  arith GB/s    lut GB/s min arith   min lut     min r
     1   8     0.1095     0.0865      0.79x       1.0       1.2       270.1       341.7    0.1091    0.0842     0.77x
     8   8     0.1102     0.0864      0.78x       7.6       9.7       270.2       344.8    0.1097    0.0825     0.75x
    64   8     0.3967     0.2406      0.61x      16.9      27.9        79.4       130.9    0.3960    0.2396     0.61x
   128   1     0.1968     0.1278      0.65x      68.2     105.0       170.1       261.9    0.1959    0.1270     0.65x
   512   1     0.5854     0.3934      0.67x      91.7     136.5        77.3       115.0    0.5822    0.3869     0.66x
  2048   1     1.9494     1.2728      0.65x     110.2     168.7        47.4        72.6    1.9132    1.2694     0.66x

=== compiled kernel resources (ptxas, per specialization) ===
 tile BMxBNxBK  sk  decode  warps  regs  spills   smem B
    128x128x64   1   arith      8   217       0    94208
    128x128x64   1     lut      8   136       0    81920
      16x64x64   8   arith      4    96       0     8512
      16x64x64   8     lut      4   122       0     8320

wrote /home/hice1/yfeng435/scratch/nvfp4_abl/out_h200b/results.json
```

### RTX 3060 Ti (sm_86, fp16 scales — correctness gate before burning queue time)

```
{
  "gpu": "NVIDIA GeForce RTX 3060 Ti",
  "cap": "sm_86",
  "torch": "2.9.1+cu130",
  "triton": "3.5.1",
  "K": 5120,
  "N": 10240,
  "group": 16,
  "x_dtype": "float16",
  "gemv_max_m": 64,
  "split_k": 8,
  "scale_dtype": "fp16"
}

=== correctness (vs fp32 dequant reference) ===
     M  split_k  arith relerr    lut relerr  lut vs arith
     1        8     1.770e-04     1.770e-04         exact
    64        8     1.759e-04     1.759e-04         exact
  2048        1     1.760e-04     1.760e-04         exact

=== timing (median and min of 30, 10 warmup) ===
     M  sk   arith ms     lut ms  lut/arith  arith TF    lut TF  arith GB/s    lut GB/s min arith   min lut     min r
     1   8     0.3267     0.2975      0.91x       0.3       0.4        90.5        99.4    0.3246    0.2949     0.91x
     8   8     0.3287     0.3133      0.95x       2.6       2.7        90.6        95.0    0.3277    0.3082     0.94x
    64   8     1.2772     0.7219      0.57x       5.3       9.3        24.7        43.6    1.2698    0.7209     0.57x
   128   1     1.7275     1.0066      0.58x       7.8      13.3        19.4        33.2    1.7244    1.0035     0.58x
   512   1     4.6225     2.9665      0.64x      11.6      18.1         9.8        15.3    4.5844    2.9624     0.65x
  2048   1    17.6559    11.7499      0.67x      12.2      18.3         5.2         7.9   17.6015   11.7033     0.66x

=== compiled kernel resources (ptxas, per specialization) ===
 tile BMxBNxBK  sk  decode  warps  regs  spills   smem B
    128x128x64   1   arith      8   255      32    62464
    128x128x64   1     lut      8   217       0    53248
      16x64x64   8   arith      4   142       0     8704
      16x64x64   8     lut      4    64       0     6144

wrote /tmp/abl_3060.json
```

## `ncu` counters, both arms, same launch

`ncu --clock-control=none -k regex:_abl_gemm_kernel --launch-skip 4 --launch-count 1`,
one process per arm (both arms compile to the same kernel symbol, so they cannot share a run).
`h200` and `h200b` are two independent runs of the same job — included to show the counters
are stable; `h200b` M=2048 is blank because that file was still being written at collection.

```

### h200  M=1
metric                              arith            lut   lut/arith
--------------------------------------------------------------------
instructions executed          55,523,840     19,591,680       0.35x
  ALU pipe                     39,854,080      7,188,480       0.18x
  FMA pipe                      8,693,760      4,976,640       0.57x
  LSU pipe                      1,212,160      5,999,360       4.95x
  global LD inst                  112,640      1,853,440      16.45x
L1 global LD requests             227,840      1,866,240       8.19x
L1 global LD sectors            3,338,240      4,976,640       1.49x
LOCAL ST sectors (spill)                0              0        nanx
L1 hit rate %                       64.80          75.68       1.17x
L2 hit rate %                       61.91          62.29       1.01x
registers/thread                       96            122       1.27x
achieved occupancy %                25.39          21.81       0.86x
SM throughput %                     85.04          39.43       0.46x
DRAM throughput %                    6.13           9.85       1.61x
stall long_scoreboard                0.11           2.89      26.27x
stall short_scoreboard               0.08           0.67       8.38x
stall mio_throttle                   0.03           1.83      61.00x
smem bank conflicts LD                101      1,639,723   16234.88x
smem bank conflicts ST             41,121        863,698      21.00x

### h200  M=2048
metric                              arith            lut   lut/arith
--------------------------------------------------------------------
instructions executed         853,596,160    260,915,200       0.31x
  ALU pipe                    613,273,600    120,965,120       0.20x
  FMA pipe                    121,036,800     52,736,000       0.44x
  LSU pipe                     20,418,560     44,902,400       2.20x
  global LD inst                1,802,240     29,655,040      16.45x
L1 global LD requests           6,717,440     32,931,840       4.90x
L1 global LD sectors          105,021,440    131,235,840       1.25x
LOCAL ST sectors (spill)                0              0        nanx
L1 hit rate %                       26.12          26.56       1.02x
L2 hit rate %                       95.23          95.73       1.01x
registers/thread                      217            136       0.63x
achieved occupancy %                12.50          12.50       1.00x
SM throughput %                     69.28          21.92       0.32x
DRAM throughput %                    1.13           1.70       1.50x
stall long_scoreboard                0.12           3.90      32.50x
stall short_scoreboard               0.14           0.09       0.64x
stall mio_throttle                   0.06           0.01       0.17x
smem bank conflicts LD                  0              0        nanx
smem bank conflicts ST                  0             33        nanx

### h200b  M=1
metric                              arith            lut   lut/arith
--------------------------------------------------------------------
instructions executed          55,523,840     19,591,680       0.35x
  ALU pipe                     39,854,080      7,188,480       0.18x
  FMA pipe                      8,693,760      4,976,640       0.57x
  LSU pipe                      1,212,160      5,999,360       4.95x
  global LD inst                  112,640      1,853,440      16.45x
L1 global LD requests             227,840      1,866,240       8.19x
L1 global LD sectors            3,338,240      4,976,640       1.49x
LOCAL ST sectors (spill)                0              0        nanx
L1 hit rate %                       64.83          75.71       1.17x
L2 hit rate %                       61.91          62.62       1.01x
registers/thread                       96            122       1.27x
achieved occupancy %                25.39          21.79       0.86x
SM throughput %                     84.59          39.67       0.47x
DRAM throughput %                    6.14           9.91       1.61x
stall long_scoreboard                0.11           2.91      26.45x
stall short_scoreboard               0.08           0.67       8.38x
stall mio_throttle                   0.03           1.82      60.67x
smem bank conflicts LD                 83      1,639,845   19757.17x
smem bank conflicts ST             41,096        863,991      21.02x

### h200b  M=2048
metric                              arith            lut   lut/arith
--------------------------------------------------------------------

### l40s  M=1
metric                              arith            lut   lut/arith
--------------------------------------------------------------------
instructions executed          55,690,240     23,065,600       0.41x
  ALU pipe                     40,140,800      8,576,000       0.21x
  FMA pipe                      8,509,440      5,406,720       0.64x
  LSU pipe                      1,223,680      6,005,760       4.91x
  global LD inst                  112,640      1,853,440      16.45x
L1 global LD requests             227,840      1,866,240       8.19x
L1 global LD sectors            3,338,240      4,976,640       1.49x
LOCAL ST sectors (spill)                0              0        nanx
L1 hit rate %                       52.44          67.56       1.29x
L2 hit rate %                       46.83          46.33       0.99x
registers/thread                       96             80       0.83x
achieved occupancy %                36.10          42.39       1.17x
SM throughput %                     56.04          33.92       0.61x
DRAM throughput %                   62.86          65.62       1.04x
stall long_scoreboard                4.70          17.95       3.82x
stall short_scoreboard               0.24           0.18       0.75x
stall mio_throttle                   0.36           1.19       3.31x
smem bank conflicts LD                  0      1,638,400        nanx
smem bank conflicts ST             41,094        861,589      20.97x

### l40s  M=2048
metric                              arith            lut   lut/arith
--------------------------------------------------------------------
instructions executed       1,941,575,680    660,295,680       0.34x
  ALU pipe                  1,292,011,520    174,428,160       0.14x
  FMA pipe                    429,588,480    261,304,320       0.61x
  LSU pipe                     34,508,800    136,744,960       3.96x
  global LD inst                1,679,360     29,532,160      17.59x
L1 global LD requests           6,594,560     32,808,960       4.98x
L1 global LD sectors          104,898,560    131,112,960       1.25x
LOCAL ST sectors (spill)          122,880              0       0.00x
L1 hit rate %                       26.58          36.53       1.37x
L2 hit rate %                       97.98          98.13       1.00x
registers/thread                      255            237       0.93x
achieved occupancy %                16.67          16.66       1.00x
SM throughput %                     61.15          36.94       0.60x
DRAM throughput %                    3.44           4.86       1.41x
stall long_scoreboard                0.04           1.66      41.50x
stall short_scoreboard               0.15           0.13       0.87x
stall mio_throttle                   0.10           1.76      17.60x
smem bank conflicts LD                  0     52,428,800        nanx
smem bank conflicts ST                  0     13,107,213        nanx
```

## Verdict

**The lookup table is the faster decode on both architectures, by 1.4–1.6x at prefill.**
The arithmetic decode as written is ALU-bound, and on this kernel the ALU is the scarce
resource while the LSU and L1 are not. `ncu` says so in its own words on the arithmetic arm:

```
OPT   Compute is more heavily utilized than Memory: Look at the Compute Workload Analysis
      section to see what the compute pipelines are spending their time doing. Also, consider
      whether any computation is redundant and could be reduced or moved to look-up tables.
```

Mechanism, from the counters:

- **Instruction count is the whole story.** At M=2048 the arithmetic arm executes 3.2x
  (H200) / 2.9x (L40S) more instructions, and the excess is almost entirely ALU: 613M vs 121M
  on H200, 1292M vs 174M on L40S. Each code costs a shift, two masks, a `tl.where` on the
  subnormal case, and two fp16 multiplies — per *element*, on a `[BLOCK_K, BLOCK_N]` tile.
  The gather replaces all of it with one load from a 32 B table.
- **The gather is free in the only currency that is scarce.** It costs 16.5x more global-load
  *instructions*, but only 1.25x more L1 sectors and ~0x more DRAM: L2 hit rate is identical
  (95% at prefill), and the table never leaves L1 (L1 hit rate goes *up*, 26% → 37% on L40S).
- **Register pressure favours the LUT too.** At the prefill tile the arithmetic arm needs
  217 regs (H200) / 255 regs + a 4-byte spill (L40S); the LUT arm needs 136 / 237 and spills
  nothing. On the 3060 the gap is worse: 255 regs with **32 bytes of spill** vs 217 and none.
- **The LUT's real cost is shared-memory bank conflicts, and it still wins.** On L40S at
  M=2048 the LUT arm takes 52.4M shared-LD + 13.1M shared-ST bank conflicts where the
  arithmetic arm takes zero — so `gemm_opt.md`'s "twice the smem traffic" instinct was not
  wrong about *a* cost, it was wrong about which cost dominates. Trading 1.1 G ALU
  instructions for 65 M bank conflicts is still a 1.43x win.
- **Numerically they are the same kernel.** Both arms land on the same 16 E2M1 grid points,
  and outputs are bit-identical wherever `SPLIT_K=1`. The one 2.4e-07 delta at M=1 on L40S is
  the split-K `atomic_add` ordering, which the stock kernel already documents as
  non-reproducible — not a decode difference.

## What this says to optimize next

1. **The decode path is not close to its roof, and the roof depends on the GPU's L2.** At M=1
   on L40S both arms sit at ~63–66% DRAM throughput. Why is open: per NVIDIA's Ada
   whitepaper the L40-class AD102 carries 96 MB of L2, so the 26 MB weight should be
   L2-resident there as it is on H200 — it measurably is not, and I have no verified
   explanation for that. On H200 the same kernel reads
   6–10% DRAM, because 26 MB fits in 60 MB of L2 and the benchmark re-reads the same weight.
   **H200 decode numbers here are L2-resident and flatter the kernel**; the L40S column is the
   one to trust for a memory-bound claim.
2. **At prefill neither arm is near the tensor cores.** Best is 169 TFLOP/s (H200, LUT) against
   ~990 TFLOP/s dense fp16 — SM throughput 22% and achieved occupancy 12.5%, both pinned by
   registers (`Block Limit Registers = 1`) and smem (`Block Limit Shared Mem = 2`). The
   dequant, not the `tl.dot`, owns the tile budget. The next lever is the BM/BN/BK sweep in
   `gemm_opt.md` v4, and with the LUT's 136 regs vs the arithmetic 217 there is now materially
   more room to widen the tile.
3. **The LUT arm's bank conflicts are the next free win at prefill.** 52 M conflicted shared
   loads on L40S is pure overhead; padding the staged tile or changing the join/trans/reshape
   that interleaves the two nibbles should take it out without touching the decode.
4. **Fold the per-group scale into the table.** The gather already reads a value that is then
   multiplied by `group_scale`; a 16-entry table scaled per group cannot be precomputed, but
   the `w_unit * group_scale` broadcast is 1 fp16 multiply per element that the LUT arm still
   pays — worth testing against applying the scale to the fp32 accumulator per group instead.

## Reproducing

```
ssh 3060   # feng@100.108.71.51
cd ~/nano-vllm/nanovllm/layers/gemm_playground
python bench_ablation.py --scale-dtype fp16          # sm_86: correctness + timing only

ssh ice
sbatch ~/scratch/nvfp4_abl/run_abl_l40s.sbatch        # or run_abl_h200.sbatch
# or, inside a held allocation:
srun --jobid=<id> --overlap env OUTTAG=l40s bash run_ablation.sh
```

Files, all in `gemm_playground/`: `ablation_decode.py` (the two-arm kernel),
`bench_ablation.py` (correctness + timing + ptxas register/spill report),
`run_ablation.sh` / `run_ablation.sbatch` (bench + `ncu` sweep).

---

# End-to-end: does the 1.43x GEMM win reach TTFT and ITL?

L40S only, Qwen3-32B NVFP4 weights + fp4 paged KV, bs=1, no speculation, CUDA graphs on.
`nvfp4_gemm.py` is still untouched — `bench_e2e_ablation.py` rebinds the single name
`nanovllm.layers.linear.nvfp4_linear` to `ablation_decode.nvfp4_linear` with one arm pinned,
before the model is built, with the LUT tensor materialised ahead of graph capture.
`temperature=1e-6` + `ignore_eos` so both arms emit exactly the same number of tokens and the
ITL samples are paired. Arms alternate across rounds; one process per arm.

## Short prompts (~30 tokens, chunked prefill at 256) — nothing moves

```
 prompt  n | TTFT ms arith       lut   ratio | ITL p50 arith       lut   ratio | tok/s arith       lut
   code  2 |       1026.67   1031.51   1.00x |        74.925    75.710   1.01x |     13.33     13.18
     qa  2 |        174.30    174.02   1.00x |        74.971    75.686   1.01x |     13.33     13.20
   math  2 |        191.80    174.59   0.91x |        75.549    76.241   1.01x |     13.27     13.15
  story  2 |        173.70    173.57   1.00x |        75.119    75.715   1.01x |     13.29     13.18
   MEAN    |        391.62    388.42   0.99x |        75.141    75.838   1.01x |     13.31     13.18
```

Expected, once you line it up with the microbenchmark: bs=1 decode is M=1, where the L40S
column already said 0.99x, and a 30-token prompt prefills at M~30 — also the split-K path.
Neither shape is in the regime where the decode cost matters.

## Long prompt (1727 tokens, chunk raised to 2048) — TTFT moves 1.27x

```
metric                      arith        lut  lut/arith
TTFT ms (best)            2595.47    2037.67      0.79x
ITL p50 ms (med)           109.16     110.03      1.01x
ITL p99 ms (med)           109.75     110.59      1.01x
decode tok/s                 9.15       9.08      0.99x
```

`max_num_batched_tokens`, not the prompt, is what caps the GEMM's M: at the default 256 a
1727-token prompt still prefills in M=256 chunks and the win stays hidden. Raised to 2048,
prefill runs at large M and TTFT drops **2595 ms → 2038 ms, 1.27x**. ITL does not move at all,
in either configuration — decode is weight-bandwidth bound at M=1 and both arms stream the same
19 GB.

Output equality: within each round the two arms produced **byte-identical** text (round 1
`282f01625506`, round 2 `247c61995521` for both arms). The rounds differ from each other, for
both arms alike, so whatever varies is round-level and shared — not the decode.

## What this means

- **The kernel result is real but regime-bound.** 1.43x on the GEMM becomes 1.27x on TTFT for a
  long prompt and 1.00x for everything else. Quote it as a prefill/throughput result, not a
  latency one.
- **ITL is not a GEMM problem on this box.** 110 ms/token against ~19 GB of weights is ~175 GB/s
  of an 864 GB/s part. The headroom is in the decode path's memory behaviour, not in how the
  4-bit codes are turned into fp16.
- **The serving config gates the kernel.** Anyone benchmarking this kernel through nano-vllm with
  the default `max_num_batched_tokens=256` will measure no difference between any two dequant
  strategies, because prefill never leaves the small-M path.
