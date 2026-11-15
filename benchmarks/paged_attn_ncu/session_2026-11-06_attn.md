# Session 2026-11-06 — fp4 paged attention: prefill Q-smem kernel, register trims, decode kernel

## 1. Prefill design (from first principles)

Old `attn.cu` prefill: warps split the KV range, every warp holds the same 16 Q rows on reg → each decoded K/V
fragment feeds 1 mma → ALU-bound (H200: 53% ALU, 8.9% tensor).

New algo (`attn_qsmem.cu`), BM = 8 query rows × 8 GQA heads = 64, BN = 64, 4 warps:

1. Stage Q tile [BM, d] → smem (permuted k order of the fp4 K bytes, chunk ^= row % 8 → conflict-free `ldmatrix.x4`).
2. Per KV tile:
   - **QK**: warps split BN tokens (BN/4 each); K fragment dequantized once, mma with all 4 Q m-tiles.
   - **softmax**: row max reduced across warps through smem (m shared), P = exp(S − m) → smem [BM, BN] (swizzled),
     l kept as a per-warp partial on reg, rescaled each tile with alpha = exp(m_old − m_new).
   - **PV**: warps split d (d/4 each); V fragment dequantized once, mma with all 4 P m-tiles; O [BM, d/4] complete on reg
     (no O reduction).
3. End: one cross-warp sum of l, normalize O, write back.

Key conclusions:
- d-split PV needs no O reduction; splitting PV by tokens = split-K → 32 KB O smem RMW per tile (FA1's mistake, FA2 split Q).
- m needs a cross-warp reduce every tile; l only once at the end.
- Causal mask only on diagonal tiles (`(tile+1)·BN ≤ ctx_min` → skip compare).
- ctx packed: rows are consecutive tokens of one seq → `ctx = ctx_min + row` (−7 regs).
- KV fetch: register double buffer vs 2-stage cp.async smem ring (V chunk ^= tok/2 % 4).

## 2. Prefill results

| prefill 2048, batch 1 | old `attn.cu` | Q-smem (reg KV) | Q-smem (smem ring KV) |
|---|---|---|---|
| H100 | 1259 µs, 54.6 TFLOPS | **538 µs, 127.8 TFLOPS** | — |
| 4090 | 1048 µs, 66.0 TFLOPS | 592 µs, 116.2 TFLOPS | **578 µs, 118.9 TFLOPS** |
| regs (4090) | 175 | 218 | 225 |

All match the torch reference (max abs err ≈ 0.017 / 0.014, same as old).

H100 ncu (reg-KV version): tensor 20.8% (was 8.9%), ALU 38.8%, LSU 30%, issue 50%, 235 regs → 2 CTAs = 8 warps/SM,
top stalls wait / short scoreboard → latency + instruction bound.

### Register-trim sweep (RTX PRO 6000 MIG 2g slice — no H100 free; relative numbers only)

| variant | regs sm_120 / sm_90 | CTAs/SM | µs | inst | LSU % |
|---|---|---|---|---|---|
| base (no trim) | 218 / 240 | 2 | **599** | 239M | 56 |
| all (m smem + l smem + scalars + BN 32) | 156 / 126 | 3 | 699 | 293M | 76 |
| m smem only | 204 / 168 | 2 | 608 | 251M | 59 |
| scalars only | 199 / 228 | 2 | 602 | — | — |
| l smem only | 203 / 233 | 2 | 651 | — | — |
| BN 32 only | 168 / 160 | 3 | 635 | 286M | 65 |

Occupancy 16.6% → 24.5% did not pay: BN 32 halves Q-fragment reuse (1 mma per `ldmatrix`), l-in-smem adds per-tile
shfl + RMW → LSU-bound. m-smem + scalars are ~free; m-smem alone reaches 168 regs on sm_90 (3 CTAs) — untested on H100.

## 3. Decode (Nq = 1 per seq)

Diff vs prefill: split-KV across CTAs; M = 8 padded to one m16 tile (rows 8–15 Q = 0); Q on reg (32 regs, one m-tile,
no reuse to gain); V rows loaded coalesced by the whole block and parked in shared smem; larger BN (64/128); mask only the
ragged split tail; merge fused into the last block (atomic counter per (seq, kv head), self-resetting).
Decode is DRAM-bound (~28 flop/B ≪ 4090 ridge ~165) → the lever is bytes in flight.

| decode batch 1, 4090 | old (32 splits + merge kernel) | new BN 128 (best splits) |
|---|---|---|
| ctx 4096 | 12.4 µs, 382 GB/s | **11.1 µs, 424 GB/s** (16) |
| ctx 16384 | **23.4 µs, 807 GB/s** | 25.7 µs, 733 GB/s (32) |
| ctx 32768 | 39.6 µs, 954 GB/s | 39.7 µs, 952 GB/s (32) |

Correct (err 0.0067 vs torch at splits 1/4/32, same as old). BN 128 > BN 64; 16–32 splits best.
ncu (ctx 16K, BN 128, 32 splits): DRAM 50%, 256 CTAs = 0.67 waves, 139 regs → 3 CTAs/SM, achieved occupancy 15.7%,
top stall long scoreboard, no eligible warp 67% → not enough bytes in flight (1 tile ahead, issued after a sync).
Next: multi-stage cp.async KV ring (2–4 tiles ahead) and/or more CTAs per wave.

## 4. Files

3060 `~/nano-vllm` (copied, nothing compiled on the 3060):
- `benchmarks/paged_attn_ncu/`: `attn_qsmem.cu` (prefill, smem-ring KV), `attn_qsmem_reg.cu` (prefill, reg KV),
  `attn_qsmem_opt.cu` (register-trim variants), `attn_decode.cu` (decode); build / bench / run scripts
  (`build_attn_qsmem.sh`, `build_attn_opt.sh`, `build_attn_ab.sh`, `build_attn_decode.sh`, `bench_attn_qsmem.py`,
  `bench_attn_opt.py`, `bench_attn_ab.py`, `bench_attn_decode.py`, `run_attn_qsmem.sh`, `run_attn_opt.sh`).
- `nanovllm/ncu/`: `attn_prefill_2048_qsmem_h100.ncu-rep`, `attn_prefill_2048_qsmem_base_rtxpro6000_mig.ncu-rep`,
  `attn_decode_ctx16k_bn128_split32_4090.ncu-rep`, plus the 3 reports moved out of `opt_loadreg/`
  (`attn_opt_loadreg_nov4_4090`, `gemm_opt_loadreg_nov4_4090`, `gemv_decode_qkv_splitk4_m1_m8_4090`).
- `nanovllm/layers/opt_loadreg/` cleaned to `gemm.cu`, `attn.cu`, `fp4_common.cuh`, `build.sh`, `cuda_reg_stack.py`
  (stale `.so` deleted — rebuild with `build.sh`). `opt_loadreg/attn.cu` is unchanged; new kernels not integrated yet.

Machines: 4090 now `ssh -p 22133 root@61.157.218.59` (`/root/attn_ab`); ice work dirs `~/scratch/attn_qsmem`
(sm_90 builds) and `~/scratch/attn_qsmem_sm120`. ice jobs: `hx00_hold` 6851527 (mine) and L40S 6847954 still pending.
