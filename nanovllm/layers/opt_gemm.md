> (guidence for writing agent, you should keep edit minimal, avoid changing user's words or write extra stuff that you are not asked to; you may be ask to foramtting the file, or fill up something (where the user marked by "..."), etc.)
>
> (guidence for benchmarking agent, there's guidence in [**benchmark...**] for you, you should read the whole file to find out at each step what's included and what's not, and you should always report to me the benchmark result in two sides: one is show whats improved from last step, second is whats the problem that should further optimized, give me the result IN CHAT!! DON'T write in the file)

# GEMM kernel optimization

## motivation

The GEMM kernel is used for QKV merged projection, O projection, and FFN, since we need to fuse dequantization within the GEMM kernel, for nvfp4, its two-level scale (global and per-group).

## optimization goal

To achieve peak SM(compute) throughput,

**arithmetic intensity:**

| phase   | arithmetic intensity | shape                                  | bound         |
|---------|----------------------|----------------------------------------|---------------|
| prefill | ~2300 FLOP/B         | M=2048, Qwen3-32B qkv K=5120 N=10240   | compute bound |
| decode  | ~3.6 FLOP/B          | batch=seqlen=1                         | DRAM bound    |

since 4090's ridge point is ~164 FLOP/B (for bf16 computation and fp32 accumulation),
so we should aim for peak SM throughput for prefill and DRAM throughput for decode.

---

## naive version

**input:**

```
x         [M, K]
weight    [N, K]
W_scale   [N, K / 16]   (fp8 e4m3, one per 16-element group)
W_global  [N]
```

**launch grid:**

```
grid =
    blockIdx.x = N / BLOCK_N
    blockIdx.y = M / BLOCK_M
    blockIdx.z = 1

block =
    threadIdx.x = 128
```

**optimization:**

- smem tiling
- apply E4M3 per-group scale to weight (weight in fp16)
- use tensor-core MMA and accumulate (in fp32, on reg)
- apply fp32 global scale when write back to global

---

## v1 - merged QKV (host side)

**optimization:**

- we noticed for qwen3-32B, qheads = 64, kvheads = 8
- so kv projection's N=1024 is small, N / BN = 1024 / 64 = 16 CTAs << 128 SMs on 4090;
- while merged N gives 160 CTAs, fills all SMs

---


## v2 - split-K for decoding

**launch grid:**

```
grid =
    blockIdx.x = N / BLOCK_N
    blockIdx.y = M / BLOCK_M
    blockIdx.z = SPLIT_K (prefill=1)

block =
    threadIdx.x = 128
```

**problem:**

- the decoding should be DRAM bound, but DRAM achieved occupancy is now low (~9%) + <1 wave/SMs,
  since at M=1, launch ctas is too small to fill SMs, K is the only dim to parallel

**optimization:**

- instead of whole row block [BM, K], we split row block into [BM, BK]

**result:**

- increased decode batch=1 DRAM (40% - 60%), higher occ, and 1.3-1.5x speedup


---

## v3 - LUT / arithmetic E2M1 decoding

**problem:**



**optimization:**



**result:**

- [**benchmark: whats improved**]


---


## v4 - BM, BN, BK sweep

**optimization:**

prefill:
- min = 16 (mma.sync)
- smem(48KB)

decode:
- min = 16 (mma.sync)

limit: smem (48KB) - num_element=... * 4byte(fp16) < 48kb, so [BM, BN]max = ...
────────────────────────────────────────
limit: registers - per cta limit, 
what bounds it (BM=16, 4 warps): 8 fp32 accumulators per
16x16 fragment; at BM=16 a thread holds BN/64 fragments
decode numbers: BN=256 needs only 32 registers, far under
255, so this never limits decode
────────────────────────────────────────
limit: full SM
what bounds it (BM=16, 4 warps): at M=1 the CTA count is
(N/BN) × SPLIT_K, which must reach 128 SMs; also BK ×
SPLIT_K ≤ K
decode numbers: qkv (N=10240): BN ≤ 80 × SPLIT_K; o_proj
(N=5120): BN ≤ 40 × SPLIT_K; SPLIT_K=8 with K=5120
allows BK ≤ 640

**result:**

found optimal

```
BM =
BN =
BK =
```

---

## why Triton
- automate global load to register for mma.sync

- global load pipelining, overlap to hide latency

## optional - cuda to opt kernel


calculation - how much time does dequant a weight tile cost
block size[BK, BN] = [64, 128] (decode & prefill)
num_element_tile = weight BK * BN + groupscale BK/16 * BN = 8704

arith
per_tile time = 
    
    alu time: 8 OP/ele / 41.3 TOPS * num_element_tile = 2504 ns
    fma time: 5 FLOP/ele / 82.6 TFLOPS * num_element_tile = 416 ns

    total = alu + fma = 2920ns

LUT
per_tile time = 

    alu time: 1 op/ele / op/s * num_element_tile = 338 ns
    lsu time: 1 op/ele / op/s * num_element_tile = 229ns
    (LUT[ptr + code] load from L1/smem to reg)

    total = alu + lsu = 820ns

    con: 
        LUT[ptr + code] has data dependency with the actual data of weight tile, so triton can't pipeline the 


prefill TTFT / decode ITL theoritical peak calculation

e2e speedup