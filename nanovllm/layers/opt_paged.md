> (guidence for writing agent, you should keep edit minimal, avoid changing user's words or write extra stuff that you are not asked to; you may be ask to foramtting the file, or fill up something (where the user marked by "..."), etc.)
>
> (guidence for benchmarking agent, there's guidence in [**benchmark...**] for you, you should read the whole file to find out at each step what's included and what's not, and you should always report to me the benchmark result in two sides: one is show whats improved from last step, second is whats the problem that should further optimized, give me the result IN CHAT!! DON'T write in the file)

# Paged Attn kernel optimization

## motivation

Running Qwen3-32B on 4090 is very tight in memory, quantizing KV cache can allow longer max sequence length, with more KV block allocation. And dequantize KV back to bf16 for computation fused in kernel.

for 4090 memory size of ~24 GB:

- **model parameter:**
  - 19.26 GB (fp4 weights 14.53 + e4m3 scales 1.82 + bf16 embed 1.45 + bf16 lm_head 1.45)
- **activation** (consider layer's peak, grow linearly with ctx_len):
  - **input + residual + intermediate** - gate_up ffn
  - ctx_len 2048 * up 51200 * 2B = ~0.5 GB
- **cuda estimate:**
  - ~1.5 GB (context + CUDA graph pool)

so left ~2.7GB

- **kv cache:** ~2.0 GB,
  - each kv cache for all layers, all heads is
  - 64 layers * 8 kvh * 128 d * 2 (K,V) * (0.5B fp4 + 1B /16 scale) = **72 KB/token**
- which is about ~30k max_context_length (measured ~15k at 0.9 mem util)


## optimization goal

To achieve peak SM(compute) throughput,

**arithmetic intensity:**

| phase   | arithmetic intensity | shape                                  | bound         |
|---------|----------------------|----------------------------------------|---------------|
| prefill | ~2300 FLOP/B         | M=2048, Qwen3-32B qkv K=5120 N=10240   | compute bound |
| decode  | ~3.6 FLOP/B          | batch=seqlen=1                         | DRAM bound    |

since 4090's tensor core ridge point is ~164 FLOP/B (for bf16 computation and fp32 accumulation),
so we should aim for peak SM throughput for prefill and DRAM throughput for decode.


---

## naive version

**Setup:**

- model: qwen3-32B
- prefill:
  - batch = 32
  - context_len = 2048
  - max_num_batched_tokens = 2048 (chunked prefill)
- decode:
  - batch = 1
  - max_context_len = 1024 / 2048 / 4096
- kernel: BM=rows 4 * 8, BN=32
  - num_warps = 4

**launch grid:**

```
grid =
    gridDim.x = Nq (prefill) / 1 (decode)
    gridDim.y = qheads

block =
    blockDim.x = 128
```

**optimization:**

- smem tiling
- apply E4M3 per-group scale to weight (weight in fp16)
- use tensor-core MMA and accumulate (in fp32, on reg)
- online softmax, normalize accumulator O at write back
- (didn't apply fp32 global scale, two options in production: one is offline training global scale; second is dropping the global scale)


## v1 - GQA, BM=row * groups (increase blocksize)

**launch grid:**

```
grid =
    gridDim.x = ceil(Nq / rows) (prefill) / 1 (decode)
    gridDim.y = KVH

block =
    blockDim.x = 128
```

**problem:**

- [BM=8, d=128]
  - With model's qheads=64, kheads=vheads=8, if do MHA per qhead, same kvh is loaded 8 more times, with GQA per kvh, same kvh loaded and reused for all qheads.
- [BM=8 * rows, d=128]
  - Futher, in prefill with row=1, per CTA q tile is padded to MMA's M=16, half is wasted, per CTA also load and dequantize the whole KV history for only 8 rows.

**optimization:**

- set q tile [BM=32 / 64, d=128]


## v2 - BM, BN sweep

**prefill:**

- BM = rows * 8 = 32 / 64
  - want larger BM to reuse kv
  - (limit by reg spill, accumulater reg grows linearly with BM)
- BN = 32 / 64
  - larger so more data to hide DRAM latency
  - smem limit, too big limit num_stages pipelined
  - reg limit (kv dequant reg, s/p grows with blocksize)
- warps = 4 / 8
  - larger warps can hide latency
  - but warps split in BM/wm * BN/wn, split BN causing cross-warp reduction
- Tested Best config: BM=32, BN=32, 4 warps

**decode:**

- BM = 8 (padded to 16)
  - fixed on 4090
- BN = 64 / 128
  - larger so more data to hide DRAM latency
  - limit by reg, smem
- warps = 4 / 8
  - larger warps can hide latency
  - but split BN can cause cross-warp reduction
- Tested Best config: BM=16, BN=64, 4 warps

**result - prefill**


## v3 - arithmetic dequant / LUT dequant

**problem - prefill**

![alt text](image.png)

At best config, ncu shows high SM thruput / low mem thruput, however inside compute statics, ALU util is high while tensor core is very low, reason through the bottleneck may be dequantization process.

So replace the arithmetic decoding with lookup table.

**result - prefill**

overall speedup 1.5x

- lower ALU util, higher tensor core util
- smem bound

The tradeoff is between num_warps (occupancy), BM (block size) and reg spill,

- split BN cause smem
- on triton, its nontrivial to control the layout to avoid bank conflict, nor force the how warp split in the block

**result - decode**


## v4 - 


## v3 - cuda graph

mixed batching:

- prefill use variable-length
- decode batch=1, so naturally cuda graph
  - (reduce launch overhead 64 layers * 10 kernels = 640 launches)


## 

for each tuneable knob, what does larger / smaller means

most intersting / challenging part (prefill and decode)
