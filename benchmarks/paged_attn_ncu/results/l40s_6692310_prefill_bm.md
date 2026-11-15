# Paged attention prefill: CUDA query tile BM = 8 vs 32 vs 64 — L40S (ice job 6692310)

`nanovllm/layers/paged_attn_minimal.cu` (bf16 MMA) with `rows` consecutive query rows of one seq per CTA,
BM = rows × G (G = 8): BM 8 = rows 1 (padded to 16, the previous kernel), BM 32 = rows 4, BM 64 = rows 8.
Each K/V tile loaded into smem now serves every row of the CTA instead of being re-read from L2 per row.
Prefill only: Qwen3-32B attention layer (H=64, KVH=8, head_dim 128), fp4 KV + e4m3 scales, block 256,
1 seq, 2048 query rows over a 2048-token causal ctx — q/o `[2048, 64, 128]` bf16. Useful work = 68.7 GFLOP.

## Correctness — ALL PASS (vs torch reference, max error bound 2 bf16 ulps)

## Timing (cuda events, boost clocks, one layer)
| | Triton | CUDA BM 8 | CUDA BM 32 | CUDA BM 64 |
|---|---|---|---|---|
| prefill 2048 | 30.25 ms | 5.24 ms | 1.71 ms | 1.23 ms |
| CUDA/Triton | 1x | 0.17x | 0.06x | 0.04x |
| useful TFLOPS (of 362 bf16 TC) | 2.3 | 13.1 (3.6 %) | 40.2 (11.1 %) | 56.0 (15.5 %) |

## ncu (clocks locked to base 1.06 GHz, so durations exceed the event times)
| metric | BM 8 | BM 32 | BM 64 |
|---|---|---|---|
| duration | 11.45 ms | 3.78 ms | 2.76 ms |
| grid (blocks) | 16384 | 4096 | 2048 |
| registers / thread | 109 | 127 | 159 |
| smem / block | 23.3 KB | 27.7 KB | 36.4 KB |
| block limit: registers / smem | 4 / 4 | 4 / 3 | 3 / 2 |
| theoretical / achieved occupancy | 33.3 / 32.7 % | 25.0 / 23.9 % | 16.7 / 16.0 % |
| compute (SM) throughput | 64.7 % | 50.7 % | 36.3 % |
| memory throughput (SOL) | 40.6 % | 34.3 % | 27.7 % |
| L1/TEX cache throughput | 41.2 % | 36.6 % | 30.8 % |
| L2 cache throughput | 6.6 % | 5.1 % | 3.4 % |
| DRAM throughput | 0.48 % | 1.46 % | 1.91 % |
| L1 / L2 hit | 27.7 / 98.9 % | 32.5 / 95.8 % | 40.7 / 91.3 % |
| IPC active | 2.63 | 2.17 | 1.61 |

Raw `.ncu-rep` files stay on ice: `~/scratch/paged_attn_bench/job_6692310/benchmarks/paged_attn_ncu/out_NVIDIA_L40S_6692310/`.


## bench.txt
```
dev=NVIDIA L40S cap=(8, 9) torch=2.9.0a0+145a3a7bda.nv25.10 kv=fp4 scale=e4m3
Qwen3-32B attention layer: H=64 KVH=8 D=128 block=256
[unit cases vs torch reference, q bf16 — tests/test_paged_attn.py, head_dim 128]
  bf16      decode_gqa_d128  cuda max/mean=9.8e-04/9.8e-05  triton=8.5e-04/7.0e-05  cuda-vs-triton max=1.7e-03  ok
  fp4/f32   decode_gqa_d128  cuda max/mean=1.9e-03/1.7e-04  triton=1.7e-03/1.2e-04  cuda-vs-triton max=1.9e-03  ok
  fp4/e4m3  decode_gqa_d128  cuda max/mean=1.5e-03/1.0e-04  triton=1.5e-03/7.4e-05  cuda-vs-triton max=1.7e-03  ok
  bf16      varlen_gqa_d128  cuda max/mean=2.3e-03/1.5e-04  triton=2.3e-03/1.2e-04  cuda-vs-triton max=3.1e-03  ok
  fp4/f32   varlen_gqa_d128  cuda max/mean=2.7e-03/2.1e-04  triton=1.8e-03/1.5e-04  cuda-vs-triton max=3.7e-03  ok
  fp4/e4m3  varlen_gqa_d128  cuda max/mean=3.2e-03/1.6e-04  triton=3.2e-03/1.3e-04  cuda-vs-triton max=3.2e-03  ok
  bf16      decode_blk256    cuda max/mean=3.3e-03/3.6e-04  triton=3.3e-03/2.5e-04  cuda-vs-triton max=3.4e-03  ok
  fp4/f32   decode_blk256    cuda max/mean=2.3e-03/2.5e-04  triton=1.9e-03/1.5e-04  cuda-vs-triton max=3.9e-03  ok
  fp4/e4m3  decode_blk256    cuda max/mean=2.9e-03/3.6e-04  triton=2.9e-03/2.4e-04  cuda-vs-triton max=3.3e-03  ok

[prefill: 1 seq, 2048 rows over a 2048-token causal ctx, cuda BM = 1 rows x 8 heads = 8]
  vs torch ref (ctx=2048): cuda max/mean=2.3e-03/4.5e-05  triton=2.2e-03/3.7e-05  cuda-vs-triton max=4.4e-03  ok
  cuda-vs-triton max rel over all 1 launch(es): 4.4e-03; ref failures: 0
             total us  per launch us  x64 layers us  KV GB/s
  triton      30267.4       30267.39      1937113.0      0.1
  cuda         5236.7        5236.74       335151.1      0.5
  cuda/triton time = 0.17x

[prefill: 1 seq, 2048 rows over a 2048-token causal ctx, cuda BM = 4 rows x 8 heads = 32]
  vs torch ref (ctx=2048): cuda max/mean=2.7e-03/5.2e-05  triton=2.6e-03/4.3e-05  cuda-vs-triton max=5.2e-03  ok
  cuda-vs-triton max rel over all 1 launch(es): 5.2e-03; ref failures: 0
             total us  per launch us  x64 layers us  KV GB/s
  triton      30245.9       30245.89      1935736.8      0.1
  cuda         1710.1        1710.08       109445.1      1.4
  cuda/triton time = 0.06x

[prefill: 1 seq, 2048 rows over a 2048-token causal ctx, cuda BM = 8 rows x 8 heads = 64]
  vs torch ref (ctx=2048): cuda max/mean=2.3e-03/4.2e-05  triton=2.0e-03/3.4e-05  cuda-vs-triton max=4.2e-03  ok
  cuda-vs-triton max rel over all 1 launch(es): 4.2e-03; ref failures: 0
             total us  per launch us  x64 layers us  KV GB/s
  triton      30226.4       30226.43      1934491.7      0.1
  cuda         1225.7        1225.73        78446.6      1.9
  cuda/triton time = 0.04x

ALL PASS
```

## ncu_cuda_prefill_bm8.txt
```
[1444041] python3.12@127.0.0.1
  void paged_attn_kernel<128, 8, 1, 1, unsigned char>(Params<T5>) (2048, 8, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz         8.99
    SM Frequency                    Ghz         1.06
    Elapsed Cycles                cycle     12194009
    Memory Throughput                 %        40.61
    DRAM Throughput                   %         0.48
    Duration                         ms        11.45
    L1/TEX Cache Throughput           %        41.21
    L2 Cache Throughput               %         6.64
    SM Active Cycles              cycle  12023194.47
    Compute (SM) Throughput           %        64.72
    ----------------------- ----------- ------------

    OPT   Compute is more heavily utilized than Memory: Look at the Compute Workload Analysis section to see what the   
          compute pipelines are spending their time doing. Also, consider whether any computation is redundant and      
          could be reduced or moved to look-up tables.                                                                  

    Section: Compute Workload Analysis
    -------------------- ----------- ------------
    Metric Name          Metric Unit Metric Value
    -------------------- ----------- ------------
    Executed Ipc Active   inst/cycle         2.63
    Executed Ipc Elapsed  inst/cycle         2.59
    Issue Slots Busy               %        64.72
    Issued Ipc Active     inst/cycle         2.63
    SM Busy                        %        64.72
    -------------------- ----------- ------------

    INF   ALU is the highest-utilized pipeline (55.5%) based on elapsed cycles in the workload, taking into account the 
          rates of its different instructions. It executes integer and logic operations. It is well-utilized, but       
          should not be a bottleneck.                                                                                   

    Section: Memory Workload Analysis
    -------------------------------------- ----------- ------------
    Metric Name                            Metric Unit Metric Value
    -------------------------------------- ----------- ------------
    Local Memory Spilling Requests                                0
    Local Memory Spilling Request Overhead           %      no data
    Memory Throughput                          Gbyte/s         4.14
    Mem Busy                                         %        39.10
    Max Bandwidth                                    %        40.61
    L1/TEX Hit Rate                                  %        27.69
    L2 Persisting Size                           Mbyte        18.87
    L2 Compression Success Rate                      %            0
    L2 Compression Ratio                                          0
    L2 Compression Input Sectors                sector            0
    L2 Hit Rate                                      %        98.92
    Mem Pipes Busy                                   %        40.61
    -------------------------------------- ----------- ------------

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                  16384
    Registers Per Thread             register/thread             109
    Shared Memory Configuration Size           Kbyte          102.40
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block       Kbyte/block           23.30
    # SMs                                         SM             142
    Stack Size                                                  1024
    Threads                                   thread         2097152
    # TPCs                                                        71
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                               28.85
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block            4
    Block Limit Shared Mem                block            4
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           16
    Theoretical Occupancy                     %        33.33
    Achieved Occupancy                        %        32.67
    Achieved Active Warps Per SM           warp        15.68
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 66.67%                                                                                    
          The 4.00 theoretical warps per scheduler this kernel can issue according to its occupancy are below the       
          hardware maximum of 12. This kernel's theoretical occupancy (33.3%) is limited by the number of required      
          registers, and the required amount of shared memory.                                                          

```

## ncu_cuda_prefill_bm32.txt
```
[1444268] python3.12@127.0.0.1
  void paged_attn_kernel<128, 8, 4, 1, unsigned char>(Params<T5>) (512, 8, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz         8.99
    SM Frequency                    Ghz         1.06
    Elapsed Cycles                cycle      4021664
    Memory Throughput                 %        34.30
    DRAM Throughput                   %         1.46
    Duration                         ms         3.78
    L1/TEX Cache Throughput           %        36.64
    L2 Cache Throughput               %         5.13
    SM Active Cycles              cycle   3738940.40
    Compute (SM) Throughput           %        50.74
    ----------------------- ----------- ------------

    OPT   This workload exhibits low compute throughput and memory bandwidth utilization relative to the peak           
          performance of this device. Achieved compute throughput and/or memory bandwidth below 60.0% of peak           
          typically indicate latency issues. Look at Scheduler Statistics and Warp State Statistics for potential       
          reasons.                                                                                                      

    Section: Compute Workload Analysis
    -------------------- ----------- ------------
    Metric Name          Metric Unit Metric Value
    -------------------- ----------- ------------
    Executed Ipc Active   inst/cycle         2.17
    Executed Ipc Elapsed  inst/cycle         2.03
    Issue Slots Busy               %        50.74
    Issued Ipc Active     inst/cycle         2.17
    SM Busy                        %        50.74
    -------------------- ----------- ------------

    INF   ALU is the highest-utilized pipeline (42.8%) based on elapsed cycles in the workload, taking into account the 
          rates of its different instructions. It executes integer and logic operations. It is well-utilized, but       
          should not be a bottleneck.                                                                                   

    Section: Memory Workload Analysis
    -------------------------------------- ----------- ------------
    Metric Name                            Metric Unit Metric Value
    -------------------------------------- ----------- ------------
    Local Memory Spilling Requests                                0
    Local Memory Spilling Request Overhead           %      no data
    Memory Throughput                          Gbyte/s        12.58
    Mem Busy                                         %        31.73
    Max Bandwidth                                    %        34.30
    L1/TEX Hit Rate                                  %        32.50
    L2 Persisting Size                           Mbyte        18.87
    L2 Compression Success Rate                      %            0
    L2 Compression Ratio                                          0
    L2 Compression Input Sectors                sector            0
    L2 Hit Rate                                      %        95.84
    Mem Pipes Busy                                   %        34.30
    -------------------------------------- ----------- ------------

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   4096
    Registers Per Thread             register/thread             127
    Shared Memory Configuration Size           Kbyte          102.40
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block       Kbyte/block           27.65
    # SMs                                         SM             142
    Stack Size                                                  1024
    Threads                                   thread          524288
    # TPCs                                                        71
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                9.62
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block            4
    Block Limit Shared Mem                block            3
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp           12
    Theoretical Occupancy                     %           25
    Achieved Occupancy                        %        23.86
    Achieved Active Warps Per SM           warp        11.45
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 75%                                                                                       
          The 3.00 theoretical warps per scheduler this kernel can issue according to its occupancy are below the       
          hardware maximum of 12. This kernel's theoretical occupancy (25.0%) is limited by the required amount of      
          shared memory.                                                                                                

```

## ncu_cuda_prefill_bm64.txt
```
[1444495] python3.12@127.0.0.1
  void paged_attn_kernel<128, 8, 8, 1, unsigned char>(Params<T5>) (256, 8, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.9
    Section: GPU Speed Of Light Throughput
    ----------------------- ----------- ------------
    Metric Name             Metric Unit Metric Value
    ----------------------- ----------- ------------
    DRAM Frequency                  Ghz         8.99
    SM Frequency                    Ghz         1.06
    Elapsed Cycles                cycle      2941886
    Memory Throughput                 %        27.73
    DRAM Throughput                   %         1.91
    Duration                         ms         2.76
    L1/TEX Cache Throughput           %        30.77
    L2 Cache Throughput               %         3.41
    SM Active Cycles              cycle   2648024.37
    Compute (SM) Throughput           %        36.33
    ----------------------- ----------- ------------

    OPT   This workload exhibits low compute throughput and memory bandwidth utilization relative to the peak           
          performance of this device. Achieved compute throughput and/or memory bandwidth below 60.0% of peak           
          typically indicate latency issues. Look at Scheduler Statistics and Warp State Statistics for potential       
          reasons.                                                                                                      

    Section: Compute Workload Analysis
    -------------------- ----------- ------------
    Metric Name          Metric Unit Metric Value
    -------------------- ----------- ------------
    Executed Ipc Active   inst/cycle         1.61
    Executed Ipc Elapsed  inst/cycle         1.45
    Issue Slots Busy               %        36.33
    Issued Ipc Active     inst/cycle         1.61
    SM Busy                        %        36.33
    -------------------- ----------- ------------

    INF   ALU is the highest-utilized pipeline (29.9%) based on elapsed cycles in the workload, taking into account the 
          rates of its different instructions. It executes integer and logic operations. It is well-utilized, but       
          should not be a bottleneck.                                                                                   

    Section: Memory Workload Analysis
    -------------------------------------- ----------- ------------
    Metric Name                            Metric Unit Metric Value
    -------------------------------------- ----------- ------------
    Local Memory Spilling Requests                                0
    Local Memory Spilling Request Overhead           %      no data
    Memory Throughput                          Gbyte/s        16.52
    Mem Busy                                         %        23.98
    Max Bandwidth                                    %        27.73
    L1/TEX Hit Rate                                  %        40.71
    L2 Persisting Size                           Mbyte        18.87
    L2 Compression Success Rate                      %            0
    L2 Compression Ratio                                          0
    L2 Compression Input Sectors                sector            0
    L2 Hit Rate                                      %        91.25
    Mem Pipes Busy                                   %        27.73
    -------------------------------------- ----------- ------------

    Section: Launch Statistics
    -------------------------------- --------------- ---------------
    Metric Name                          Metric Unit    Metric Value
    -------------------------------- --------------- ---------------
    Block Size                                                   128
    Function Cache Configuration                     CachePreferNone
    Grid Size                                                   2048
    Registers Per Thread             register/thread             159
    Shared Memory Configuration Size           Kbyte          102.40
    Driver Shared Memory Per Block       Kbyte/block            1.02
    Dynamic Shared Memory Per Block       byte/block               0
    Static Shared Memory Per Block       Kbyte/block           36.35
    # SMs                                         SM             142
    Stack Size                                                  1024
    Threads                                   thread          262144
    # TPCs                                                        71
    Enabled TPC IDs                                              all
    Uses Green Context                                             0
    Waves Per SM                                                7.21
    -------------------------------- --------------- ---------------

    Section: Occupancy
    ------------------------------- ----------- ------------
    Metric Name                     Metric Unit Metric Value
    ------------------------------- ----------- ------------
    Block Limit SM                        block           24
    Block Limit Registers                 block            3
    Block Limit Shared Mem                block            2
    Block Limit Warps                     block           12
    Theoretical Active Warps per SM        warp            8
    Theoretical Occupancy                     %        16.67
    Achieved Occupancy                        %        15.97
    Achieved Active Warps Per SM           warp         7.67
    ------------------------------- ----------- ------------

    OPT   Est. Local Speedup: 83.33%                                                                                    
          The 2.00 theoretical warps per scheduler this kernel can issue according to its occupancy are below the       
          hardware maximum of 12. This kernel's theoretical occupancy (16.7%) is limited by the required amount of      
          shared memory.                                                                                                

```
