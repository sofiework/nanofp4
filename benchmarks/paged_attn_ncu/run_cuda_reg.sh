#!/bin/bash
# CUDA register-dequant stack on the 4090: 10-layer ncu (prefill prompt 2048, decode at ctx 16383), real-text sanity,
# 64-layer e2e (single 2048-token TTFT; decode ITL at ctx 16384, util 0.95). Logs in ~/e2e/cuda_*.
cd ~/nano-vllm/benchmarks/paged_attn_ncu
export TRITON_CACHE_DIR=~/.triton_cache
PY=~/envs/nanovllm/bin/python M=/data/hf/Qwen3-32B_nvfp4 NCU=/usr/local/cuda-12.4/bin/ncu R=~/nano-vllm/nanovllm/ncu
K='regex:gemm_prefill_kernel|gemv_fp4_mma|attn_kernel|merge_kernel'
for ph in prefill decode; do
  P=16320; [ $ph = prefill ] && P=2048
  echo 'C6#co' | sudo -S -E $NCU --profile-from-start off --clock-control none --set full -k "$K" -f \
    -o $R/e2e_cuda_reg_${ph}_10layers_4090 $PY ncu_e2e_4090.py --impl cuda --phase $ph --prompt $P --layers 10 \
    --model $M > ~/e2e/cuda_ncu_$ph.log 2>&1
  $PY ncu_e2e_table.py $R/e2e_cuda_reg_${ph}_10layers_4090.ncu-rep > ~/e2e/cuda_ncu_${ph}_table.md 2>&1
done
$PY sanity_cuda.py $M > ~/e2e/cuda_sanity.log 2>&1
$PY bench_e2e_4090.py --impl cuda --mode prefill --seqs 1 --reps 3 --model $M --out ~/e2e/cuda_prefill.json > ~/e2e/cuda_prefill.log 2>&1
$PY bench_e2e_4090.py --impl cuda --mode decode --ctx 16384 --util 0.95 --model $M --out ~/e2e/cuda_decode.json > ~/e2e/cuda_decode.log 2>&1
echo ALLDONE >> ~/e2e/cuda_decode.log
