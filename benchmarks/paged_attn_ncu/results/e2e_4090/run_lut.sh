#!/bin/bash
cd ~/nano-vllm/benchmarks/paged_attn_ncu
export TRITON_CACHE_DIR=~/.triton_cache
PY=~/envs/nanovllm/bin/python M=/data/hf/Qwen3-32B_nvfp4
$PY bench_e2e_4090.py --mode prefill --gemm lut --model $M --out ~/e2e/prefill_lut.json > ~/e2e/prefill_lut.log 2>&1
$PY bench_e2e_4090.py --mode decode --gemm lut --ctx 1024 4096 16384 --util 0.95 --model $M --out ~/e2e/decode_lut.json > ~/e2e/decode_lut.log 2>&1
echo ALLDONE >> ~/e2e/decode_lut.log
