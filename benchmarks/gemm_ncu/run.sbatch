#!/bin/bash
#SBATCH --job-name=nvfp4_gemm_ncu
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=/home/hice1/yfeng435/logs/%x-%j.out
# L40S = sm_89 / AD102: the same Ada tensor cores as the 4090 this project targets.
set -o pipefail
WORK=/home/hice1/yfeng435/scratch/nvfp4_bench
OUT=$WORK/out
mkdir -p "$OUT"
cd "$WORK" || exit 1

module load cuda/12.6.1
module load pytorch/25.10
export CUDA_HOME="$(dirname "$(dirname "$(which nvcc)")")"
export TRITON_CACHE_DIR=$WORK/triton_cache
mkdir -p "$TRITON_CACHE_DIR"

echo "=== node $(hostname) ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
which nvcc ncu python3
nvcc --version | tail -1
python3 -c "import torch;print('torch', torch.__version__, 'cuda', torch.version.cuda)"
python3 -c "import triton;print('triton', triton.__version__)" || echo "NO TRITON"

echo
echo "########## 0. build the CUDA kernel (plain nvcc, no ninja) ##########"
PY=python3 ARCH=89 bash "$WORK/build.sh" 2>&1 | tee "$OUT/build.txt" || { echo "BUILD FAILED"; exit 1; }

echo
echo "########## 1. correctness + timing sweep ##########"
python3 bench_gemm.py --out "$OUT/results.json" --build-dir "$WORK/build" 2>&1 | tee "$OUT/bench.txt"

NCU_SECTIONS="--section SpeedOfLight --section Occupancy --section LaunchStats --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis"
run_ncu () {   # $1 impl   $2 M   $3 label
  echo
  echo "########## ncu: $3 ##########"
  ncu --target-processes all -k regex:nvfp4_gemm_kernel --launch-skip 4 --launch-count 1 \
      $NCU_SECTIONS \
      python3 bench_gemm.py --single --impl "$1" --m "$2" --reps 8 \
      --build-dir "$WORK/build" 2>&1 | tee "$OUT/ncu_$3.txt"
}

run_ncu cuda   2048 cuda_prefill_m2048
run_ncu triton 2048 triton_prefill_m2048
run_ncu cuda      1 cuda_decode_m1
run_ncu triton    1 triton_decode_m1

echo
echo "########## done -> $OUT ##########"
ls -l "$OUT"
