#!/bin/bash
#SBATCH --job-name=naive_gemm
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/hice1/yfeng435/logs/%x-%j.out
set -o pipefail
export WORK=/home/hice1/yfeng435/scratch/naive_bench ARCH=89
source $WORK/_prelude.sh
echo; echo "########## correctness + timing ##########"
$RUN python bench_naive.py --out "$OUT/results_naive.json" 2>&1 | tee "$OUT/bench.txt"

SEC="--section SpeedOfLight --section Occupancy --section LaunchStats --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis"
for m in 2048 1; do
  lbl=$([ $m -eq 1 ] && echo decode_m1 || echo prefill_m2048)
  echo; echo "########## ncu: naive $lbl ##########"
  $RUN ncu --clock-control=none --target-processes all -k regex:naive_nvfp4_gemm_kernel \
      --launch-skip 2 --launch-count 1 $SEC \
      python bench_naive.py --single --m $m --reps 5 2>&1 | tee "$OUT/ncu_naive_$lbl.txt"
done
echo; echo "########## done ##########"; ls -l "$OUT"
