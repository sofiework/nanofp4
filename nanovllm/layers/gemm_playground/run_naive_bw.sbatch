#!/bin/bash
#SBATCH --job-name=naive_gemm_bw
#SBATCH --partition=ice-bw-gpu
#SBATCH --gres=gpu:rtx_pro_6000_blackwell:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/home/hice1/yfeng435/logs/%x-%j.out
# RTX PRO 6000 Blackwell (sm_120), MIG 2g.48gb slice. Algorithmic baseline -- the naive-vs-tiled
# ratios are architecture-independent; absolute numbers are not 4090/L40S comparable.
set -o pipefail
export WORK=/home/hice1/yfeng435/scratch/naive_bench_bw ARCH=120
source $WORK/_prelude.sh
echo; echo "########## correctness + timing (sm_120) ##########"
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
