#!/bin/bash
#SBATCH --job-name=splitk_gemm
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/home/hice1/yfeng435/logs/%x-%j.out
# split-K A/B on L40S (sm_89). Also runnable inside a held alloc:
#   srun --jobid=<id> --overlap bash run_splitk.sbatch
set -o pipefail
export WORK=/home/hice1/yfeng435/scratch/naive_bench ARCH=89
OUT=$WORK/out_sk; mkdir -p "$OUT"; cd "$WORK" || exit 1
module load pytorch/25.10
RUN="apptainer exec --nv --cleanenv -B /storage
 --env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}
 --env TRITON_LIBCUDA_PATH=/.singularity.d/libs
 --env LD_LIBRARY_PATH=/.singularity.d/libs:/usr/local/cuda/compat/lib:/usr/local/cuda/lib64
 $PYTORCH_25_10_SIF"
echo "=== $(hostname) ==="; nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader

for v in "splitk_gemm.cu splitk_cu" "nosplitk_gemm.cu nosplit_cu"; do set -- $v
  [ -f "$WORK/$2.so" ] || { echo "--- build $2 ---"
    $RUN bash -c "cd $WORK && SRC=$1 NAME=$2 PY=python ARCH=$ARCH bash build.sh" 2>&1 | tail -2; }
done

echo; echo "########## TIMING ##########"
$RUN python bench_splitk.py --out "$OUT/results.json" 2>&1 | tee "$OUT/bench.txt"

SEC="--section SpeedOfLight --section Occupancy --section LaunchStats --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section SchedulerStats --section WarpStateStats"
for pair in "splitk_cu nvfp4_gemm_kernel" "nosplit_cu nosplitk_gemm_kernel"; do set -- $pair
  for m in 1 2048; do
    echo; echo "########## NCU $1 M=$m ##########"
    $RUN ncu --clock-control=none --target-processes all -k regex:$2 --launch-skip 3 --launch-count 1 $SEC \
      python bench_splitk.py --mod $1 --single --m $m --reps 8 2>&1 | tee "$OUT/ncu_${1}_m${m}.txt"
  done
done
echo; echo "########## DONE ##########"; ls -l "$OUT"
