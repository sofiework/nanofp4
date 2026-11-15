#!/bin/bash
#SBATCH --job-name=triton_splitk
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/home/hice1/yfeng435/logs/%x-%j.out
# Triton split-K A/B on L40S (sm_89), mirror of run_splitk.sbatch. Also runnable in a held alloc:
#   srun --jobid=<id> --overlap bash run_triton_splitk.sbatch
set -o pipefail
export WORK=/home/hice1/yfeng435/scratch/naive_bench
OUT=$WORK/out_tsk; mkdir -p "$OUT"; cd "$WORK" || exit 1
module load pytorch/25.10
export TRITON_CACHE_DIR=$WORK/triton_cache; mkdir -p "$TRITON_CACHE_DIR"
RUN="apptainer exec --nv --cleanenv -B /storage
 --env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}
 --env TRITON_CACHE_DIR=${TRITON_CACHE_DIR}
 --env TRITON_LIBCUDA_PATH=/.singularity.d/libs
 --env LD_LIBRARY_PATH=/.singularity.d/libs:/usr/local/cuda/compat/lib:/usr/local/cuda/lib64
 $PYTORCH_25_10_SIF"
echo "=== $(hostname) ==="; nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader

echo; echo "########## TIMING ##########"
$RUN python bench_triton_splitk.py --out "$OUT/results.json" 2>&1 | tee "$OUT/bench.txt"

SEC="--section SpeedOfLight --section Occupancy --section LaunchStats --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section SchedulerStats --section WarpStateStats"
for pair in "triton_splitk _nvfp4_gemm_kernel" "triton_nosplitk _nosplitk_gemm_kernel"; do set -- $pair
  for m in 1 2048; do
    echo; echo "########## NCU $1 M=$m ##########"
    $RUN ncu --clock-control=none --target-processes all -k regex:$2 --launch-skip 3 --launch-count 1 $SEC \
      python bench_triton_splitk.py --mod $1 --single --m $m --reps 8 2>&1 | tee "$OUT/ncu_${1}_m${m}.txt"
  done
done

# shared-memory conflict counters, same metrics as the CUDA conflicts run
MET="l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum,smsp__inst_executed_op_shared_ld.sum,smsp__inst_executed_op_shared_st.sum,smsp__sass_average_data_bytes_per_wavefront_mem_shared.pct"
for pair in "triton_splitk _nvfp4_gemm_kernel 1" "triton_nosplitk _nosplitk_gemm_kernel 1"; do set -- $pair
  echo; echo "########## CONFLICTS $1 M=$3 ##########"
  $RUN ncu --clock-control=none --target-processes all -k regex:$2 --launch-skip 3 --launch-count 1 \
    --metrics "$MET" python bench_triton_splitk.py --mod $1 --single --m $3 --reps 8 2>&1 | tee "$OUT/conflicts_${1}_m${3}.txt"
done
echo; echo "########## DONE ##########"; ls -l "$OUT"
