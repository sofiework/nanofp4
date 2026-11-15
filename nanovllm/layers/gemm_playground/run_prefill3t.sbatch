#!/bin/bash
#SBATCH --job-name=prefill3t
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:50:00
#SBATCH --output=/home/hice1/yfeng435/logs/%x-%j.out
# Prefill 3-way, all Triton: LUT vs arithmetic vs stock. split-K = 1 throughout.
#   srun --jobid=<id> --overlap bash run_prefill3t.sbatch
set -o pipefail
export WORK=/home/hice1/yfeng435/scratch/naive_bench
OUT=$WORK/out_p3t; mkdir -p "$OUT"; cd "$WORK" || exit 1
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
$RUN python bench_prefill3t.py --out "$OUT/results.json" 2>&1 | tee "$OUT/bench.txt"

SEC="--section SpeedOfLight --section Occupancy --section LaunchStats --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section SchedulerStats --section WarpStateStats --section InstructionStats"
MET="l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum,smsp__inst_executed_op_shared_ld.sum,smsp__inst_executed_op_shared_st.sum,smsp__sass_average_data_bytes_per_wavefront_mem_shared.pct,smsp__inst_executed.sum,smsp__sass_thread_inst_executed_op_integer_pred_on.sum"
for pair in "triton_lut _lut_gemm_kernel" "triton_nosplitk _nosplitk_gemm_kernel" "triton_splitk _nvfp4_gemm_kernel"; do set -- $pair
  echo; echo "########## NCU $1 prefill M=2048 ##########"
  $RUN ncu --clock-control=none --target-processes all -k regex:$2 --launch-skip 3 --launch-count 1 $SEC \
    python bench_prefill3t.py --mod $1 --single --m 2048 --reps 8 2>&1 | tee "$OUT/ncu_$1.txt"
  echo; echo "########## COUNTERS $1 ##########"
  $RUN ncu --clock-control=none --target-processes all -k regex:$2 --launch-skip 3 --launch-count 1 \
    --metrics "$MET" python bench_prefill3t.py --mod $1 --single --m 2048 --reps 8 2>&1 | tee "$OUT/cnt_$1.txt"
done
echo; echo "########## DONE ##########"; ls -l "$OUT"
