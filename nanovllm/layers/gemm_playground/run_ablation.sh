#!/bin/bash
# LUT vs arithmetic E2M1 decode: timing + ncu, both arms, on whatever GPU the caller's
# allocation holds. Run it inside a held job:
#   srun --jobid=<id> --overlap --gres=gpu:l40s:1 bash run_ablation.sh
# or submit run_ablation.sbatch standalone.
set -o pipefail
WORK=${WORK:-/home/hice1/yfeng435/scratch/nvfp4_abl}
OUT=$WORK/out; mkdir -p "$OUT"; cd "$WORK" || exit 1
module load pytorch/25.10
export TRITON_CACHE_DIR=$WORK/triton_cache; mkdir -p "$TRITON_CACHE_DIR"
RUN="apptainer exec --nv --cleanenv -B /storage
 --env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}
 --env TRITON_CACHE_DIR=${TRITON_CACHE_DIR}
 --env TRITON_LIBCUDA_PATH=/.singularity.d/libs
 --env LD_LIBRARY_PATH=/.singularity.d/libs:/usr/local/cuda/compat/lib:/usr/local/cuda/lib64
 $PYTORCH_25_10_SIF"

echo "=== $(hostname)  $(date) ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.sm --format=csv,noheader

echo; echo "########## TIMING (both arms, M sweep) ##########"
$RUN python bench_ablation.py --out "$OUT/results.json" 2>&1 | tee "$OUT/bench.txt"

# Both arms compile to the same kernel symbol; they are told apart by running one per process.
SEC="--section SpeedOfLight --section Occupancy --section LaunchStats --section InstructionStats
 --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section SchedulerStats
 --section WarpStateStats"

for mode in arith lut; do
  for m in 1 64 2048; do
    echo; echo "########## NCU sections  decode=$mode  M=$m ##########"
    $RUN ncu --clock-control=none --target-processes all -k regex:_abl_gemm_kernel \
      --launch-skip 4 --launch-count 1 $SEC \
      python bench_ablation.py --single --mode $mode --m $m --reps 8 2>&1 \
      | tee "$OUT/ncu_${mode}_m${m}.txt"
  done
done

# The counters that actually separate an ALU decode from a gather decode:
#   pipe mix (alu vs lsu vs fma), global-load instructions and their L1 sectors/hit rate,
#   LOCAL traffic (register spills -- the arithmetic arm spills at the prefill tile),
#   shared bank conflicts, and the stall reasons a data-dependent gather shows up in
#   (mio_throttle, short_scoreboard) vs the ones a DRAM-bound stream shows up in
#   (long_scoreboard).
MET="launch__registers_per_thread,\
smsp__inst_executed.sum,\
smsp__inst_executed_pipe_alu.sum,\
smsp__inst_executed_pipe_fma.sum,\
smsp__inst_executed_pipe_lsu.sum,\
smsp__inst_executed_op_global_ld.sum,\
smsp__inst_executed_op_shared_ld.sum,\
smsp__inst_executed_op_shared_st.sum,\
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,\
l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum,\
l1tex__t_sector_hit_rate.pct,\
lts__t_sector_hit_rate.pct,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio,\
smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio"

for mode in arith lut; do
  for m in 1 2048; do
    echo; echo "########## NCU metrics  decode=$mode  M=$m ##########"
    $RUN ncu --clock-control=none --target-processes all -k regex:_abl_gemm_kernel \
      --launch-skip 4 --launch-count 1 --metrics "$MET" \
      python bench_ablation.py --single --mode $mode --m $m --reps 8 2>&1 \
      | tee "$OUT/metrics_${mode}_m${m}.txt"
  done
done

echo; echo "########## DONE $(date) ##########"; ls -l "$OUT"
