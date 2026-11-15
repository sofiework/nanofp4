#!/bin/bash
#SBATCH --job-name=paged_attn_ncu
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/home/hice1/yfeng435/logs/%x-%j.out
# paged-attn read, minimal CUDA (nanovllm/layers/paged_attn_minimal.cu) vs Triton (paged_attn.py):
# correctness + timing, then ncu on prefill (2048) and decode (bs=1 and 64, 1024 steps) for each kernel.
# Override the GPU at submit time: sbatch --gres=gpu:h100:1 --time=01:30:00 run.sbatch
# pytorch/25.10 is an Apptainer image carrying nvcc + ncu; entered with --cleanenv because the module
# env leaks host toolchain vars that break nvcc inside it (see gemm_playground/_prelude.sh).
set -o pipefail
WORK=/home/hice1/yfeng435/scratch/paged_attn_bench
# per-job snapshot of the sources: concurrent jobs on different GPUs must not share one paged_attn_cu.so
JOB=$WORK/job_${SLURM_JOB_ID}
mkdir -p "$JOB" && cp -r $WORK/nanovllm $WORK/tests $WORK/benchmarks "$JOB"/
DIR=$JOB/benchmarks/paged_attn_ncu
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
OUT=$DIR/out_${GPU}_${SLURM_JOB_ID}
mkdir -p "$OUT"
cd "$DIR" || exit 1

module load pytorch/25.10
export TRITON_CACHE_DIR=$WORK/triton_cache_$SLURM_JOB_ID
mkdir -p "$TRITON_CACHE_DIR"
RUN="apptainer exec --nv --cleanenv -B /storage -B /home/hice1/yfeng435
     --env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}
     --env TRITON_CACHE_DIR=${TRITON_CACHE_DIR}
     --env LD_LIBRARY_PATH=/.singularity.d/libs:/usr/local/cuda/compat/lib:/usr/local/cuda/lib64
     --env TRITON_LIBCUDA_PATH=/.singularity.d/libs
     $PYTORCH_25_10_SIF"

echo "=== node $(hostname) $(date) ==="
nvidia-smi --query-gpu=name,compute_cap,clocks.max.sm,memory.total,driver_version --format=csv
$RUN python -c "import torch, triton; print('torch', torch.__version__, torch.version.cuda, '| triton', triton.__version__)"
$RUN ncu --version | tail -1

echo; echo "########## build sm_${ARCH} ##########"
rm -f paged_attn_cu.so
$RUN bash -c "cd '$DIR' && PY=python ARCH=$ARCH bash build.sh" > "$OUT/build.txt" 2>&1
[ -f paged_attn_cu.so ] || { cat "$OUT/build.txt"; echo "BUILD FAILED"; exit 1; }
grep -B1 -E "registers" "$OUT/build.txt" | grep -A1 "paged_attn_kernelILi128ELi8ELb1Eh" | tail -1

echo; echo "########## correctness + timing ##########"
$RUN python bench_paged_attn_cu.py 2>&1 | grep -v -i warn | tee "$OUT/bench.txt"

SEC="--section SpeedOfLight --section Occupancy --section LaunchStats --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis"
for impl in cuda triton; do
  echo; echo "########## ncu: $impl prefill 2048 ##########"
  $RUN ncu --target-processes all -k regex:paged_attn_kernel --launch-skip 1 --launch-count 1 $SEC \
      -f -o "$OUT/ncu_${impl}_prefill" \
      python bench_paged_attn_cu.py --mode prefill --impl $impl --reps 1 > /dev/null 2>&1
  $RUN ncu -i "$OUT/ncu_${impl}_prefill.ncu-rep" 2>&1 | tee "$OUT/ncu_${impl}_prefill.txt"

  for bs in 1 64; do
    echo; echo "########## ncu: $impl decode bs=$bs, all 1024 steps (per-kernel summary) ##########"
    $RUN ncu --target-processes all -k regex:paged_attn_kernel --launch-skip 1 --launch-count 1024 $SEC \
        -f -o "$OUT/ncu_${impl}_decode_bs$bs" \
        python bench_paged_attn_cu.py --mode decode --impl $impl --batch $bs > /dev/null 2>&1
    $RUN ncu -i "$OUT/ncu_${impl}_decode_bs$bs.ncu-rep" --print-summary per-kernel 2>&1 | tee "$OUT/ncu_${impl}_decode_bs${bs}_summary.txt"
    echo; echo "########## ncu: $impl decode bs=$bs, last step (ctx=1025) detail ##########"
    $RUN ncu -i "$OUT/ncu_${impl}_decode_bs$bs.ncu-rep" --print-details all --launch-skip 1023 --launch-count 1 2>&1 \
        | tee "$OUT/ncu_${impl}_decode_bs${bs}_last.txt" | tail -120
  done
done
echo; echo "########## done -> $OUT $(date) ##########"; ls -l "$OUT"
