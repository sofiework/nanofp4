#!/bin/bash
# Inside an H100 holder job:  srun --jobid=<id> --overlap bash run_attn_opt.sh [ncu tag ...]
set -o pipefail
WORK=/home/hice1/yfeng435/scratch/attn_qsmem
cd "$WORK" || exit 1
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | sed 's/NVIDIA //; s/ .*//')
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
module load pytorch/25.10
RUN="apptainer exec --nv --cleanenv -B /storage -B /home/hice1/yfeng435
     --env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}
     --env LD_LIBRARY_PATH=/.singularity.d/libs:/usr/local/cuda/compat/lib:/usr/local/cuda/lib64
     $PYTORCH_25_10_SIF"
echo "=== node $(hostname) $(date) $GPU sm_$ARCH ==="
if [ "$1" = ncu ]; then
  shift
  for tag in "$@"; do
    $RUN ncu --clock-control none --profile-from-start off --set detailed --section WarpStateStats --section SourceCounters --section InstructionStats --section SchedulerStats --import-source yes -k regex:"attn_prefill_kernel" -f \
        -o $WORK/attn_prefill_2048_qsmem_${tag}_${GPU,,} python bench_attn_opt.py --ncu $tag 2>&1 | grep -E "Report|rror"
  done
else
  [ -f fp4_attn.so ] || $RUN bash -c "cd '$WORK' && PY=python ARCH=$ARCH bash build_attn_qsmem.sh" > build.txt 2>&1
  $RUN bash -c "cd '$WORK' && PY=python ARCH=$ARCH bash build_attn_opt.sh $*" 2>&1 | grep -vi warn
  $RUN python bench_attn_opt.py 2>&1 | grep -vi warn
fi
echo "=== done $(date) ==="
