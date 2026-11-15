#!/bin/bash
# Run inside an H100/H200 holder job:  srun --jobid=<id> --overlap bash run_attn_qsmem.sh [ncu]
# Builds for this card, checks + times attn_qsmem vs attn prefill, optional ncu (full set) of both.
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
$RUN bash -c "cd '$WORK' && PY=python ARCH=$ARCH bash build_attn_qsmem.sh" > build.txt 2>&1 || { cat build.txt; exit 1; }
grep -E "Compiling entry|registers|spill" build.txt | grep -B1 -A1 "attn_prefill_kernel\|attn_kernel" | grep -E "Function|registers|spill|entry"
$RUN python bench_attn_qsmem.py 2>&1 | grep -vi warn
if [ "$1" = ncu ]; then
  REP=$WORK/attn_prefill_2048_qsmem_vs_base_${GPU,,}
  $RUN ncu --profile-from-start off --set full --import-source yes -k regex:"attn_prefill_kernel|attn_kernel" -f \
      -o $REP python bench_attn_qsmem.py --ncu 2>&1 | grep -E "Report|rror"
fi
echo "=== done $(date) ==="
