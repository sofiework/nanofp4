#!/bin/bash
# End-to-end TTFT/ITL ablation on L40S. Run inside a held allocation:
#   srun --jobid=<id> --overlap --cpus-per-task=8 bash run_e2e.sh [rounds] [max_tokens]
set -o pipefail
ROUNDS=${1:-2}
MAXTOK=${2:-256}
BASE=/home/hice1/yfeng435/scratch/nvfp4_e2e
OUT=$BASE/out; mkdir -p "$OUT"
MODEL=$BASE/Qwen3-32B_nvfp4
PLAY=$BASE/nano-vllm/nanovllm/layers/gemm_playground

module load pytorch/25.10
export TRITON_CACHE_DIR=$BASE/triton_cache; mkdir -p "$TRITON_CACHE_DIR"
# pylibs supplies transformers + xxhash, which the NGC image lacks; nano-vllm itself is on the path
# as a source tree rather than installed.
PYP=$BASE/pylibs:$BASE/nano-vllm
RUN="apptainer exec --nv --cleanenv -B /storage
 --env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}
 --env PYTHONPATH=$PYP
 --env TRITON_CACHE_DIR=${TRITON_CACHE_DIR}
 --env HF_HUB_OFFLINE=1
 --env TRITON_LIBCUDA_PATH=/.singularity.d/libs
 --env LD_LIBRARY_PATH=/.singularity.d/libs:/usr/local/cuda/compat/lib:/usr/local/cuda/lib64
 $PYTORCH_25_10_SIF"

echo "=== $(hostname) $(date) ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader

# Alternate the arms across rounds: if the node's clocks or neighbours drift, both arms eat it.
for r in $(seq 1 "$ROUNDS"); do
  for mode in arith lut; do
    echo; echo "########## E2E round $r  decode=$mode ##########"
    $RUN python "$PLAY/bench_e2e_ablation.py" --mode "$mode" --model "$MODEL" \
      --max-tokens "$MAXTOK" --out "$OUT/e2e_${mode}_r${r}.json" 2>&1 \
      | tee "$OUT/e2e_${mode}_r${r}.log"
  done
done
echo; echo "########## DONE $(date) ##########"; ls -l "$OUT"
