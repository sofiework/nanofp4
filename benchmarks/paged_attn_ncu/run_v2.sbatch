#!/bin/bash
#SBATCH --job-name=pa_v2_sweep
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/home/hice1/yfeng435/logs/%x-%j.out
# opt_paged.md v2: BM/BN/num_warps sweep of paged_attn_triton.py -- kernel table, e2e Qwen3-32B TTFT/ITL, ncu.
set -o pipefail
J=/home/hice1/yfeng435/scratch/paged_attn_bench/opt_v2
DIR=$J/benchmarks/paged_attn_ncu
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | awk '{print $NF}')
OUT=$J/out_${GPU}_${SLURM_JOB_ID}; mkdir -p $OUT; cd $DIR
MODEL=/home/hice1/yfeng435/scratch/nvfp4_e2e/Qwen3-32B_nvfp4
module load pytorch/25.10
export TRITON_CACHE_DIR=$J/triton_cache_$SLURM_JOB_ID; mkdir -p $TRITON_CACHE_DIR
RUN="apptainer exec --nv --cleanenv -B /storage -B /home/hice1/yfeng435
     --env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}
     --env TRITON_CACHE_DIR=${TRITON_CACHE_DIR}
     --env PYTHONPATH=/home/hice1/yfeng435/scratch/nvfp4_e2e/pylibs:$J
     --env HF_HUB_OFFLINE=1
     --env LD_LIBRARY_PATH=/.singularity.d/libs:/usr/local/cuda/compat/lib:/usr/local/cuda/lib64
     --env TRITON_LIBCUDA_PATH=/.singularity.d/libs
     $PYTORCH_25_10_SIF"
echo "=== $(hostname) $(date) ==="
nvidia-smi --query-gpu=name,clocks.max.sm,memory.total,driver_version --format=csv

echo "########## kernel table ##########"
$RUN python bench_v2_sweep.py 2>&1 | grep -vi warn | tee $OUT/table.txt

echo "########## e2e prefill ##########"
$RUN python bench_v2_e2e.py --mode prefill --model $MODEL --out $OUT/e2e_prefill.json 2>&1 | grep -vi warn | tee $OUT/e2e_prefill.log

echo "########## ncu ##########"
NCU="ncu --target-processes all -k regex:paged_attn_kernel --launch-skip 1 --launch-count 1 --set full -f"
for bm in 16 32 64; do for bn in 32 64; do for w in 4 8; do
  t=prefill_bm${bm}_bn${bn}_w${w}
  $RUN $NCU -o $OUT/$t python bench_v2_sweep.py --mode prefill --bm $bm --bn $bn --warps $w > $OUT/$t.log 2>&1
done; done; done
for c in 1024 2048 4096; do for bn in 32 64 128; do for w in 4 8; do
  t=decode_ctx${c}_bn${bn}_w${w}
  $RUN $NCU -o $OUT/$t python bench_v2_sweep.py --mode decode --ctx $c --bn $bn --warps $w > $OUT/$t.log 2>&1
done; done; done
for f in $OUT/*.ncu-rep; do
  $RUN ncu -i $f --page raw --csv > ${f%.ncu-rep}.raw.csv 2>&1
done
echo "ncu done $(date)"

echo "########## e2e decode ##########"
for bn in 32 64 128; do for w in 4 8; do
  $RUN python bench_v2_e2e.py --mode decode --bn $bn --warps $w --model $MODEL --out $OUT/e2e_decode_bn${bn}_w${w}.json 2>&1 \
    | grep -vi warn | tee $OUT/e2e_decode_bn${bn}_w${w}.log
done; done
echo "########## DONE $(date) -> $OUT ##########"
