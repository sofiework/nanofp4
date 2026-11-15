set -x
source /opt/conda/etc/profile.d/conda.sh 2>/dev/null || source ~/miniconda3/etc/profile.d/conda.sh
conda activate nanovllm
cd /root/e2e_loadreg
M=/data/huggingface/Qwen3-32B_nvfp4
python bench_e2e_loadreg.py --impl cuda --mode prefill --model $M --out prefill.json > prefill.log 2>&1
python bench_e2e_loadreg.py --impl cuda --mode decode --model $M --ctx 1024 2048 4096 --out decode.json > decode.log 2>&1
echo DONE > done.flag
