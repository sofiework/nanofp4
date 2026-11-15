source /opt/conda/etc/profile.d/conda.sh 2>/dev/null || source ~/miniconda3/etc/profile.d/conda.sh
conda activate nanovllm
cd /root/e2e_graph
M=/data/huggingface/Qwen3-32B_nvfp4
for E in 0 1; do EAGER=$E python bench_graph.py --impl cuda --mode decode --model $M --ctx 1024 2048 4096 --out decode_eager$E.json > decode_eager$E.log 2>&1; done
echo DONE > done.flag
