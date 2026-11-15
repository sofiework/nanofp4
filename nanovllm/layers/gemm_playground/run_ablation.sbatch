#!/bin/bash
#SBATCH --job-name=nvfp4_abl
#SBATCH --partition=ice-gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/hice1/yfeng435/logs/%x-%j.out
# Standalone fallback for run_ablation.sh when no held allocation is around.
export WORK=/home/hice1/yfeng435/scratch/nvfp4_abl
bash "$WORK/run_ablation.sh"
