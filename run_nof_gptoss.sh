#!/bin/bash
#SBATCH --account=def-ravh011
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=h100:1
#SBATCH --time=5:00:00
#SBATCH --mem=100G
#SBATCH --job-name=nof_gptoss
#SBATCH --output=nof_gptoss_%j.out
#SBATCH --error=nof_gptoss_%j.err

module load gcc opencv
source /home/al3x/envs/llmchem/bin/activate
export VLLM_CACHE_ROOT=/scratch/al3x/.cache/vllm
export XDG_CACHE_HOME=/scratch/al3x/.cache
export XDG_CONFIG_HOME=/scratch/al3x/.config
export TRITON_CACHE_DIR=/scratch/al3x/.triton
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python -m funsearch.funsearch \
    --problem nof \
    --nof-molecule H2 \
    --nof-basis sto-3g \
    --nof-seeds minimal \
    --backend vllm \
    --model /home/al3x/projects/rrg-ravh011/al3x/openai/gpt-oss-120b \
    --tensor-parallel-size 1 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.95 \
    --max-tokens 8192 \
    --reasoning-effort medium \
    --temperature 1.0 \
    --max-samples 200 \
    --target-score=-1e-6
