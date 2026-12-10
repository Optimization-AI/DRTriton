#!/bin/bash
set -e

# Initialize conda for bash
eval "$(conda shell.bash hook)"

# Create conda environment if it doesn't exist
if [ ! -d "./venv" ]; then
    conda create --prefix ./venv python=3.10 -y
fi

# Activate the conda environment
conda activate ./venv

# Run installation scripts in the activated environment
USE_MEGATRON=0 bash scripts/install_vllm_sglang_mcore.sh
pip install --no-deps -e .
pip install pandas
pip install hydra-core
pip install codetiming
pip install datasets
pip install accelerate
pip install wandb
pip install astor
