#!/bin/bash
# Supervised fine-tuning of Qwen2.5-Coder-7B-Instruct on data/train_sft.parquet (8 GPUs, 10 epochs).
# The final checkpoint is saved in Hugging Face format under checkpoints/triton-sft/drtriton-sft/global_step_*.
# Run from the repository root. Released result: https://huggingface.co/siqi00/DRTriton-SFT
set -ex

torchrun --nnodes=1 --nproc_per_node=8 --master-port=29501 \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files=./data/train_sft.parquet \
    data.val_files=./data/train_sft.parquet \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    data.micro_batch_size_per_gpu=1 \
    data.train_batch_size=64 \
    data.max_length=4096 \
    data.truncation=right \
    model.partial_pretrain=Qwen/Qwen2.5-Coder-7B-Instruct \
    optim.lr=2e-6 \
    trainer.total_epochs=10 \
    trainer.project_name=triton-sft \
    trainer.experiment_name=drtriton-sft \
    trainer.default_local_dir=./checkpoints/triton-sft/drtriton-sft \
    trainer.logger='["console", "wandb"]'
