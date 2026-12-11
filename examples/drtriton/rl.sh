#!/bin/bash
# One DRPO run on one node with 8 GPUs, then conversion of the last checkpoint to Hugging Face format.
# Usage: bash examples/drtriton/rl.sh <start model> <train parquet> <val parquet> <run name> <epochs> <validation interval>
# The converted model is written to checkpoints/drtriton/<run name>-hf. Run from the repository root.
set -ex
MODEL=$1; TRAIN=$2; VAL=$3; NAME=$4; EPOCHS=$5; TEST_FREQ=$6
PROJECT=drtriton

# The reward checks and times kernels on the training GPUs: rank i uses GPU (first visible GPU + i)
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then IFS=',' read -ra DEVICES <<< "$CUDA_VISIBLE_DEVICES"; EVAL_GPU_ID=${DEVICES[0]}; else EVAL_GPU_ID=0; fi

python3 -m verl.trainer.main_ppo \
    +evaluation_gpu_id=${EVAL_GPU_ID} \
    algorithm.adv_estimator=grpo \
    data.train_files=$TRAIN \
    data.val_files=$VAL \
    data.train_batch_size=32 \
    data.max_prompt_length=2048 \
    data.max_response_length=4096 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=$MODEL \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    +actor_rollout_ref.actor.ppo_kl_type=kl \
    +actor_rollout_ref.actor.delta=1e-4 \
    +actor_rollout_ref.actor.beta=1e3 \
    +actor_rollout_ref.actor.tau=5 \
    +actor_rollout_ref.actor.Lambda=0.1 \
    +actor_rollout_ref.actor.loss_type=drpo \
    +actor_rollout_ref.actor.speed_reward_type=log \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.9 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$PROJECT \
    trainer.experiment_name=$NAME \
    trainer.balance_batch=False \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=$TEST_FREQ \
    trainer.total_epochs=$EPOCHS \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.max_critic_ckpt_to_keep=1 \
    custom_reward_function.path=verl/utils/reward_score/triton_verify.py

# Convert the last saved checkpoint to Hugging Face format for the next stage
CKPT=$(ls -1d checkpoints/$PROJECT/$NAME/global_step_* | sort -t_ -k3 -n | tail -1)
python3 scripts/model_merger.py merge --backend fsdp --local_dir $CKPT/actor --target_dir checkpoints/$PROJECT/$NAME-hf
