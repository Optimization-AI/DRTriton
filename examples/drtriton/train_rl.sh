#!/bin/bash
# The three-stage DRPO curriculum that produced DRTriton-7B (siqi00/DRTriton), run one after another.
# Stage 1: 1-operator programs. Stage 2: 2-operator programs, three passes. Stage 3: 5-operator programs.
# Usage: bash examples/drtriton/train_rl.sh [SFT checkpoint]   (default: checkpoints/drtriton-sft, a download of siqi00/DRTriton-SFT)
# Run from the repository root, with the data from siqi00/DRTriton-Data in data/.
set -ex
SFT=${1:-checkpoints/drtriton-sft}
RL="bash examples/drtriton/rl.sh"
C=checkpoints/drtriton

# Stage 1: 6,156 programs, 4 epochs (768 steps)
$RL $SFT                     data/train_v4_l0.parquet   data/test_v4_l0.parquet   stage1       4 5
# Stage 2: 19,785 programs twice, then 19,061 new ones (618 + 618 + 595 steps)
$RL $C/stage1-hf             data/train_v4_l1.parquet   data/test_v4_l1.parquet   stage2-pass1 1 5
$RL $C/stage2-pass1-hf       data/train_v4_l1.parquet   data/test_v4_l1.parquet   stage2-pass2 1 5
$RL $C/stage2-pass2-hf       data/train_v4_l1b2.parquet data/test_v4_l1b2.parquet stage2-pass3 1 5
# Stage 3: 21,656 programs, 1 epoch (676 steps). The result is checkpoints/drtriton/stage3-hf
$RL $C/stage2-pass3-hf       data/train_v4_l2.parquet   data/test_v4_l2.parquet   stage3       1 20
