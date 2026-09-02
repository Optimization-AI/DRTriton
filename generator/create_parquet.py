import argparse
import os
import re

import datasets
from datasets import Dataset
import json
import random

from verl.utils.hdfs_io import copy, makedirs
import sys
import os

# Add parent directory to path to import prompt_config
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../evaluation'))
from prompt_config import get_user_prompt, SYSTEM_PROMPT

def convert(src):
    ops = {
        "data_source" : [],
        "prompt" : [],
        "ability" : [],
        "reward_model" : [],
        "extra_info" : []
    }
    for idx, code in enumerate(src):
        ops["prompt"].append(
            [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": get_user_prompt(code["pytorch"])
                }
            ]
        )
        ops["data_source"].append("pytorch")
        ops["ability"].append("code")
        ops["reward_model"].append({"style": "rule", "ground_truth": code["pytorch"], "difficulty": code["difficulty"]})
        ops["extra_info"].append({
                "split": 'train',
                "index": idx
            })
    return ops

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ops_dir", default="random_torch_v4_l0.jsonl")
    parser.add_argument("--local_dir", default=".")

    args = parser.parse_args()
    ops_dir = args.ops_dir
    
    src = []
    with open(ops_dir, "r") as f:
        lines = f.readlines()
        for line in lines: 
            src.append(json.loads(line))
    
    random.shuffle(src)
    n = len(src)
    ops_train = convert(src[:-200])
    ops_eval = convert(src[-200:])

    local_dir = args.local_dir
    train_dataset = Dataset.from_dict(ops_train)
    train_dataset.to_parquet(os.path.join(local_dir, "train.parquet"))
    eval_dataset = Dataset.from_dict(ops_eval)
    eval_dataset.to_parquet(os.path.join(local_dir, "test.parquet"))
    print(f"training size: {len(train_dataset)}\ntest size: {len(eval_dataset)}")
