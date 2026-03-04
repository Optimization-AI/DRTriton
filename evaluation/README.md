# Evaluation Steps

### vllm_gen_subproblem.py

Step 1 — Generate Triton Code for Subproblems

```
python evaluation/vllm_gen_subproblem.py \
    --model_path /path/to/model \
    --data_path data/kernelbench_level2_sub.jsonl \
    --output_path evaluation_results/test_time_scaling/model.jsonl \
    --tensor_parallel_size 4 \
    --max_tokens 8192 \
    --prompt_style original 
```

### subproblem_replace.py

Step 2 — Prepare runnable python code using generated subproblem triton codes.

```
python evaluation/subproblem_replace.py --input evaluation_results/test_time_scaling/model.jsonl 
```

### eval_from_subproblem.py

Step 3 — Correctness and speedup evaluation for subproblem rollout.

```
python evaluation/eval_from_subproblem.py \
    --input evaluation_results/test_time_scaling/model_with_replacements.jsonl \
    --output evaluation_results/test_time_scaling/model_annotated.jsonl
```
