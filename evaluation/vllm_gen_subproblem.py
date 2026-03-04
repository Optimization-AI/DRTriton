import torch
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
import time
import os
import json
import argparse
from datasets import Dataset
from evaluation.prompt_config import get_user_prompt, get_user_prompt_with_example, SYSTEM_PROMPT

def parse_args():
    parser = argparse.ArgumentParser(description="Generate Triton code for subproblems using vLLM")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the model or HuggingFace model identifier"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to the subproblems JSONL file"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Output JSONL file path for results"
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=2,
        help="Tensor parallel size for vLLM (default: 2)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for generation (default: 42)"
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=4096,
        help="Maximum tokens to generate (default: 4096)"
    )
    parser.add_argument(
        "--prompt_style",
        type=str,
        choices=["openai", "original"],
        default="openai",
        help="Prompt style to use: 'openai' uses get_user_prompt_with_example, 'original' uses get_user_prompt (default: openai)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size for processing (default: None, process all at once)"
    )
    return parser.parse_args()


def create_prompt_for_subproblem(subproblem_code, tokenizer, prompt_style):
    """Create a prompt for a single subproblem"""
    if prompt_style == "openai":
        user_content = get_user_prompt_with_example(subproblem_code)
    else:  # original
        user_content = get_user_prompt(subproblem_code)
    
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_content
        }
    ]
    
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt


def main():
    args = parse_args()

    
    import random
    import numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Force deterministic operations
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"Loading model from {args.model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        seed=args.seed
    )
    
    # Greedy sampling (temperature=0)
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        seed=args.seed,
        top_p=1.0,
        top_k=-1
    )
    
    print(f"Loading data from {args.data_path}...")
    with open(args.data_path, 'r') as f:
        data = [json.loads(line) for line in f]
    
    print(f"Loaded {len(data)} items")
    
    # Process all subproblems
    all_prompts = []
    all_subproblem_indices = []  # Track which subproblem each prompt belongs to
    
    for idx, item in enumerate(data):
        if 'subproblems' not in item or not item['subproblems']:
            print(f"Warning: Item {idx} has no subproblems, skipping")
            continue
        
        subproblems = item['subproblems']
        for subproblem_idx, subproblem_code in enumerate(subproblems):
            prompt = create_prompt_for_subproblem(subproblem_code, tokenizer, args.prompt_style)
            all_prompts.append(prompt)
            all_subproblem_indices.append((idx, subproblem_idx))
    
    print(f"Total prompts to generate: {len(all_prompts)}")
    
    if len(all_prompts) == 0:
        print("No prompts to process. Exiting.")
        return
    
    sum_len = 0
    for prompt in all_prompts:
        sum_len += len(prompt)
    print(all_prompts[0], len(all_prompts[0]), sum_len)
    
    # Show first prompt as example
    print("\nExample prompt (first subproblem):")
    print("="*60)
    print(all_prompts[0][:500] + "..." if len(all_prompts[0]) > 500 else all_prompts[0])
    print("="*60)
    
    start_time = time.time()
    
    # Generate in batches if batch_size is specified
    if args.batch_size:
        print(f"\nGenerating in batches of {args.batch_size}...")
        all_results = []
        for i in range(0, len(all_prompts), args.batch_size):
            batch_prompts = all_prompts[i:i+args.batch_size]
            print(f"Processing batch {i//args.batch_size + 1}/{(len(all_prompts)-1)//args.batch_size + 1} ({len(batch_prompts)} items)...")
            batch_results = llm.generate(batch_prompts, sampling_params)
            all_results.extend(batch_results)
    else:
        print("\nGenerating all prompts...")
        all_results = llm.generate(all_prompts, sampling_params)
    
    elapsed_time = time.time() - start_time
    print(f"\nGeneration completed in {elapsed_time:.2f} seconds")
    print(f"Average time per prompt: {elapsed_time/len(all_prompts):.2f} seconds")
    
    # Extract generated text
    eos_token = tokenizer.eos_token if tokenizer.eos_token else ""
    generated_texts = [r.outputs[0].text.replace(eos_token, "").lstrip() for r in all_results]
    
    # Organize results back into the original data structure
    print("\nOrganizing results...")
    for item in data:
        item['subproblems_triton'] = []
    
    for (item_idx, subproblem_idx), generated_text in zip(all_subproblem_indices, generated_texts):
        data[item_idx]['subproblems_triton'].append(generated_text)
    
    # Save results
    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nSaving results to {args.output_path}...")
    with open(args.output_path, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')
    
    print(f"\nDone! Processed {len(data)} items with {len(all_prompts)} total subproblems")
    
    # Print statistics
    subproblems_per_item = [len(item.get('subproblems', [])) for item in data]
    if subproblems_per_item:
        print(f"Subproblems per item - Min: {min(subproblems_per_item)}, Max: {max(subproblems_per_item)}, Avg: {sum(subproblems_per_item)/len(subproblems_per_item):.2f}")


if __name__ == "__main__":
    main()