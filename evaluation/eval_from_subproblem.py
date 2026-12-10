import json
import ast
import astor
from typing import Any, Dict, List, Optional, Tuple
import re
import torch
import os
import yaml
import tempfile
import subprocess
import sys
import argparse
from pathlib import Path
from tqdm import tqdm
import concurrent.futures
import gc
import threading
from collections import defaultdict

with open("data/config.yaml") as f:
    config = yaml.safe_load(f)

triton_code_pattern = re.compile(r"<triton_code>(.*?)</triton_code>", re.DOTALL)
triton_import_pattern = re.compile(r"import\s+triton")
triton_jit_pattern = re.compile(r"@triton\.jit")
fused_operator_pattern = re.compile(r"triton_fused_operator")
NUM_TESTS = 5

def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def get_available_gpus():
    """Get list of available GPU IDs."""
    if not torch.cuda.is_available():
        return [0]
    # Workers get their own CUDA_VISIBLE_DEVICES, so return the IDs the caller made visible
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return [gpu.strip() for gpu in visible.split(",")][:torch.cuda.device_count()]
    return list(range(torch.cuda.device_count()))

def run_python_in_subprocess(code: str, timeout: float = 20.0, gpu_id: Optional[int] = None):
    """Run Python code in a subprocess with optional GPU assignment."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
        tmp.write(code)
        tmp_name = tmp.name
    
    try:
        env = os.environ.copy()
        if gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        result = subprocess.run(
            [sys.executable, tmp_name],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            env=env
        )
        return result.returncode, result.stdout
    
    except subprocess.TimeoutExpired as e:
        return None, f"Process timed out after {timeout} seconds\n"
    
    finally:
        Path(tmp_name).unlink(missing_ok=True)

def add_cuda_device(code: str) -> str:
    """Add device='cuda' to all torch.randn calls."""
    pattern = r'torch\.randn\(((?:[^()]|\([^()]*\))+)\)'
    
    def replace_func(match):
        args = match.group(1)
        if 'device=' in args:
            return match.group(0)
        return f"torch.randn({args}, device='cuda')"
    
    return re.sub(pattern, replace_func, code)

def replace_triton_with_pass(content):
    """Replace triton kernel body with pass statement."""
    tree = ast.parse(content)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            for decorator in node.decorator_list:
                if (hasattr(decorator, 'value') and 
                    hasattr(decorator.value, 'id') and 
                    decorator.value.id == "triton" and 
                    hasattr(decorator, 'attr') and 
                    decorator.attr == "jit"):
                    node.body = [ast.Pass()]
                    break
    return astor.to_source(tree)

def compute_formatting_score(triton_code: str) -> float:
    """Check basic formatting requirements."""
    score = 0.1
    if triton_import_pattern.search(triton_code):
        score += 0.1
    if triton_jit_pattern.search(triton_code):
        score += 0.1
    if fused_operator_pattern.search(triton_code):
        score += 0.1
    return score

def compute_score(triton_code: str, pytorch_src: str, gpu_id: Optional[int] = None) -> Tuple[float, Optional[Exception]]:
    """
    Compute correctness score for Triton code.
    
    Returns:
        Tuple of (score, error)
    """
    pytorch_src = add_cuda_device(pytorch_src)
    
    final_score = compute_formatting_score(triton_code)
    
    if final_score < 0.4:
        return final_score, ValueError("Invalid Triton code format")
    
    # Ensure correct function names
    if not 'pytorch_fused_operator' in pytorch_src:
        pytorch_src = pytorch_src.replace("fused_operator", "pytorch_fused_operator")
    
    if not "triton_fused_operator" in triton_code:
        triton_code = triton_code.replace("fused_operator", "triton_fused_operator")
    
    # Check for multiple kernels - only 1 kernel is allowed
    kernel_count = len(triton_jit_pattern.findall(triton_code))
    if kernel_count > 1:
        return final_score, ValueError("Multiple kernels are not allowed.")
    
    # Check if code compiles
    try:
        triton_src_dummy = replace_triton_with_pass(triton_code)
        compile(triton_code, "<triton>", "exec")
        compile(triton_src_dummy, "<triton>", "exec")
    except Exception as e:
        return final_score, e
    else:
        final_score += 0.1
    
    # Validate correctness
    script = config["validate_triton_code_fast"].format(triton_code=triton_code, pytorch_code=pytorch_src)
    exit_code, std_output = run_python_in_subprocess(script, timeout=60.0, gpu_id=gpu_id)
    
    if exit_code != 0:
        return final_score, ValueError(f"{std_output}")
    
    # Check if kernel does useful work
    dummy_script = config["validate_triton_code_fast"].format(triton_code=triton_src_dummy, pytorch_code=pytorch_src)
    
    if run_python_in_subprocess(dummy_script, timeout=60.0, gpu_id=gpu_id)[0] == 0:
        result_score = final_score - 0.3
        e = ValueError("Kernel does no useful work.")
    else:
        result_score = final_score + 1.0
        e = None
    
    return result_score, e

def evaluate_speedup(triton_code: str, pytorch_src: str, gpu_id: Optional[int] = None) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Evaluate speedup for a given triton and pytorch code using subprocess to avoid memory leaks.
    
    Returns:
        Tuple of (triton_elapsed_time, pytorch_elapsed_time, speedup)
    """
    pytorch_src = add_cuda_device(pytorch_src)
    
    if not 'pytorch_fused_operator' in pytorch_src:
        pytorch_src = pytorch_src.replace("fused_operator", "pytorch_fused_operator")
    
    if not "triton_fused_operator" in triton_code:
        triton_code = triton_code.replace("fused_operator", "triton_fused_operator")
    
    # Use the speedup_evaluation template from config
    timing_script = config["speedup_evaluation"].format(
        triton_code=triton_code,
        pytorch_code=pytorch_src,
        num_tests=NUM_TESTS,
        func='triton_fused_operator'
    )
    
    exit_code, std_output_triton = run_python_in_subprocess(timing_script, timeout=60.0, gpu_id=gpu_id)
    
    if exit_code != 0:
        error_parts = std_output_triton.strip().split(':', 1)
        error_msg = error_parts[1] if len(error_parts) > 1 else std_output_triton.strip()
        print(f"Error evaluating triton speedup: {error_msg}")
        return None, None, None

    timing_script = config["speedup_evaluation"].format(
        triton_code=triton_code,
        pytorch_code=pytorch_src,
        num_tests=NUM_TESTS,
        func='pytorch_fused_operator'
    )

    exit_code, std_output_pytorch = run_python_in_subprocess(timing_script, timeout=60.0, gpu_id=gpu_id)

    if exit_code != 0:
        error_parts = std_output_pytorch.strip().split(':', 1)
        error_msg = error_parts[1] if len(error_parts) > 1 else std_output_pytorch.strip()
        print(f"Error evaluating pytorch speedup: {error_msg}")
        return None, None, None
    
    # Parse the output
    try:
        triton_time = None        
        for line in std_output_triton.strip().split('\n'):
            if line.startswith("TIME:"):
                triton_time = float(line.split(":", 1)[1])
        pytorch_time = None
        for line in std_output_pytorch.strip().split('\n'):
            if line.startswith("TIME:"):
                pytorch_time = float(line.split(":", 1)[1])
        speedup = pytorch_time / triton_time
        
        return triton_time, pytorch_time, speedup
    except Exception as e:
        print(f"Error parsing speedup results: {e}")
        return None, None, None

def evaluate_single_triton_code(item_idx: int, triton_idx: int, triton_code: str, pytorch_src: str, gpu_id: int) -> Dict:
    """
    Evaluate a single Triton code.
    
    Args:
        item_idx: Index of the item this triton code belongs to
        triton_idx: Index of the triton code within the item
        triton_code: The triton code to evaluate
        pytorch_src: The pytorch source code for comparison
        gpu_id: GPU ID to use for evaluation
    
    Returns:
        Dictionary with evaluation results for this triton code
    """
    score, error = compute_score(triton_code, pytorch_src, gpu_id=gpu_id)
    
    result = {
        'item_idx': item_idx,
        'triton_idx': triton_idx,
        'triton_code': triton_code,
        'score': score,
        'error_msg': str(error) if error else None,
        'triton_time': None,
        'pytorch_time': None,
        'speedup': None
    }
    
    # If correct (score >= 1.5), evaluate speedup
    if score >= 1.5:
        triton_time, pytorch_time, speedup = evaluate_speedup(triton_code, pytorch_src, gpu_id=gpu_id)
        result['triton_time'] = triton_time
        result['pytorch_time'] = pytorch_time
        result['speedup'] = speedup
    
    return result

def merge_results_by_item(item: Dict, triton_results: List[Dict]) -> Dict:
    """
    Merge triton evaluation results back into an item.
    
    Args:
        item: Original item dictionary
        triton_results: List of evaluation results for this item's triton codes
    
    Returns:
        Dictionary with merged evaluation results
    """
    if not triton_results:
        return {
            'best_triton': None,
            'best_score': 0.0,
            'best_error_msg': 'No Triton code available',
            'best_triton_time': None,
            'best_pytorch_time': None,
            'best_speedup': None,
            'num_triton_codes': 0,
            'num_correct': 0
        }
    
    # Sort results by triton_idx to maintain order
    triton_results.sort(key=lambda x: x['triton_idx'])
    
    # Convert to the expected format (remove item_idx, rename triton_idx to idx)
    formatted_results = []
    for r in triton_results:
        formatted_results.append({
            'idx': r['triton_idx'],
            'triton_code': r['triton_code'],
            'score': r['score'],
            'error_msg': r['error_msg'],
            'triton_time': r['triton_time'],
            'pytorch_time': r['pytorch_time'],
            'speedup': r['speedup']
        })
    
    # Filter correct results
    correct_results = [r for r in formatted_results if r['score'] >= 1.5 and r['speedup'] is not None]
    
    # Find the best (fastest) correct result
    if correct_results:
        best_result = max(correct_results, key=lambda x: x['speedup'])
        return {
            'best_triton': best_result['triton_code'],
            'best_score': best_result['score'],
            'best_error_msg': best_result['error_msg'],
            'best_triton_time': best_result['triton_time'],
            'best_pytorch_time': best_result['pytorch_time'],
            'best_speedup': best_result['speedup'],
            'num_triton_codes': len(triton_results),
            'num_correct': len(correct_results),
            'all_results': formatted_results
        }
    else:
        # No correct result, return best by score
        best_result = max(formatted_results, key=lambda x: x['score'])
        return {
            'best_triton': best_result['triton_code'],
            'best_score': best_result['score'],
            'best_error_msg': best_result['error_msg'],
            'best_triton_time': None,
            'best_pytorch_time': None,
            'best_speedup': None,
            'num_triton_codes': len(triton_results),
            'num_correct': 0,
            'all_results': formatted_results
        }

def main():
    parser = argparse.ArgumentParser(description="Evaluate Triton code from subproblem replacements")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input JSONL file (output from subproblem_replace.py)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSONL file path (defaults to input_evaluated.jsonl)"
    )
    
    args = parser.parse_args()
    
    # Set default output filename if not provided
    if args.output is None:
        input_path = Path(args.input)
        args.output = str(input_path.parent / f"{input_path.stem}_evaluated{input_path.suffix}")
    
    print(f"Loading data from {args.input}...")
    with open(args.input, 'r') as f:
        data = [json.loads(line) for line in f]
    
    print(f"Loaded {len(data)} items")
    
    # Get available GPUs
    available_gpus = get_available_gpus()
    num_workers = len(available_gpus)
    
    print(f"Using {num_workers} workers on {len(available_gpus)} GPUs")
    print(f"GPU IDs: {available_gpus}")
    
    # Prepare output directory
    output_dir = Path(args.output).parent
    if output_dir and str(output_dir) != '.':
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check for existing temp files to determine which items to skip
    temp_output = args.output + ".temp"
    existing_items = set()
    skipped_count = 0
    
    print("\nChecking for existing temp files...")
    for item_idx in range(len(data)):
        temp_file = f"{temp_output}.{item_idx}"
        if Path(temp_file).exists():
            existing_items.add(item_idx)
            skipped_count += 1
    
    if skipped_count > 0:
        print(f"Found {skipped_count} existing temp files, will skip these items")
    
    # Step 1: Flatten all tasks - create a task for each (item, triton_code) pair
    # Skip items that already have temp files
    print("\nFlattening tasks...")
    tasks = []
    for item_idx, item in enumerate(data):
        # Skip if temp file already exists
        if item_idx in existing_items:
            continue
            
        pytorch_src = item.get('pytorch', '')
        triton_codes = item.get('triton', [])
        
        if pytorch_src and triton_codes:
            for triton_idx, triton_code in enumerate(triton_codes):
                tasks.append({
                    'item_idx': item_idx,
                    'triton_idx': triton_idx,
                    'triton_code': triton_code,
                    'pytorch_src': pytorch_src
                })
    
    print(f"Total tasks to evaluate: {len(tasks)} (skipped {skipped_count} items)")
    
    # Step 2: Execute all tasks in parallel using a single ThreadPoolExecutor
    # Only execute if there are tasks to process
    task_results = []
    
    if tasks:
        print("\nExecuting tasks...")
        temp_output_prefix = args.output + ".temp"
        write_lock = threading.Lock()
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks with round-robin GPU assignment
            future_to_task = {
                executor.submit(
                    evaluate_single_triton_code,
                    item_idx=task['item_idx'],
                    triton_idx=task['triton_idx'],
                    triton_code=task['triton_code'],
                    pytorch_src=task['pytorch_src'],
                    gpu_id=available_gpus[idx % len(available_gpus)]
                ): task
                for idx, task in enumerate(tasks)
            }
            
            # Collect results with progress bar
            with tqdm(total=len(tasks), desc="Evaluating triton codes", unit="task") as pbar:
                for future in concurrent.futures.as_completed(future_to_task):
                    task = future_to_task[future]
                    try:
                        result = future.result()
                        task_results.append(result)
                        
                        # Update progress bar
                        if result['speedup'] is not None:
                            pbar.set_postfix({
                                "Item": result['item_idx'],
                                "Speedup": f"{result['speedup']:.2f}x"
                            })
                    except Exception as exc:
                        print(f"\nError processing task (item={task['item_idx']}, triton={task['triton_idx']}): {exc}")
                        # Add a failed result
                        task_results.append({
                            'item_idx': task['item_idx'],
                            'triton_idx': task['triton_idx'],
                            'triton_code': task['triton_code'],
                            'score': 0.0,
                            'error_msg': f'Task failed: {exc}',
                            'triton_time': None,
                            'pytorch_time': None,
                            'speedup': None
                        })
                    
                    pbar.update(1)
    else:
        print("\nNo tasks to execute - all items already processed!")
    
    # Step 3: Group results by item_idx
    print("\nMerging results by item...")
    results_by_item = defaultdict(list)
    for result in task_results:
        results_by_item[result['item_idx']].append(result)
    
    # Step 4: Merge results back into items and write immediately
    print("Writing results to output file...")
    final_results = {}
    
    for item_idx in range(len(data)):
        item = data[item_idx]
        
        # Check if this item was skipped (already has temp file)
        temp_file = f"{temp_output}.{item_idx}"
        if item_idx in existing_items:
            # Load existing result from temp file
            with open(temp_file, 'r') as f:
                item_with_result = json.loads(f.read().strip())
            final_results[item_idx] = item_with_result
            continue
        
        triton_results = results_by_item.get(item_idx, [])
        
        # Merge results for this item
        if triton_results:
            merged_result = merge_results_by_item(item, triton_results)
        else:
            # Item had no triton codes
            merged_result = {
                'best_triton': None,
                'best_score': 0.0,
                'best_error_msg': 'No Triton code available',
                'best_triton_time': None,
                'best_pytorch_time': None,
                'best_speedup': None,
                'num_triton_codes': 0,
                'num_correct': 0
            }
        
        # Add result to original item
        item_with_result = item.copy()
        item_with_result.update(merged_result)
        final_results[item_idx] = item_with_result
        
        # Write immediately to temp file
        with open(temp_file, 'w') as f:
            f.write(json.dumps(item_with_result) + '\n')
    
    # Combine all temporary files in correct order into final output
    print(f"Combining results into final output file...")
    with open(args.output, 'w') as outfile:
        for idx in range(len(data)):
            temp_file = f"{temp_output}.{idx}"
            if Path(temp_file).exists():
                with open(temp_file, 'r') as infile:
                    outfile.write(infile.read())
                Path(temp_file).unlink()  # Delete temp file
    
    # Get final data for statistics
    final_data = [final_results[i] for i in range(len(data))]
    
    # Print statistics
    total_items = len(final_data)
    items_with_triton = sum(1 for item in final_data if item.get('num_triton_codes', 0) > 0)
    items_with_correct = sum(1 for item in final_data if item.get('num_correct', 0) > 0)
    total_triton_codes = sum(item.get('num_triton_codes', 0) for item in final_data)
    total_correct = sum(item.get('num_correct', 0) for item in final_data)
    
    speedups = [item['best_speedup'] for item in final_data if item.get('best_speedup') is not None]
    
    print("\n" + "="*60)
    print("Evaluation complete!")
    print(f"Total items: {total_items}")
    print(f"Items with Triton code: {items_with_triton}")
    print(f"Items with correct Triton: {items_with_correct} ({items_with_correct/total_items*100:.2f}%)")
    print(f"Total Triton codes evaluated: {total_triton_codes}")
    if total_triton_codes > 0:
        print(f"Total correct Triton codes: {total_correct} ({total_correct/total_triton_codes*100:.2f}%)")
    else:
        print(f"Total correct Triton codes: {total_correct}")
    
    if speedups:
        print(f"\nSpeedup statistics (for correct codes):")
        print(f"  Min: {min(speedups):.2f}x")
        print(f"  Max: {max(speedups):.2f}x")
        print(f"  Mean: {sum(speedups)/len(speedups):.2f}x")
        print(f"  Median: {sorted(speedups)[len(speedups)//2]:.2f}x")
    
    print(f"\nOutput saved to: {args.output}")
    print("="*60)

if __name__ == '__main__':
    main()