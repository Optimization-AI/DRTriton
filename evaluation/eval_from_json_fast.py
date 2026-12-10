import json
import ast, astor
from typing import Any, Dict, List, Optional, Tuple
from datasets import load_dataset
import re
import torch.nn as nn
import concurrent.futures
import torch
import os
import requests
import yaml
import tempfile
import subprocess
import sys
import time
import argparse
from pathlib import Path
from tqdm import tqdm
from time import perf_counter

with open("data/config.yaml") as f:
    config = yaml.safe_load(f)

banned_functions = ['tanh', 'quantized_lstm_cell', 'pixel_shuffle', 'arccos', 
                    'batch_norm_elemt', 'orgqr', 'arctanh', 'ge', 'adaptive_max_pool1d', 'remainder', 
                    'true_divide', 'native_norm', 'sparse_coo_tensor', 'hstack', 'isclose', 'view_as_real', 
                    'frexp', 'conv_transpose2d', 'atan', 'svd', 'cosh_', 'native_layer_norm', 'fused_moving_avg_obs_fake_quant',
                    'slice_scatter', 'qr', 'matrix_exp', 'quantize_per_channel', 'max_pool1d_with_indices', 'rnn_tanh_cell', 
                    'subtract', 'scatter_reduce', 'matrix_power', 'scatter_add', 'select_copy', 'logdet', 'pixel_unshuffle', 'sort', 
                    'mkldnn_max_pool2d', 'sspaddmm', 'clamp_max', 'sign', 'mvlgamma', 'max', 'alpha_dropout_', 'normal', 'diagflat', 
                    'logical_or', 'nanmean', 'batch_norm_stats', 'channel_shuffle', 'arcsinh_', 'quantile', 'nuclear_norm', 'trunc_', 
                    'prod', 'conv2d', 'embedding_bag', 'expm1', 'arctanh_', 'log2', 't', 'q_per_channel_scales', 'masked_scatter', 
                    'unbind', 'all', 'rrelu_', 'saddmm', 'clamp_min', 'sparse_compressed_tensor', 'detach_', 
                    'feature_dropout_', 'vdot', 'copysign', 'view_copy', 'norm_except_dim', 'binary_cross_entropy_with_logits', 
                    'index_reduce', 'expm1_', 'lstm', 'cos', 'maximum', 'sigmoid', 'dist', 'abs_', 'dstack', 'ctc_loss', 'gru', 
                    'rot90', 'selu', 'sqrt', 'erf_', 'fix_', 'fbgemm_linear_fp16_weight', 'argwhere', 'arcsin', 'native_group_norm', 
                    'ones', 'pinverse', 'prelu', 'ldexp_', 'rnn_tanh', 'split_with_sizes', 'nextafter', 'isnan', 'resolve_conj', 'cosine_similarity', 
                    'cholesky_solve', 'relu', 'arccos_', 'index_put', 'quantized_gru_cell', 'hardshrink', 'alias_copy', 'values_copy', 'tile', 'le', 
                    'complex', 'conj', 'gru_cell', 'quantize_per_tensor', 'embedding_renorm_', 'hsmm', 'floor_', 'fbgemm_linear_fp16_weight_fp32_activation', 
                    'zero_', 'conv1d', 'mkldnn_convolution', 'neg_', 'inverse', 'kron', 'diag_embed', 'miopen_convolution_relu', 'dropout', 'real', 
                    'mm', 'convolution', 'where', 'nansum', 'tan_', 'fake_quantize_per_channel_affine', 'isfinite', 'absolute', 
                    'batch_norm_backward_elemt', 'fill', 'sin', 'vander', 'poisson_nll_loss', 'miopen_batch_norm', 'expand_copy', 
                    'grid_sampler', 'take_along_dim', 'lerp', 'logaddexp2', 'fmod', 'exp', 'resize_as_sparse_', 'detach_copy', 'concatenate', 
                    'abs', 'cosh', 'arccosh_', 'clamp_', 'nonzero_static', 'atan2', 'batch_norm_backward_reduce', 'batch_norm_gather_stats', 
                    'bernoulli', 'multinomial', 'median', 'matmul', 'argsort', 'logit', 'isin', 'batch_norm_update_stats', 'lu_solve', 'row_stack', 
                    'squeeze_copy', 'smm', 'miopen_depthwise_convolution', 'i0_', 'margin_ranking_loss', 'std', 'col_indices_copy', 'poisson', 
                    'miopen_convolution_transpose', 'ldexp', 'tril', 'i0', 'q_per_channel_zero_points', 'cat', 'select', 'clamp', 'gcd_', 
                    'round_', 'xlogy_', 'batch_norm', 'fix', 'var', 'native_batch_norm', 'max_pool3d', 'index_put_', 
                    'fbgemm_linear_int8_weight', 'div', 'permute_copy', 'polygamma', 'clone', 'max_pool1d', 'constant_pad_nd', 'igamma', 'threshold_', 
                    'adjoint', 'dsmm', 'dsplit', 'histogram', 'float_power', 'cholesky_inverse', 'embedding', 'logspace', 'unsafe_chunk', 
                    'fbgemm_linear_int8_weight_fp32_activation', 'randn', 'combinations', 'narrow_copy', 'cudnn_convolution_add_relu', 'lgamma', 
                    'add', 'vstack', 'count_nonzero', 'digamma', 'moveaxis', 'sparse_bsr_tensor', 'celu_', 'addcdiv', 'quantize_per_tensor_dynamic', 
                    'bitwise_xor', 'put', 'cross', 'bucketize', 'greater_equal', 'negative_', 'empty_quantized', 'log10', 'clamp_min_', 'bitwise_or', 
                    'erfc_', 'bitwise_left_shift', 'narrow', 'crow_indices_copy', 'conv_transpose3d', 'addbmm', 'argmin', 'outer', 'amin', 
                    'feature_alpha_dropout_', 'greater', 'hsplit', 'logaddexp', 'unsafe_split', 'mean', 'as_strided', 'atanh', 'acosh', 
                    'asinh_', 'threshold', 'grid_sampler_3d', 'igammac', 'msort', 'diagonal', 'transpose', 'exp_', 'rand', 'asin_', 'argmax', 
                    'group_norm', 'trunc', 'asinh', 'nan_to_num', 'inner', 'nonzero', 'sinh', 'heaviside', 'bitwise_and', 'frac_', 
                    'sigmoid_', 'rad2deg', 'exp2_', 'hspmm', 'int_repr', 'rms_norm', 'arcsinh', 'mkldnn_linear_backward_weights', 'conv3d', 
                    'index_add', 'pdist', 'as_strided_scatter', 'clip', 'triu', 'relu_', 'std_mean', 'conv_transpose1d', 'aminmax', 'sparse_bsc_tensor', 
                    'slice_copy', 'ne', 'signbit', 'resize_as_', 'trapz', 'cummin', 'addr', 'cumsum', 'sinh_', 'slice_inverse', 'miopen_rnn', 'neg', 
                    'binomial', 'log', 'unfold_copy', 'unsqueeze_copy', 'mkldnn_max_pool3d', 'logical_xor', 'polar', 'trace', 'triplet_margin_loss', 
                    'lcm', 'arctan2', 'gather', 'atan_', 'chunk', 'cos_', 'logit_', 'quantized_rnn_relu_cell', 'logical_not', 'frac', 'addmv_', 
                    'round', 'quantized_batch_norm', 'randint', 'gt', 'any', 'unsqueeze', 'detach', 'sparse_csr_tensor', 'histc', 'exp2', 'arccosh', 
                    'cudnn_grid_sampler', 'selu_', 'erfc', 'asin', 'fake_quantize_per_tensor_affine', 'erf', 'reshape', 'repeat_interleave', 
                    'quantized_max_pool1d', 'grid_sampler_2d', 'isneginf', 'permute', 'amax', 'flipud', 'tan', 'vsplit', 'concat', 'roll', 
                    'imag', 'renorm', 'select_scatter', 'fbgemm_pack_gemm_matrix_fp16', 'miopen_convolution_add_relu', 'transpose_copy', 'view_as_complex', 
                    'swapdims', 'log_', 'addcmul', 'less_equal', 'corrcoef', 'mkldnn_rnn_layer', 'celu', 'isreal', 'lu_unpack', 'square_', 
                    'conv_tbc', 'ceil', 'bincount', 'max_pool2d', 'pairwise_distance', 'flatten', 'bitwise_not', 'istft', 'avg_pool1d', 'reciprocal', 
                    'arctan', 'positive', 'hinge_embedding_loss', 'sgn', 'cholesky', 'cudnn_convolution_transpose', 'sub', 'gradient', 
                    'batch_norm_gather_stats_with_counts', 'addmv', 'diagonal_scatter', 'stack', 'divide', 'sqrt_', 'log10_', 'index_fill', 
                    'kthvalue', 'arctan_', 'logsumexp', 'sum', 'acosh_', 'spmm', 'adaptive_avg_pool1d', 'native_dropout', 'nanmedian', 'fmax', 
                    'cudnn_batch_norm', 'negative', 'logcumsumexp', 'rsub', 'ormqr', 'minimum', 'sparse_csc_tensor', 'row_indices_copy', 'as_strided_', 
                    'var_mean', 'as_strided_copy', 'det', 'nan_to_num_', 'sinc_', 'log2_', 'square', 'rnn_relu_cell', 'conj_physical_', 'acos_', 'mode', 
                    'sinc', 'fbgemm_pack_quantized_matrix', 'sin_', 'ravel', 'trapezoid', 'fill_', 'gcd', 'cudnn_convolution_relu', 'searchsorted', 
                    'index_select', 'floor_divide', 'mkldnn_adaptive_avg_pool2d', 'slogdet', 'unflatten', 'cummax', 'alpha_dropout', 
                    'unsafe_split_with_sizes', 'mul', 'rsqrt_', 'log1p_', 'choose_qparams_optimized', 'acos', 'index_copy', 'scatter', 'feature_dropout', 
                    'cudnn_convolution', 'view_as_real_copy', 'conj_physical', 'rsqrt', 'less', 'randperm', 'masked_fill', 'cumprod', 'xlogy', 'nanquantile', 
                    'clip_', 'bitwise_right_shift', 'instance_norm', 'resolve_neg', 'clamp_max_', 'multiply', 'broadcast_to', 'swapaxes', 
                    'dropout_', 'layer_norm', 'baddbmm', 'min', 'pow', 'tanh_', 'isinf', 'native_channel_shuffle', 'frobenius_norm', 'diff', 'movedim', 
                    'rrelu', 'flip', 'eye', 'deg2rad', 'atanh_', 'angle', 'lstm_cell', 'hypot', 'log_softmax', 'quantized_max_pool3d', 'floor', 'geqrf', 
                    'ccol_indices_copy', 'bilinear', 'ger', 'isposinf', 'log1p', 'diag', 'arcsin_', 'cosine_embedding_loss', 'dot', 'masked_select', 
                    'cudnn_affine_grid_generator', 'erfinv', 'lcm_', 'mv', 'ceil_', 'segment_reduce', 'triangular_solve', 'dequantize', 'squeeze', 
                    'indices_copy', 'diagonal_copy', 'rnn_relu', 'reciprocal_', 'fmin', 'histogramdd', 'addmm', 'fliplr', 'quantized_max_pool2d', 
                    'fbgemm_linear_quantize_weight', 'take', 'tensor_split', 'deg2rad_', 'topk', 'affine_grid_generator', 'kl_div', 'quantized_rnn_tanh_cell', 
                    'view_as_complex_copy', 'logical_and', 'linspace', 'lt', 'bmm', 'eq', 'cov', 't_copy', 'cumulative_trapezoid', 'feature_alpha_dropout', 
                    'not_equal', 'rad2deg_', 'softmax', 'miopen_convolution', 'column_stack']

banned_functions_torch = ["torch." + func for func in banned_functions]
triton_code_pattern = re.compile(r"<triton_code>(.*?)</triton_code>", re.DOTALL)
triton_import_pattern = re.compile(r"import\s+triton")
triton_jit_pattern = re.compile(r"@triton\.jit")
fused_operator_pattern = re.compile(r"fused_operator")
NUM_TESTS = 20

def set_seed(seed: int):
    torch.manual_seed(seed)
    # NOTE: this only sets on current cuda device
    torch.cuda.manual_seed(seed)

def get_available_gpus():
    """Get list of available GPU IDs."""
    if not torch.cuda.is_available():
        return [0]  # Fallback to CPU/GPU 0 if CUDA not available
    # Workers get their own CUDA_VISIBLE_DEVICES, so return the IDs the caller made visible
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        return [gpu.strip() for gpu in visible.split(",")][:torch.cuda.device_count()]
    return list(range(torch.cuda.device_count()))

def run_python_in_subprocess(code: str, timeout: float = 20.0, gpu_id: Optional[int] = None):
    """
    Run Python code in a subprocess with optional GPU assignment.
    
    Args:
        code: Python code to execute
        timeout: Timeout in seconds
        gpu_id: GPU ID to use (None means use default/current GPU)
    
    Returns:
        Tuple of (exit_code, stdout)
    """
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
    """
    Add device='cuda' to all torch.randn calls, handling multiple tensors.
    """
    # Match torch.randn with any arguments, capturing the arguments
    pattern = r'torch\.randn\(((?:[^()]|\([^()]*\))+)\)'
    
    def replace_func(match):
        args = match.group(1)
        
        # Skip if device= already present
        if 'device=' in args:
            return match.group(0)
        
        # Add device='cuda' to the arguments
        return f"torch.randn({args}, device='cuda')"
    
    return re.sub(pattern, replace_func, code)

def replace_triton_with_pass(content):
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

def extract_triton_code(solution_str: str) -> Optional[str]:
    matches = triton_code_pattern.findall(solution_str)
    if not matches:
        return None
    code = matches[-1].strip()
    if '<triton_code>' in code:
        code = code.split('<triton_code>')[-1].strip()
    return code

def compute_formatting_score(solution_str: str) -> float:
    code = extract_triton_code(solution_str)
    if code is None:
        return 0

    score = 0.1
    if triton_import_pattern.search(code):
        score += 0.1
    if triton_jit_pattern.search(code):
        score += 0.1
    if fused_operator_pattern.search(code):
        score += 0.1
    return score

def compute_score(*args, **kwargs):
    """
    Compute correctness score for Triton code using subprocess.
    
    Returns:
        Tuple of (score, error)
    """
    solution_str = kwargs["solution_str"]
    pytorch_src = kwargs["ground_truth"]
    gpu_id = kwargs.get("gpu_id", None)
    pytorch_src = add_cuda_device(pytorch_src)

    if 'get_inputs2' in pytorch_src:
        pytorch_src = pytorch_src.replace('get_inputs2', 'get_inputs')

    if 'fused_operator2' in pytorch_src:
        pytorch_src = pytorch_src.replace('fused_operator2', 'fused_operator')

    final_score = compute_formatting_score(solution_str)
    if final_score > 0:
        triton_src = extract_triton_code(solution_str)
    else:
        return final_score, ValueError("Invalid output format, the triton script should be wrapped by <triton_code> and </triton_code>")
    
    if not 'pytorch_fused_operator' in pytorch_src:
        pytorch_src = pytorch_src.replace("fused_operator", "pytorch_fused_operator")

    if not "triton_fused_operator" in triton_src:
        triton_src = triton_src.replace("fused_operator", "triton_fused_operator")
    
    # Check for multiple kernels - only 1 kernel is allowed
    kernel_count = len(triton_jit_pattern.findall(triton_src))
    if kernel_count > 1:
        return final_score, ValueError("Multiple kernels are not allowed.")

    try:
        triton_src_dummy = replace_triton_with_pass(triton_src)
        compile(triton_src, "<triton>", "exec")
        compile(triton_src_dummy, "<triton>", "exec")
    except Exception as e:
        return final_score, e
    else:
        final_score += 0.1

    script = config["validate_triton_code_fast"].format(triton_code=triton_src, pytorch_code=pytorch_src)
    exit_code, std_output = run_python_in_subprocess(script, timeout=60.0, gpu_id=gpu_id)
    
    if exit_code != 0:
        return final_score, ValueError(f"{std_output}")
    
    dummy_script = config["validate_triton_code_fast"].format(triton_code=triton_src_dummy, pytorch_code=pytorch_src)
    
    if any(func in triton_src for func in banned_functions_torch):
        result_score = final_score - 0.3
        e = ValueError(f"The triton script uses the pytorch computation, you should implement the computation in triton kernel.")
    elif run_python_in_subprocess(dummy_script, timeout=60.0, gpu_id=gpu_id)[0] == 0:
        result_score = final_score - 0.3
        e = ValueError("Kernel does no useful work.")
    else:
        result_score = final_score + 1.0
        e = None

    return result_score, e


def extract_generations(item: Dict) -> List[str]:
    """
    Extract all generations from an item (generated, generated2, generated3, ...).
    
    Args:
        item: Dictionary containing generations
        
    Returns:
        List of generation strings
    """
    generations = []
    if "generated" in item:
        generations.append(item["generated"])
    
    # Extract generated2, generated3, etc.
    idx = 2
    while f"generated{idx}" in item:
        generations.append(item[f"generated{idx}"])
        idx += 1
    
    return generations


def evaluate_speedup(triton_src: str, pytorch_src: str, gpu_id: Optional[int] = None) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """
    Evaluate speedup for a given triton and pytorch code using subprocess to avoid memory leaks.
    
    Args:
        triton_src: Triton source code
        pytorch_src: PyTorch source code
        gpu_id: GPU ID to use
        
    Returns:
        Tuple of (triton_elapsed_time, pytorch_elapsed_time, speedup)
    """
    pytorch_src = add_cuda_device(pytorch_src)

    if 'get_inputs2' in pytorch_src:
        pytorch_src = pytorch_src.replace('get_inputs2', 'get_inputs')

    if 'fused_operator2' in pytorch_src:
        pytorch_src = pytorch_src.replace('fused_operator2', 'fused_operator')

    if not 'pytorch_fused_operator' in pytorch_src:
        pytorch_src = pytorch_src.replace("fused_operator", "pytorch_fused_operator")

    if not "triton_fused_operator" in triton_src:
        triton_src = triton_src.replace("fused_operator", "triton_fused_operator")

    # Use the speedup_evaluation template from config
    timing_script = config["speedup_evaluation"].format(
        triton_code=triton_src,
        pytorch_code=pytorch_src,
        num_tests=NUM_TESTS,
        func='triton_fused_operator'
    )
    
    exit_code, std_output_triton = run_python_in_subprocess(timing_script, timeout=60.0, gpu_id=gpu_id)
    
    if exit_code != 0:
        print(f"Error evaluating Triton speedup: {std_output_triton}")
        return None, None, None

    timing_script = config["speedup_evaluation"].format(
        triton_code=triton_src,
        pytorch_code=pytorch_src,
        num_tests=NUM_TESTS,
        func='pytorch_fused_operator'
    )

    exit_code, std_output_pytorch = run_python_in_subprocess(timing_script, timeout=60.0, gpu_id=gpu_id)

    if exit_code != 0:
        print(f"Error evaluating PyTorch speedup: {std_output_pytorch}")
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
        
        if triton_time is None or pytorch_time is None:
            return None, None, None
            
        speedup = pytorch_time / triton_time if triton_time > 0 else 0.0
        
        return triton_time, pytorch_time, speedup
    except Exception as e:
        print(f"Error parsing speedup results: {e}")
        return None, None, None

def rename_file(old_name):
    directory = os.path.dirname(old_name)
    old_name, extension = os.path.splitext(old_name) 
    new_filename = old_name + '_annotated' + extension
    return new_filename

def main():    
    # Default file paths (can be overridden via command-line arguments)
    parser = argparse.ArgumentParser(description="Evaluate Triton code from JSON/JSONL files")
    parser.add_argument(
        "--input", 
        type=str,
        default="evaluation_results/magicbench_v4/qwen-2.5-coder-7b-drpo-v3data-tau5-lambda0.1-log-n8-hf-model-752_annotated.json",
        help="Input JSON/JSONL file path"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON/JSONL file path (defaults to input file if not specified)"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Number of parallel workers (defaults to number of GPUs)"
    )
    
    args = parser.parse_args()
    in_dir = args.input
    out_dir = args.output if args.output else rename_file(in_dir)
    
    # Load input data
    f = open(in_dir, "r")
    if "jsonl" in in_dir:
        data = []
        lines = f.readlines()
        for line in lines:
            data.append(json.loads(line))
    else:
        data = json.load(f)
    f.close()
    
    # Check if scores already exist (check if items have score lists with all values filled)
    check_score = False
    if data:
        # Check if all items have score lists and they're not all None
        check_score = all(
            "score" in item.keys() and 
            isinstance(item.get("score"), list) and 
            len(item.get("score", [])) > 0 and
            any(s is not None for s in item.get("score", []))
            for item in data
        )
    
    # Ensure all items have properly initialized lists
    for item in data:
        generations = extract_generations(item)
        num_gens = len(generations)
        
        # Initialize or extend lists to match number of generations
        if "score" not in item or not isinstance(item.get("score"), list):
            item["score"] = [None] * num_gens
        elif len(item["score"]) < num_gens:
            item["score"].extend([None] * (num_gens - len(item["score"])))
        
        if "error_msg" not in item or not isinstance(item.get("error_msg"), list):
            item["error_msg"] = [None] * num_gens
        elif len(item["error_msg"]) < num_gens:
            item["error_msg"].extend([None] * (num_gens - len(item["error_msg"])))
        
        if "triton_elapsed_time" not in item or not isinstance(item.get("triton_elapsed_time"), list):
            item["triton_elapsed_time"] = [None] * num_gens
        elif len(item["triton_elapsed_time"]) < num_gens:
            item["triton_elapsed_time"].extend([None] * (num_gens - len(item["triton_elapsed_time"])))
        
        if "pytorch_elapsed_time" not in item or not isinstance(item.get("pytorch_elapsed_time"), list):
            item["pytorch_elapsed_time"] = [None] * num_gens
        elif len(item["pytorch_elapsed_time"]) < num_gens:
            item["pytorch_elapsed_time"].extend([None] * (num_gens - len(item["pytorch_elapsed_time"])))
        
        if "speedup" not in item or not isinstance(item.get("speedup"), list):
            item["speedup"] = [None] * num_gens
        elif len(item["speedup"]) < num_gens:
            item["speedup"].extend([None] * (num_gens - len(item["speedup"])))
    
    # Get available GPUs and setup workers
    available_gpus = get_available_gpus()
    num_workers = args.num_workers if args.num_workers else len(available_gpus)
    print(f"Using {num_workers} workers on {len(available_gpus)} GPUs")
    
    if not check_score:
        # Extract all generations and prepare for evaluation
        evaluation_tasks = []  # List of (item_idx, generation_idx, generation_str, ground_truth)
        
        for item_idx, item in enumerate(data):
            generations = extract_generations(item)
            ground_truth = item["pytorch"]
            
            for gen_idx, generation_str in enumerate(generations):
                evaluation_tasks.append((item_idx, gen_idx, generation_str, ground_truth))
        
        print(f"Found {len(evaluation_tasks)} generations across {len(data)} items")
        
        annotated = [item.copy() for item in data]
        
        # Initialize lists for each item based on number of generations
        for item in annotated:
            generations = extract_generations(item)
            num_gens = len(generations)
            item["score"] = [None] * num_gens
            item["error_msg"] = [None] * num_gens
            item["triton_elapsed_time"] = [None] * num_gens
            item["pytorch_elapsed_time"] = [None] * num_gens
            item["speedup"] = [None] * num_gens
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            # Submit all evaluation tasks, distributing across GPUs using round-robin
            future_to_task = {
                executor.submit(
                    compute_score, 
                    solution_str=generation_str, 
                    ground_truth=ground_truth,
                    gpu_id=available_gpus[task_idx % len(available_gpus)]
                ): (item_idx, gen_idx)
                for task_idx, (item_idx, gen_idx, generation_str, ground_truth) in enumerate(evaluation_tasks)
            }
            
            # Collect results as they complete with progress bar
            completed_count = 0
            with tqdm(total=len(future_to_task), desc="Evaluating Triton codes", unit="generation") as pbar:
                for future in concurrent.futures.as_completed(future_to_task):
                    item_idx, gen_idx = future_to_task[future]
                    try:
                        score, err = future.result()
                        annotated[item_idx]["score"][gen_idx] = score
                        annotated[item_idx]["error_msg"][gen_idx] = str(err)
                        completed_count += 1
                        pbar.set_postfix({"Current score": f"{score:.2f}", "Completed": completed_count})
                    except Exception as exc:
                        annotated[item_idx]["score"][gen_idx] = 0.0
                        annotated[item_idx]["error_msg"][gen_idx] = f'Evaluation failed: {exc}'
                        completed_count += 1
                        pbar.set_postfix({"Error": "Failed", "Completed": completed_count})
                    pbar.update(1)
    else:
        annotated = data
    
    # Save intermediate results
    print(f"\nSaving intermediate results to {out_dir}...")
    with open(out_dir, 'w') as f:
        json.dump(annotated, f, indent=2)
    
    # Evaluate speedup for successful cases using subprocess
    speedup_tasks = []
    for item_idx, item in enumerate(annotated):
        generations = extract_generations(item)
        scores = item.get("score", [])
        
        for gen_idx, (generation_str, score) in enumerate(zip(generations, scores)):
            # Only evaluate if score >= 1.5
            if score is not None and score >= 1.5:
                triton_src = extract_triton_code(generation_str)
                if triton_src:
                    speedup_tasks.append((item_idx, gen_idx, triton_src, item["pytorch"]))
    
    if speedup_tasks:
        print(f"\nEvaluating speedup for {len(speedup_tasks)} successful generations...")
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            future_to_task = {
                executor.submit(
                    evaluate_speedup,
                    triton_src=triton_src,
                    pytorch_src=pytorch_src,
                    gpu_id=available_gpus[task_idx % len(available_gpus)]
                ): (item_idx, gen_idx)
                for task_idx, (item_idx, gen_idx, triton_src, pytorch_src) in enumerate(speedup_tasks)
            }
            
            with tqdm(total=len(future_to_task), desc="Evaluating speedup", unit="generation") as pbar:
                for future in concurrent.futures.as_completed(future_to_task):
                    item_idx, gen_idx = future_to_task[future]
                    triton_time, pytorch_time, speedup = future.result()
                    annotated[item_idx]["triton_elapsed_time"][gen_idx] = triton_time
                    annotated[item_idx]["pytorch_elapsed_time"][gen_idx] = pytorch_time
                    annotated[item_idx]["speedup"][gen_idx] = speedup
                    if speedup is not None:
                        pbar.set_postfix({"Speedup": f"{speedup:.2f}x"})
                    pbar.update(1)
    
    # Save final results
    print(f"\nSaving final results to {out_dir}...")
    with open(out_dir, 'w') as f:
        json.dump(annotated, f, indent=2)
    
    # Print statistics
    total_items = len(annotated)
    total_generations = sum(len(extract_generations(item)) for item in annotated)
    correct_generations = sum(
        sum(1 for score in item.get("score", []) if score is not None and score >= 1.5)
        for item in annotated
    )
    
    speedups = []
    for item in annotated:
        for speedup in item.get("speedup", []):
            if speedup is not None:
                speedups.append(speedup)
    
    print("\n" + "="*60)
    print("Evaluation complete!")
    print(f"Total items: {total_items}")
    print(f"Total generations: {total_generations}")
    print(f"Correct generations: {correct_generations} ({correct_generations/total_generations*100:.2f}%)")
    
    if speedups:
        print(f"\nSpeedup statistics (for correct codes):")
        print(f"  Min: {min(speedups):.2f}x")
        print(f"  Max: {max(speedups):.2f}x")
        print(f"  Mean: {sum(speedups)/len(speedups):.2f}x")
        print(f"  Median: {sorted(speedups)[len(speedups)//2]:.2f}x")
    
    print(f"\nOutput saved to: {out_dir}")
    print("="*60)


if __name__ == '__main__':
    main()