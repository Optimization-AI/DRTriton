#!/usr/bin/env python3
"""
Verify converted KernelBench models by comparing original Model outputs with functional outputs.

This script tests that converted functional implementations produce the same results
as the original nn.Module implementations when using the same random seed.
"""

import os
import sys
import importlib.util
import traceback
from pathlib import Path
from typing import Optional, Tuple, List, Dict
import argparse
import json
import tempfile

import torch


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def extract_file_index(file_path: Path) -> int:
    """Extract numeric index from filename (e.g., '1_Conv2D.py' -> 1)."""
    filename = file_path.stem  # Get filename without extension
    # Try to extract number from the beginning
    parts = filename.split('_', 1)
    if parts and parts[0].isdigit():
        return int(parts[0])
    # If no index found, return a large number to sort to the end
    return 999999


def get_sorted_original_files(original_dir: Path) -> List[Path]:
    """Get original files sorted by their numeric index."""
    files = list(original_dir.glob("*.py"))
    # Sort by extracted index
    files.sort(key=extract_file_index)
    return files


def load_module_from_file(file_path: Path, module_name: str = "test_module"):
    """Load a Python module from a file path."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Could not load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_module_from_code(code: str, module_name: str = "test_module"):
    """Load a Python module from code string."""
    spec = importlib.util.spec_from_loader(module_name, loader=None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    exec(code, module.__dict__)
    return module


def verify_single_from_jsonl(
    original_file: Path,
    converted_code: str,
    seed: int = 42,
    use_cuda: bool = True,
    tolerance: float = 1e-5
) -> Tuple[bool, Optional[str], Optional[float]]:
    """
    Verify converted code from JSONL by comparing with original Model.
    
    Returns:
        (success, error_message, max_diff)
    """
    try:
        # Load original module
        original_module = load_module_from_file(original_file, "original_module")
        
        # Check required components
        if not hasattr(original_module, 'Model'):
            return False, "Original file missing 'Model' class", None
        if not hasattr(original_module, 'get_inputs'):
            return False, "Original file missing 'get_inputs' function", None
        if not hasattr(original_module, 'get_init_inputs'):
            return False, "Original file missing 'get_init_inputs' function", None
        
        # Load converted code
        converted_module = load_module_from_code(converted_code, "converted_module")
        
        # Check required components - support both naming conventions
        get_inputs_func = None
        fused_operator_func = None
        
        if hasattr(converted_module, 'get_inputs2'):
            get_inputs_func = converted_module.get_inputs2
            fused_operator_func = converted_module.fused_operator2
        elif hasattr(converted_module, 'get_inputs'):
            get_inputs_func = converted_module.get_inputs
            if hasattr(converted_module, 'fused_operator2'):
                fused_operator_func = converted_module.fused_operator2
            elif hasattr(converted_module, 'fused_operator'):
                fused_operator_func = converted_module.fused_operator
            else:
                return False, "Converted code missing 'fused_operator' or 'fused_operator2' function", None
        else:
            return False, "Converted code missing 'get_inputs' or 'get_inputs2' function", None
        
        # Run original model
        set_seed(seed)
        try:
            init_inputs = original_module.get_init_inputs()
            model = original_module.Model(*init_inputs)
            if use_cuda and torch.cuda.is_available():
                model = model.cuda()
            
            forward_inputs = original_module.get_inputs()
            if use_cuda and torch.cuda.is_available():
                forward_inputs = [v.cuda() for v in forward_inputs]
            
            with torch.no_grad():
                y1 = model(*forward_inputs)
                if isinstance(y1, tuple):
                    y1 = y1[0]
        except Exception as e:
            return False, f"Error running original model: {str(e)}", None
        
        # Run converted functional version
        set_seed(seed)
        try:
            functional_inputs = get_inputs_func()
            if use_cuda and torch.cuda.is_available():
                functional_inputs = [v.cuda() for v in functional_inputs]
            
            with torch.no_grad():
                y2_result = fused_operator_func(*functional_inputs)
                # Handle both list and tensor returns
                if isinstance(y2_result, list):
                    if len(y2_result) == 0:
                        return False, "fused_operator returned empty list", None
                    y2 = y2_result[0]
                elif isinstance(y2_result, torch.Tensor):
                    y2 = y2_result
                else:
                    return False, f"fused_operator returned unexpected type: {type(y2_result)}", None
        except Exception as e:
            return False, f"Error running converted model: {str(e)}", None
        
        # Compare outputs
        try:
            # Check shapes match
            if y1.shape != y2.shape:
                return False, f"Shape mismatch: original {y1.shape} vs converted {y2.shape}", None
            
            # Check dtypes match (or are compatible)
            if y1.dtype != y2.dtype:
                # Try to convert
                y2 = y2.to(y1.dtype)
            
            # Calculate difference
            diff = (y1 - y2).norm() / y1.norm()
            
            # Check if within tolerance
            if diff > tolerance:
                return False, f"Relative difference {diff:.2e} exceeds tolerance {tolerance:.2e}", diff
            
            return True, None, diff
            
        except Exception as e:
            return False, f"Error comparing outputs: {str(e)}", None
            
    except Exception as e:
        error_msg = f"Unexpected error: {str(e)}\n{traceback.format_exc()}"
        return False, error_msg, None


def verify_single_file(
    original_file: Path,
    converted_file: Path,
    seed: int = 42,
    use_cuda: bool = True,
    tolerance: float = 1e-5
) -> Tuple[bool, Optional[str], Optional[float]]:
    """
    Verify a single converted file by comparing outputs.
    
    Returns:
        (success, error_message, max_diff)
    """
    try:
        # Load original module
        original_module = load_module_from_file(original_file, "original_module")
        
        # Check required components
        if not hasattr(original_module, 'Model'):
            return False, "Original file missing 'Model' class", None
        if not hasattr(original_module, 'get_inputs'):
            return False, "Original file missing 'get_inputs' function", None
        if not hasattr(original_module, 'get_init_inputs'):
            return False, "Original file missing 'get_init_inputs' function", None
        
        # Load converted module
        converted_code = converted_file.read_text()
        converted_module = load_module_from_code(converted_code, "converted_module")
        
        # Check required components - support both naming conventions
        get_inputs_func = None
        fused_operator_func = None
        
        if hasattr(converted_module, 'get_inputs2'):
            get_inputs_func = converted_module.get_inputs2
            fused_operator_func = converted_module.fused_operator2
        elif hasattr(converted_module, 'get_inputs'):
            get_inputs_func = converted_module.get_inputs
            if hasattr(converted_module, 'fused_operator2'):
                fused_operator_func = converted_module.fused_operator2
            elif hasattr(converted_module, 'fused_operator'):
                fused_operator_func = converted_module.fused_operator
            else:
                return False, "Converted file missing 'fused_operator' or 'fused_operator2' function", None
        else:
            return False, "Converted file missing 'get_inputs' or 'get_inputs2' function", None
        
        # Run original model
        set_seed(seed)
        try:
            init_inputs = original_module.get_init_inputs()
            model = original_module.Model(*init_inputs)
            if use_cuda and torch.cuda.is_available():
                model = model.cuda()
            
            forward_inputs = original_module.get_inputs()
            if use_cuda and torch.cuda.is_available():
                forward_inputs = [v.cuda() for v in forward_inputs]
            
            with torch.no_grad():
                y1 = model(*forward_inputs)
                if isinstance(y1, tuple):
                    y1 = y1[0]
        except Exception as e:
            return False, f"Error running original model: {str(e)}", None
        
        # Run converted functional version
        set_seed(seed)
        try:
            functional_inputs = get_inputs_func()
            if use_cuda and torch.cuda.is_available():
                functional_inputs = [v.cuda() for v in functional_inputs]
            
            with torch.no_grad():
                y2_result = fused_operator_func(*functional_inputs)
                # Handle both list and tensor returns
                if isinstance(y2_result, list):
                    if len(y2_result) == 0:
                        return False, "fused_operator returned empty list", None
                    y2 = y2_result[0]
                elif isinstance(y2_result, torch.Tensor):
                    y2 = y2_result
                else:
                    return False, f"fused_operator returned unexpected type: {type(y2_result)}", None
        except Exception as e:
            return False, f"Error running converted model: {str(e)}", None
        
        # Compare outputs
        try:
            # Check shapes match
            if y1.shape != y2.shape:
                return False, f"Shape mismatch: original {y1.shape} vs converted {y2.shape}", None
            
            # Check dtypes match (or are compatible)
            if y1.dtype != y2.dtype:
                # Try to convert
                y2 = y2.to(y1.dtype)
            
            # Calculate difference
            diff = (y1 - y2).norm() / y1.norm()
            
            # Check if within tolerance
            if diff > tolerance:
                return False, f"Relative difference {diff:.2e} exceeds tolerance {tolerance:.2e}", diff
            
            return True, None, diff
            
        except Exception as e:
            return False, f"Error comparing outputs: {str(e)}", None
            
    except Exception as e:
        error_msg = f"Unexpected error: {str(e)}\n{traceback.format_exc()}"
        return False, error_msg, None


def verify_directory(
    original_dir: Path,
    converted_dir: Path,
    seed: int = 42,
    use_cuda: bool = True,
    tolerance: float = 1e-5,
    verbose: bool = True
) -> dict:
    """
    Verify all converted files in a directory.
    
    Returns:
        Dictionary with statistics about verification results
    """
    # Find all Python files, sorted by index
    original_files = get_sorted_original_files(original_dir)
    
    results = {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "errors": [],
        "max_diffs": []
    }
    
    print(f"Verifying {len(original_files)} files...")
    print(f"Original directory: {original_dir}")
    print(f"Converted directory: {converted_dir}")
    print(f"Seed: {seed}, CUDA: {use_cuda}, Tolerance: {tolerance}")
    print()
    
    for original_file in original_files:
        converted_file = converted_dir / original_file.name
        results["total"] += 1
        
        if not converted_file.exists():
            error_msg = f"Converted file not found: {converted_file.name}"
            results["errors"].append((original_file.name, error_msg))
            results["failed"] += 1
            if verbose:
                print(f"✗ {original_file.name}: {error_msg}")
            continue
        
        success, error_msg, max_diff = verify_single_file(
            original_file, converted_file, seed, use_cuda, tolerance
        )
        
        if success:
            results["passed"] += 1
            if max_diff is not None:
                results["max_diffs"].append(max_diff)
            if verbose:
                print(f"✓ {original_file.name} (max_diff: {max_diff:.2e})")
        else:
            results["failed"] += 1
            results["errors"].append((original_file.name, error_msg))
            if verbose:
                print(f"✗ {original_file.name}: {error_msg}")
    
    return results


def print_summary(results: dict):
    """Print summary of verification results."""
    print()
    print("=" * 60)
    print("Verification Summary")
    print("=" * 60)
    print(f"Total files: {results['total']}")
    print(f"Passed: {results['passed']}")
    print(f"Failed: {results['failed']}")
    
    if results['max_diffs']:
        print(f"Max difference range: {min(results['max_diffs']):.2e} - {max(results['max_diffs']):.2e}")
        print(f"Mean max difference: {sum(results['max_diffs']) / len(results['max_diffs']):.2e}")
    
    if results['errors']:
        print()
        print("Errors:")
        for filename, error in results['errors']:
            print(f"  {filename}: {error}")
    
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Verify converted KernelBench models"
    )
    parser.add_argument(
        "--original-dir",
        type=str,
        default="/mnt/data-s2/siqi/KernelBench/KernelBench/level3",
        help="Directory containing original Model files"
    )
    parser.add_argument(
        "--converted-dir",
        type=str,
        default="/mnt/data-s2/siqi/KernelBench/KernelBench/level3_trace_converted2",
        help="Directory containing converted functional files"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for testing"
    )
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        help="Disable CUDA (use CPU only)"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=1e-5,
        help="Tolerance for numerical comparison"
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Only print summary, not individual results"
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Verify a single file (relative to directories)"
    )
    parser.add_argument(
        "--jsonl",
        type=str,
        default=None,
        help="Verify from JSONL file (converted code in 'pytorch' field)"
    )
    
    args = parser.parse_args()
    
    original_dir = Path(args.original_dir)
    converted_dir = Path(args.converted_dir)
    
    if not original_dir.exists():
        print(f"Error: Original directory does not exist: {original_dir}")
        sys.exit(1)
    
    if not converted_dir.exists():
        print(f"Error: Converted directory does not exist: {converted_dir}")
        sys.exit(1)
    
    use_cuda = not args.no_cuda and torch.cuda.is_available()
    
    if args.jsonl:
        # Verify from JSONL file
        jsonl_file = Path(args.jsonl)
        if not jsonl_file.exists():
            print(f"Error: JSONL file does not exist: {jsonl_file}")
            sys.exit(1)
        
        if not original_dir.exists():
            print(f"Error: Original directory does not exist: {original_dir}")
            sys.exit(1)
        
        results = {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "errors": [],
            "max_diffs": []
        }
        
        print(f"Verifying from JSONL: {jsonl_file}")
        print(f"Original directory: {original_dir}")
        print(f"Seed: {args.seed}, CUDA: {use_cuda}, Tolerance: {args.tolerance}")
        print()
        
        with open(jsonl_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                
                try:
                    entry = json.loads(line)
                    if 'pytorch' not in entry:
                        print(f"  Line {line_num}: Missing 'pytorch' field, skipping")
                        continue
                    
                    converted_code = entry['pytorch']
                    
                    # Try to find corresponding original file
                    # Load files sorted by index
                    original_files = get_sorted_original_files(original_dir)
                    
                    original_file = None
                    if 'filename' in entry:
                        original_file = original_dir / entry['filename']
                    elif 'id' in entry:
                        # Try to match by index/ID
                        if 0 <= entry['id'] < len(original_files):
                            original_file = original_files[entry['id']]
                    
                    if original_file is None or not original_file.exists():
                        # Try to match by line number (assuming 1-based indexing)
                        if 0 <= line_num - 1 < len(original_files):
                            original_file = original_files[line_num - 1]
                    
                    if original_file is None or not original_file.exists():
                        error_msg = f"Could not find original file for line {line_num}"
                        results["errors"].append((f"line_{line_num}", error_msg))
                        results["failed"] += 1
                        if not args.quiet:
                            print(f"✗ Line {line_num}: {error_msg}")
                        continue
                    
                    results["total"] += 1
                    success, error_msg, max_diff = verify_single_from_jsonl(
                        original_file, converted_code, args.seed, use_cuda, args.tolerance
                    )
                    
                    if success:
                        results["passed"] += 1
                        if max_diff is not None:
                            results["max_diffs"].append(max_diff)
                        if not args.quiet:
                            print(f"✓ Line {line_num} ({original_file.name}) (max_diff: {max_diff:.2e})")
                    else:
                        results["failed"] += 1
                        results["errors"].append((f"line_{line_num}_{original_file.name}", error_msg))
                        if not args.quiet:
                            print(f"✗ Line {line_num} ({original_file.name}): {error_msg}")
                
                except json.JSONDecodeError as e:
                    error_msg = f"Invalid JSON on line {line_num}: {str(e)}"
                    results["errors"].append((f"line_{line_num}", error_msg))
                    results["failed"] += 1
                    if not args.quiet:
                        print(f"✗ Line {line_num}: {error_msg}")
                except Exception as e:
                    error_msg = f"Error processing line {line_num}: {str(e)}"
                    results["errors"].append((f"line_{line_num}", error_msg))
                    results["failed"] += 1
                    if not args.quiet:
                        print(f"✗ Line {line_num}: {error_msg}")
        
        print_summary(results)
        
        if results['failed'] > 0:
            sys.exit(1)
        else:
            sys.exit(0)
    
    elif args.file:
        # Verify single file
        original_file = original_dir / args.file
        converted_file = converted_dir / args.file
        
        if not original_file.exists():
            print(f"Error: Original file not found: {original_file}")
            sys.exit(1)
        
        if not converted_file.exists():
            print(f"Error: Converted file not found: {converted_file}")
            sys.exit(1)
        
        print(f"Verifying: {args.file}")
        success, error_msg, max_diff = verify_single_file(
            original_file, converted_file, args.seed, use_cuda, args.tolerance
        )
        
        if success:
            print(f"✓ PASSED (max_diff: {max_diff:.2e})")
            sys.exit(0)
        else:
            print(f"✗ FAILED: {error_msg}")
            sys.exit(1)
    else:
        # Verify all files in directory
        results = verify_directory(
            original_dir,
            converted_dir,
            args.seed,
            use_cuda,
            args.tolerance,
            verbose=not args.quiet
        )
        
        print_summary(results)
        
        if results['failed'] > 0:
            sys.exit(1)
        else:
            sys.exit(0)


if __name__ == "__main__":
    main()

