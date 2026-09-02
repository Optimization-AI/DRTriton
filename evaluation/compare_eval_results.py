#!/usr/bin/env python3
"""
Compare two annotated evaluation result files and find samples that are:
- Correct (score == 1.5) in the first file
- Wrong (score < 1.5) in the second file
"""

import json
import argparse
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare two annotated evaluation result files"
    )
    parser.add_argument(
        "--file1",
        type=str,
        required=True,
        help="First JSON file (baseline - samples correct here but wrong in file2)"
    )
    parser.add_argument(
        "--file2",
        type=str,
        required=True,
        help="Second JSON file (comparison - samples wrong here but correct in file1)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file to save the differences (optional)"
    )
    parser.add_argument(
        "--match-by",
        choices=["index", "pytorch"],
        default="index",
        help="How to match samples between files: 'index' (by position) or 'pytorch' (by pytorch code)"
    )
    return parser.parse_args()


def load_json_file(filepath):
    """Load JSON or JSONL file."""
    with open(filepath, 'r') as f:
        if 'jsonl' in filepath.lower():
            data = []
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        else:
            data = json.load(f)
    return data


def find_differences(file1_data, file2_data, match_by="index"):
    """
    Find samples that are correct in file1 but wrong in file2.
    
    Args:
        file1_data: List of samples from first file
        file2_data: List of samples from second file
        match_by: How to match samples - "index" or "pytorch"
    
    Returns:
        List of dictionaries containing the differences
    """
    differences = []
    
    if match_by == "index":
        # Match by index position
        min_len = min(len(file1_data), len(file2_data))
        for i in range(min_len):
            item1 = file1_data[i]
            item2 = file2_data[i]
            
            score1 = item1.get("score", 0)
            score2 = item2.get("score", 0)
            
            # Correct in file1 (score == 1.5) but wrong in file2 (score < 1.5)
            if score1 == 1.5 and score2 < 1.5:
                diff = {
                    "index": i,
                    "level": item1.get("level", "unknown"),
                    "file1_score": score1,
                    "file2_score": score2,
                    "file1_error": item1.get("error_msg", "None"),
                    "file2_error": item2.get("error_msg", "None"),
                    "pytorch": item1.get("pytorch", ""),
                    "file1_generated": item1.get("generated", ""),
                    "file2_generated": item2.get("generated", ""),
                }
                # Add timing info if available
                if "triton_elapsed_time" in item1:
                    diff["file1_triton_time"] = item1.get("triton_elapsed_time")
                    diff["file1_pytorch_time"] = item1.get("pytorch_elapsed_time")
                    diff["file1_speedup"] = item1.get("speedup")
                differences.append(diff)
    
    elif match_by == "pytorch":
        # Match by pytorch code
        # Create a mapping from pytorch code to index in file2
        file2_map = {}
        for idx, item in enumerate(file2_data):
            pytorch_code = item.get("pytorch", "")
            if pytorch_code:
                file2_map[pytorch_code] = idx
        
        for idx1, item1 in enumerate(file1_data):
            pytorch_code = item1.get("pytorch", "")
            if pytorch_code not in file2_map:
                continue  # Skip if not found in file2
            
            idx2 = file2_map[pytorch_code]
            item2 = file2_data[idx2]
            
            score1 = item1.get("score", 0)
            score2 = item2.get("score", 0)
            
            # Correct in file1 but wrong in file2
            if score1 == 1.5 and score2 < 1.5:
                diff = {
                    "file1_index": idx1,
                    "file2_index": idx2,
                    "level": item1.get("level", "unknown"),
                    "file1_score": score1,
                    "file2_score": score2,
                    "file1_error": item1.get("error_msg", "None"),
                    "file2_error": item2.get("error_msg", "None"),
                    "pytorch": pytorch_code,
                    "file1_generated": item1.get("generated", ""),
                    "file2_generated": item2.get("generated", ""),
                }
                # Add timing info if available
                if "triton_elapsed_time" in item1:
                    diff["file1_triton_time"] = item1.get("triton_elapsed_time")
                    diff["file1_pytorch_time"] = item1.get("pytorch_elapsed_time")
                    diff["file1_speedup"] = item1.get("speedup")
                differences.append(diff)
    
    return differences


def main():
    args = parse_args()
    
    print(f"Loading {args.file1}...")
    file1_data = load_json_file(args.file1)
    print(f"  Loaded {len(file1_data)} samples")
    
    print(f"Loading {args.file2}...")
    file2_data = load_json_file(args.file2)
    print(f"  Loaded {len(file2_data)} samples")
    
    print(f"\nComparing files (matching by {args.match_by})...")
    differences = find_differences(file1_data, file2_data, match_by=args.match_by)
    
    print(f"\n{'='*80}")
    print(f"Found {len(differences)} samples that are correct in file1 but wrong in file2")
    print(f"{'='*80}\n")
    
    # Print summary statistics
    if differences:
        level_counts = {}
        for diff in differences:
            level = diff.get("level", "unknown")
            level_counts[level] = level_counts.get(level, 0) + 1
        
        print("Breakdown by level:")
        for level in sorted(level_counts.keys()):
            print(f"  Level {level}: {level_counts[level]} samples")
        print()
        
        # Print first few examples
        print("First 5 examples:")
        print("-" * 80)
        for i, diff in enumerate(differences[:5], 1):
            print(f"\nExample {i}:")
            if "index" in diff:
                print(f"  Index: {diff['index']}")
            else:
                print(f"  File1 Index: {diff['file1_index']}, File2 Index: {diff['file2_index']}")
            print(f"  Level: {diff['level']}")
            print(f"  File1 Score: {diff['file1_score']}")
            print(f"  File2 Score: {diff['file2_score']}")
            print(f"  File2 Error: {diff['file2_error'][:200]}..." if len(diff['file2_error']) > 200 else f"  File2 Error: {diff['file2_error']}")
            print(f"  PyTorch Code (first 200 chars): {diff['pytorch'][:200]}...")
    
    # Save to output file if specified
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(differences, f, indent=2)
        print(f"\nDifferences saved to: {args.output}")
    
    return differences


if __name__ == "__main__":
    main()

