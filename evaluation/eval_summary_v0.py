import argparse
import json
import math
import os
import re
from pathlib import Path
from collections import defaultdict

# Summarize every *_annotated.json / *_annotated.jsonl file found under --in_dir
# (or only the file named by --file).
_parser = argparse.ArgumentParser(description="Summarize annotated evaluation results (Acc, Faster1, geometric-mean speedup, per level)")
_parser.add_argument("--in_dir", default="evaluation_results", help="Directory searched recursively for *_annotated.json[l] files (default: evaluation_results)")
_parser.add_argument("--file", default=None, help="Only summarize the annotated file with this base name")
_args = _parser.parse_args()
in_dir = _args.in_dir
single_file = _args.file

def load_json_file(file_path):
    """Load JSON or JSONL file"""
    if 'jsonl' in str(file_path):
        data = []
        with open(file_path, "r") as f:
            for line in f:
                data.append(json.loads(line))
        return data
    else:
        with open(file_path, "r") as f:
            return json.load(f)

def compute_pass_at_k(scores_list, k):
    """
    Compute pass@k score.
    
    Args:
        scores_list: List of score lists (one per item, may contain None values)
        k: Number of samples to consider (pass@k)
        
    Returns:
        Pass@k score as a percentage
    """
    if not scores_list:
        return 0.0
    
    passed = 0
    for scores in scores_list:
        # Handle both old format (single score) and new format (list of scores)
        if isinstance(scores, list):
            # Consider only first k scores, filter out None values
            scores_to_check = [s for s in scores[:k] if s is not None]
        else:
            # Old format: single score
            scores_to_check = [scores] if scores is not None else []
        
        # Check if at least one passes (score >= 1.5)
        if scores_to_check and any(score >= 1.5 for score in scores_to_check):
            passed += 1
    
    return passed / len(scores_list) * 100.0

def compute_metrics(data):
    """Compute metrics for a dataset (supports both old and new format)"""
    cnt = [0,0,0,0,0]
    acc = [0,0,0,0,0]
    sc = [0,0,0,0,0]
    speedup = [0,0,0,0,0]
    speedup_list = [[],[],[],[],[]]
    speedup_max = [-1e9, -1e9, -1e9, -1e9, -1e9]
    speedup_min = [1e9, 1e9, 1e9, 1e9, 1e9]
    fast1 = [0,0,0,0,0]
    fast2 = [0,0,0,0,0]
    
    # Collect all scores for pass@k calculation
    all_scores_by_level = [[], [], [], [], []]  # One list per level
    
    for idx, item in enumerate(data):
        if "best_score" in item.keys():
            score = item["best_score"]
        else:
            score = item.get("score", 0)
        
        if "difficulty" in item.keys():
            level = item["difficulty"]
        else:
            level = item.get('level', 0)
        
        if "best_speedup" in item.keys():
            sp = item["best_speedup"]
        elif 'speedup' in item.keys():
            sp = item["speedup"]
        else:
            sp = None
        
        if sp and isinstance(sp, list):
            sp = sp[0]
        
        # Handle both old format (single score) and new format (list of scores)
        if isinstance(score, list):
            _score = score[0]
        else:
            _score = score
        
        # if _score >= 1.5:
        #     acc[level] += 1
        
        if sp :
            acc[level] += 1
            speedup_list[level].append(sp)
            speedup[level] += math.log(sp)
            speedup_max[level] = max(speedup_max[level], sp)
            speedup_min[level] = min(speedup_min[level], sp)
            if sp > 1:
                fast1[level] += 1
            if sp > 2:
                fast2[level] += 1
        else:
            speedup_list[level].append(0)
        
        if isinstance(score, list):
            all_scores_by_level[level].append(score)
        else:
            all_scores_by_level[level].append([_score])

        sc[level] += _score
        cnt[level] += 1
    
    # Calculate max number of generations
    max_n = 0
    for level_scores in all_scores_by_level:
        for scores in level_scores:
            if isinstance(scores, list):
                max_n = max(max_n, len([s for s in scores if s is not None]))
            else:
                max_n = max(max_n, 1)
    
    # Calculate pass@k for each level and overall
    # Only calculate pass@1 and pass@n
    pass_at_k_by_level = {}
    for k in [1, max_n]:
        if k > 0:
            pass_at_k_by_level[k] = {}
            for level in range(5):
                if all_scores_by_level[level]:
                    pass_at_k_by_level[k][level] = compute_pass_at_k(all_scores_by_level[level], k)
                else:
                    pass_at_k_by_level[k][level] = 0.0
    
    # Overall pass@k (across all levels)
    all_scores = []
    for level_scores in all_scores_by_level:
        all_scores.extend(level_scores)
    
    overall_pass_at_k = {}
    for k in [1, max_n]:
        if k > 0:
            overall_pass_at_k[k] = compute_pass_at_k(all_scores, k)
    
    return {
        'cnt': cnt,
        'acc': acc,
        'sc': sc,
        'speedup': speedup,
        'speedup_max': speedup_max,
        'speedup_min': speedup_min,
        'speedup_list': speedup_list,
        'fast1': fast1,
        'fast2': fast2,
        'pass_at_k_by_level': pass_at_k_by_level,
        'overall_pass_at_k': overall_pass_at_k,
        'max_k': max_n  # max_n is the total number of generations
    }

# Find all annotated files
annotated_files = []
for root, dirs, files in os.walk(in_dir):
    for file in files:
        if file.endswith('_annotated.json') or file.endswith('_annotated.jsonl'):
            file_path = os.path.join(root, file)
            if single_file is None or file == single_file:
                annotated_files.append(file_path)

annotated_files.sort()

# Process each file and collect metrics
results = []
for file_path in annotated_files:
    try:
        data = load_json_file(file_path)
        metrics = compute_metrics(data)
        file_name = os.path.basename(file_path).replace('_annotated.jsonl', '').replace('_annotated.json', '')
        metrics['file_name'] = file_name
        results.append(metrics)
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        continue

# Print table header
print("\n" + "="*150)
print(f"{'File Name':<80} {'Total':<8} {'Avg Score':<10} {'Acc':<8} {'Faster1%':<10} {'Faster2%':<10} {'Speedup Max':<12} {'Speedup Min':<12} {'Speedup Mean':<12} {'Speedup Mean (Full)':<20}")
print("="*150)

# Print metrics for each file
for result in results:
    file_name = result['file_name']
    total = sum(result['cnt'])
    avg_score = sum(result['sc']) / total
    total_acc = sum(result['acc'])
    total_fast1 = sum(result['fast1'])
    total_fast2 = sum(result['fast2'])
    faster1_pct = (total_fast1 / total * 100)
    faster2_pct = (total_fast2 / total * 100)
    speedup_max_all = max([s for s in result['speedup_max'] if s > -1e8]) if any(s > -1e8 for s in result['speedup_max']) else 0
    speedup_min_all = min([s for s in result['speedup_min'] if s < 1e8]) if any(s < 1e8 for s in result['speedup_min']) else 0
    if total_acc > 0:
        speedup_mean = math.exp(sum(result['speedup']) / total_acc)
    else:
        speedup_mean = 0
    # Geometric mean over ALL samples: failed/unmeasured samples default to speedup=1
    # (log(1) == 0), so this reuses the same log-sum but divides by the full count.
    speedup_mean_full = math.exp(sum(result['speedup']) / total) if total > 0 else 0
    print(f"{file_name:<80} {total:<8} {avg_score:<10.3f} {total_acc:<8} {faster1_pct:<10.2f} {faster2_pct:<10.2f} {speedup_max_all:<12.2f} {speedup_min_all:<12.2f} {speedup_mean:<12.2f} {speedup_mean_full:<20.2f}")

# Print pass@k scores
print("\n" + "="*150)
print("Pass@K Scores (Overall)")
print("="*150)
for result in results:
    file_name = result['file_name']
    max_n = result.get('max_k', 0)
    overall_pass_at_k = result.get('overall_pass_at_k', {})
    
    if max_n > 0:
        header = f"{'File Name':<80} Pass@1% Pass@{max_n}%"
        print(header)
        print("-" * 150)
        
        row = f"{file_name:<80}"
        pass_at_1 = overall_pass_at_k.get(1, 0.0)
        pass_at_n = overall_pass_at_k.get(max_n, 0.0)
        row += f" {pass_at_1:>8.2f} {pass_at_n:>8.2f}"
        print(row)
        print()

# Print pass@k by level
print("\n" + "="*150)
print("Pass@K Scores by Level")
print("="*150)
for result in results:
    file_name = result['file_name']
    max_n = result.get('max_k', 0)
    pass_at_k_by_level = result.get('pass_at_k_by_level', {})
    
    if max_n > 0:
        header = f"{'File Name':<80} {'Level':<8} Pass@1% Pass@{max_n}%"
        print(header)
        print("-" * 150)
        
        for level in range(5):
            if result['cnt'][level] > 0:
                row = f"{file_name:<80} {level:<8}"
                pass_at_1 = pass_at_k_by_level.get(1, {}).get(level, 0.0)
                pass_at_n = pass_at_k_by_level.get(max_n, {}).get(level, 0.0)
                row += f" {pass_at_1:>8.2f} {pass_at_n:>8.2f}"
                print(row)
        print()

# Print per-level breakdown
print("\n" + "="*150)
print("Per-Level Breakdown")
print("="*150)
print(f"{'File Name':<80} {'Level':<8} {'Count':<8} {'Acc':<8} {'Acc%':<10} {'Pass@1%':<10} {'Faster1%':<10} {'Faster2%':<10} {'F25%':<10} {'F50%':<10} {'F75%':<10}")
print("="*150)

for result in results:
    file_name = result['file_name']
    max_n = result.get('max_k', 0)
    pass_at_k_by_level = result.get('pass_at_k_by_level', {})
    
    for level in range(5):
        if result['cnt'][level] > 0:
            acc_count = result['acc'][level]
            acc_pct = acc_count / result['cnt'][level] * 100
            pass_at_1 = pass_at_k_by_level.get(1, {}).get(level, 0.0) if max_n > 0 else 0.0
            faster1_count = result['fast1'][level]
            faster2_count = result['fast2'][level]
            faster1_pct = (faster1_count / result['cnt'][level] * 100) 
            faster2_pct = (faster2_count / result['cnt'][level] * 100)
            spls = result['speedup_list'][level]
            spls = sorted(spls)
            P25 = spls[int(len(spls) * 0.25)]
            P50 = spls[int(len(spls) * 0.50)]
            P75 = spls[int(len(spls) * 0.75)]
            # print(spls)
            print(f"{file_name:<80} {level:<8} {result['cnt'][level]:<8} {acc_count:<8} {acc_pct:<10.2f} {pass_at_1:<10.2f} {faster1_pct:<10.2f} {faster2_pct:<10.2f} {P25:<10.2f} {P50:<10.2f} {P75:<10.2f}")
