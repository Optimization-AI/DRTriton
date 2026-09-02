import json
import re
import sys
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np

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

def normalize_operation_name(op_name: str) -> str:
    """
    Normalize operation names by merging dimension-specific operations into generic forms.
    e.g., 'nn.functional.conv1d' -> 'nn.functional.convnd'
    """
    if not op_name:
        return op_name
    
    # Pattern to match operations with dimension suffix (1d, 2d, 3d)
    # Match patterns like: conv1d, conv2d, conv3d, max_pool1d, etc.
    pattern = r'^(.+?)([123]d)$'
    match = re.match(pattern, op_name)
    
    if match:
        base_name = match.group(1)
        # Check if this is one of the operations we want to normalize
        if base_name in ['nn.functional.conv_transpose', 'nn.functional.max_pool', 
                         'nn.functional.avg_pool', 'nn.functional.conv']:
            return base_name + 'nd'
    
    return op_name

def extract_main_operation_from_code(code: str) -> list[str]:
    """
    Extract all operations from fused_operator function.
    Returns a list of operation names (e.g., ['add', 'matmul', 'nn.functional.relu'])
    Normalizes dimension-specific operations to generic forms.
    """
    if not code:
        return ["unknown"]
    
    operations = set()  # Use set to avoid duplicates
    excluded_ops = {'import', 'cuda', 'ones', 'zeros', 'randn', 'float32'}
    
    # Extract the fused_operator function body
    fused_op_match = re.search(r'def fused_operator\([^)]*\):\s*(.*?)(?=\ndef |\Z)', code, re.MULTILINE | re.DOTALL)
    if fused_op_match:
        fused_op_body = fused_op_match.group(1)
        # Look for all tensor_X = torch.operation_name(...) patterns
        pattern = r'tensor_\w+\s*=\s*torch\.([a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*)'
        matches = re.findall(pattern, fused_op_body)
        for op_name in matches:
            # Filter out input operations
            if op_name not in excluded_ops:
                operations.add(normalize_operation_name(op_name))
    
    # Return list of operations, or ["unknown"] if none found
    return list(operations) if operations else ["unknown"]

def compute_operator_stats(data):
    """Compute operator-level statistics for a dataset"""
    operator_stats = defaultdict(lambda: {'total': 0, 'success': 0, 'scores': [], 'speedups': []})
    
    for item in data:
        if isinstance(item["score"], list):
            score = item["score"][0]
        else:
            score = item["score"]
        
        # Extract all operators from pytorch code
        pytorch_code = item.get("pytorch", "")
        operators = extract_main_operation_from_code(pytorch_code)
        
        # Update stats for each operator found in this code sample
        for operator in operators:
            operator_stats[operator]['total'] += 1
            operator_stats[operator]['scores'].append(score)
            if score == 1.5:
                operator_stats[operator]['success'] += 1
            
            # Collect speedup if available
            if "speedup" in item:
                if isinstance(item["speedup"], list):
                    speedup = item["speedup"][0]
                else:
                    speedup = item["speedup"]
                if speedup:
                    operator_stats[operator]['speedups'].append(speedup)
    
    return dict(operator_stats)

def get_file_name(file_path):
    """Extract clean file name from path"""
    return file_path.name.replace('_annotated.json', '').replace('_annotated.jsonl', '').replace('.json', '').replace('.jsonl', '')

def main():
    """Analyze operator success rates for one or more annotated files"""
    if len(sys.argv) < 2:
        print("Usage: python op_success_rate.py <annotated_file_path> [<annotated_file_path2> ...]")
        print("Example: python op_success_rate.py evaluation_results/test_op/file1_annotated.json file2_annotated.json")
        sys.exit(1)
    
    file_paths = [Path(arg) for arg in sys.argv[1:]]
    
    # Validate all files exist
    for file_path in file_paths:
        if not file_path.exists():
            print(f"Error: File not found: {file_path}")
            sys.exit(1)
    
    # Process all files
    all_file_stats = {}
    all_operators = set()
    
    for file_path in file_paths:
        file_name = get_file_name(file_path)
        print(f"\nProcessing: {file_name}")
        
        try:
            data = load_json_file(file_path)
            operator_stats = compute_operator_stats(data)
            all_file_stats[file_name] = operator_stats
            all_operators.update(operator_stats.keys())
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    # Print operator-level success rates for each file
    for file_name, operator_stats in all_file_stats.items():
        print("\n" + "="*100)
        print(f"Operator-Level Success Rates: {file_name}")
        print("="*100)
        print(f"{'Operator':<50} {'Total':<10} {'Success':<10} {'Success%':<12} {'Avg Score':<12} {'Avg Speedup':<12}")
        print("="*100)
        
        # Sort by total count (descending) then by success rate (descending)
        sorted_operators = sorted(
            operator_stats.items(),
            key=lambda x: (x[1]['total'], x[1]['success'] / x[1]['total'] if x[1]['total'] > 0 else 0),
            reverse=True
        )
        
        for operator, stats in sorted_operators:
            total = stats['total']
            success = stats['success']
            success_pct = (success / total * 100) if total > 0 else 0
            avg_score = sum(stats['scores']) / len(stats['scores']) if stats['scores'] else 0
            avg_speedup = sum(stats['speedups']) / len(stats['speedups']) if stats['speedups'] else 0
            print(f"{operator:<50} {total:<10} {success:<10} {success_pct:<12.2f} {avg_score:<12.3f} {avg_speedup:<12.3f}")
    
    print("\n" + "="*100)
    
    # Prepare data for grouped histogram
    file_names = list(all_file_stats.keys())
    num_files = len(file_names)
    
    # Sort operators by success rate in the first file (decreasing order)
    first_file_name = file_names[0]
    first_file_stats = all_file_stats[first_file_name]
    
    # Calculate success rates for first file and sort
    operator_success_rates = []
    for operator in all_operators:
        if operator in first_file_stats:
            stats = first_file_stats[operator]
            success_pct = (stats['success'] / stats['total'] * 100) if stats['total'] > 0 else 0
        else:
            success_pct = 0
        operator_success_rates.append((operator, success_pct))
    
    # Sort by success rate (decreasing), then by operator name for ties
    sorted_operators_list = [op for op, _ in sorted(operator_success_rates, key=lambda x: (-x[1], x[0]))]
    num_operators = len(sorted_operators_list)
    
    # Collect success rates for each file and operator
    success_rate_matrix = []
    for file_name in file_names:
        rates = []
        for operator in sorted_operators_list:
            if operator in all_file_stats[file_name]:
                stats = all_file_stats[file_name][operator]
                success_pct = (stats['success'] / stats['total'] * 100) if stats['total'] > 0 else 0
                rates.append(success_pct)
            else:
                rates.append(0)  # Operator not present in this file
        success_rate_matrix.append(rates)
    
    # Create grouped bar chart
    fig, ax = plt.subplots(figsize=(max(12, num_operators * 0.5), 6))
    
    x = np.arange(num_operators)
    width = 0.8 / num_files if num_files > 1 else 0.8
    
    # Color palette for different files
    colors = plt.cm.tab10(np.linspace(0, 1, num_files))
    
    for i, (file_name, rates) in enumerate(zip(file_names, success_rate_matrix)):
        offset = (i - (num_files - 1) / 2) * width if num_files > 1 else 0
        ax.bar(x + offset, rates, width, label=file_name, color=colors[i], alpha=0.7)
    
    ax.set_xlabel('Operator', fontsize=12)
    ax.set_ylabel('Success Rate (%)', fontsize=12)
    ax.set_title('Operator Success Rate Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    
    # Identify operators with zero success rate in all files
    zero_success_operators = set()
    for i, operator in enumerate(sorted_operators_list):
        all_zero = True
        for rates in success_rate_matrix:
            if rates[i] > 0:
                all_zero = False
                break
        if all_zero:
            zero_success_operators.add(operator)
    
    # Set x-axis labels with color coding
    labels = ax.set_xticklabels(sorted_operators_list, rotation=45, ha='right')
    for label in labels:
        if label.get_text() in zero_success_operators:
            label.set_color('red')
    
    ax.legend(loc='best')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    # Save the plot
    if len(file_paths) == 1:
        output_path = file_paths[0].parent / f"{get_file_name(file_paths[0])}_success_rate_histogram.png"
    else:
        # Use the directory of the first file
        output_path = file_paths[0].parent / "operator_success_rate_comparison.png"
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nHistogram saved to: {output_path}")
    
    # Create average speedup histogram
    # Collect average speedups for each file and operator
    avg_speedup_matrix = []
    for file_name in file_names:
        avg_speedups = []
        for operator in sorted_operators_list:
            if operator in all_file_stats[file_name]:
                stats = all_file_stats[file_name][operator]
                if stats['speedups']:
                    avg_speedup = sum(stats['speedups']) / len(stats['speedups'])
                else:
                    avg_speedup = 0  # No speedup data available
            else:
                avg_speedup = 0  # Operator not present in this file
            avg_speedups.append(avg_speedup)
        avg_speedup_matrix.append(avg_speedups)
    
    # Create grouped bar chart for average speedup
    fig2, ax2 = plt.subplots(figsize=(max(12, num_operators * 0.5), 6))
    
    # Convert to numpy array for easier handling of zeros in log scale
    avg_speedup_array = np.array(avg_speedup_matrix)
    # Replace zeros with a very small positive value for log scale (0.001)
    avg_speedup_array = np.where(avg_speedup_array > 0, avg_speedup_array, 0.001)
    
    for i, (file_name, avg_speedups) in enumerate(zip(file_names, avg_speedup_array)):
        offset = (i - (num_files - 1) / 2) * width if num_files > 1 else 0
        ax2.bar(x + offset, avg_speedups, width, label=file_name, color=colors[i], alpha=0.7)
    
    ax2.set_xlabel('Operator', fontsize=12)
    ax2.set_ylabel('Average Speedup (log scale)', fontsize=12)
    ax2.set_title('Average Speedup Comparison', fontsize=14, fontweight='bold')
    ax2.set_yscale('log')  # Set y-axis to log scale
    ax2.set_xticks(x)
    
    # Identify operators with zero average speedup in all files (using original values)
    zero_speedup_operators = set()
    for i, operator in enumerate(sorted_operators_list):
        all_zero = True
        for avg_speedups in avg_speedup_matrix:
            if avg_speedups[i] > 0:
                all_zero = False
                break
        if all_zero:
            zero_speedup_operators.add(operator)
    
    # Set x-axis labels with color coding
    labels2 = ax2.set_xticklabels(sorted_operators_list, rotation=45, ha='right')
    for label in labels2:
        if label.get_text() in zero_speedup_operators:
            label.set_color('red')
    
    # Add a horizontal line at speedup = 1.0 for reference
    ax2.axhline(y=1.0, color='black', linestyle='--', linewidth=1, alpha=0.5, label='1x speedup')
    
    ax2.legend(loc='best')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    # Save the average speedup plot
    if len(file_paths) == 1:
        output_path_speedup = file_paths[0].parent / f"{get_file_name(file_paths[0])}_avg_speedup_histogram.png"
    else:
        # Use the directory of the first file
        output_path_speedup = file_paths[0].parent / "operator_avg_speedup_comparison.png"
    
    plt.savefig(output_path_speedup, dpi=300, bbox_inches='tight')
    print(f"Average speedup histogram saved to: {output_path_speedup}")
    
    # Optionally display the plot (uncomment if you want to show it)
    # plt.show()

if __name__ == '__main__':
    main()

