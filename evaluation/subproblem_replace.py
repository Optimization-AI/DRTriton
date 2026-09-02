import json
import argparse
import re
from pathlib import Path


def find_subproblem_location(original_ops, subproblem_ops):
    """Find the start and end line indices of a subproblem in the original operations
    
    Args:
        original_ops: List of operation strings from original code
        subproblem_ops: List of operation strings from subproblem
    
    Returns:
        Tuple of (start_index, end_index) or None if not found
    """
    subproblem_len = len(subproblem_ops)
    
    for i in range(len(original_ops) - subproblem_len + 1):
        # Check if subproblem matches at position i
        if original_ops[i:i+subproblem_len] == subproblem_ops:
            return (i, i + subproblem_len - 1)
    
    return None


def parse_operations(code):
    """Extract operations from fused_operator function"""
    lines = code.strip().split('\n')
    operations = []
    in_function = False
    
    for line in lines:
        if 'def fused_operator' in line:
            in_function = True
            continue
        if in_function and re.search(r'\breturn\b', line):
            break
        if in_function and '=' in line and 'tensor_' in line:
            operations.append(line.strip())
    
    return operations


def rename_triton_function(triton_code: str) -> str:
    """Rename triton_fused_operator to _triton_fused_operator in the Triton code"""
    # Replace function definition
    triton_code = re.sub(
        r'\bdef triton_fused_operator\b',
        'def _triton_fused_operator',
        triton_code
    )
    return triton_code


def rename_main_fused_operator(code: str) -> str:
    """Rename the main fused_operator to triton_fused_operator"""
    # Replace function definition
    code = re.sub(
        r'\bdef fused_operator\b',
        'def triton_fused_operator',
        code
    )
    return code


def replace_subproblem_with_triton(original_pytorch_code, subproblem_pytorch_code, triton_code):
    """Replace a subproblem in the original PyTorch code with its Triton implementation
    
    Args:
        original_pytorch_code: Original PyTorch code string
        subproblem_pytorch_code: Subproblem PyTorch code string
        triton_code: Triton implementation code string
    
    Returns:
        Modified PyTorch code with subproblem replaced by Triton call, or None if failed
    """
    try:
        # Parse operations from both codes
        original_ops = parse_operations(original_pytorch_code)
        subproblem_ops = parse_operations(subproblem_pytorch_code)
        
        if not original_ops or not subproblem_ops:
            return None
        
        # Find where the subproblem appears in the original
        location = find_subproblem_location(original_ops, subproblem_ops)

        if location is None:
            return None
        
        start_idx, end_idx = location
        
        # Extract information from subproblem to create the replacement call
        # Get the output tensor from the last operation of the subproblem
        last_op = subproblem_ops[-1]
        lhs = last_op.split('=', 1)[0].strip()
        if ',' in lhs:
            tuple_match = re.match(r'^\(?(\w+(?:\s*,\s*\w+)+)\)?\s*$', lhs)
            if not tuple_match:
                return None
            lhs_clean = lhs.strip('()')
            output_tensor = ", ".join([name.strip() for name in lhs_clean.split(',')])
        else:
            output_match = re.search(r'(\w+)\s*=', last_op)
            if not output_match:
                return None
            output_tensor = output_match.group(1)
        
        # Get input tensors from the subproblem operations
        subproblem_intermediate = set()
        for op in subproblem_ops:
            lhs = op.split('=', 1)[0].strip()
            if ',' in lhs:
                tuple_match = re.match(r'^\(?(\w+(?:\s*,\s*\w+)+)\)?\s*$', lhs)
                if tuple_match:
                    lhs_clean = lhs.strip('()')
                    for name in lhs_clean.split(','):
                        subproblem_intermediate.add(name.strip())
            else:
                match = re.search(r'(\w+)\s*=', op)
                if match:
                    subproblem_intermediate.add(match.group(1))
        
        input_tensors = set()
        for op in subproblem_ops:
            rhs = op.split('=', 1)[1]
            tensor_refs = re.findall(r'\b(tensor_\d+)\b', rhs)
            for tensor in tensor_refs:
                if tensor not in subproblem_intermediate:
                    input_tensors.add(tensor)
        
        # Create the Triton function call (use _triton_fused_operator for subproblems)
        input_list = ', '.join(sorted(input_tensors))
        triton_call = f"{output_tensor}, = _triton_fused_operator({input_list})"
        
        # Build the new code
        lines = original_pytorch_code.strip().split('\n')
        new_lines = []
        
        # Find the start of fused_operator function
        in_function = False
        ops_encountered = 0
        
        for line in lines:
            if 'def fused_operator' in line:
                in_function = True
                new_lines.append(line)
                continue
            
            if not in_function:
                # new_lines.append(line)
                continue
            
            if re.search(r'\breturn\b', line):
                new_lines.append(line)
                in_function = False
                continue
            
            # Check if this is an operation line
            if '=' in line and 'tensor_' in line:
                if ops_encountered == start_idx:
                    # Replace the subproblem with Triton call
                    indent = len(line) - len(line.lstrip())
                    new_lines.append(' ' * indent + triton_call)
                    
                if ops_encountered < start_idx or ops_encountered > end_idx:
                    # Keep operations outside the subproblem
                    new_lines.append(line)
                
                ops_encountered += 1
            else:
                new_lines.append(line)
        
        # Now prepend the Triton code (removing the <triton_code> tags if present)
        triton_code_clean = triton_code.strip()
        # Use regex to extract content between tags if present
        matches = re.findall(r'<triton_code>(.*?)</triton_code>', triton_code_clean, re.DOTALL)
        if matches:
            triton_code_clean = matches[-1].strip()
            if '<triton_code>' in triton_code_clean:
                triton_code_clean = triton_code_clean.split('<triton_code>')[-1].strip()
        else:
            return None

        # Rename triton_fused_operator to _triton_fused_operator in the subproblem Triton code
        triton_code_clean = rename_triton_function(triton_code_clean)
        
        # Combine everything
        combined_code = triton_code_clean + "\n\n" + '\n'.join(new_lines)
        
        # Rename the main fused_operator to triton_fused_operator
        final_code = rename_main_fused_operator(combined_code)
        
        return final_code
    
    except Exception as e:
        print(f"Warning: Error during replacement: {e}")
        return None


def process_item(item):
    """Process a single item and generate all possible Triton replacements
    
    Args:
        item: Dictionary containing 'pytorch', 'subproblems', and 'subproblems_triton'
    
    Returns:
        List of successfully replaced Triton codes
    """
    original_pytorch = item.get('pytorch', '')
    subproblems = item.get('subproblems', [])
    subproblems_triton = item.get('subproblems_triton', [])
    
    if not original_pytorch:
        return []
    
    if len(subproblems) != len(subproblems_triton):
        print(f"Warning: Mismatch in subproblems count ({len(subproblems)}) and triton count ({len(subproblems_triton)})")
        # Use the minimum to avoid index errors
        count = min(len(subproblems), len(subproblems_triton))
    else:
        count = len(subproblems)
    
    triton_replacements = []
    
    for i in range(count):
        subproblem = subproblems[i]
        triton_code = subproblems_triton[i]
        
        # Try to replace the subproblem with Triton
        replaced_code = replace_subproblem_with_triton(
            original_pytorch,
            subproblem,
            triton_code
        )
        
        if replaced_code:
            triton_replacements.append(replaced_code)
    
    return triton_replacements


def main():
    parser = argparse.ArgumentParser(
        description='Replace subproblems with Triton implementations'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Input JSONL file (output from vllm_gen_subproblem.py)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output JSONL file path (default: input_file_with_replacements.jsonl)'
    )
    
    args = parser.parse_args()
    
    # Set default output filename if not provided
    if args.output is None:
        input_path = Path(args.input)
        args.output = str(input_path.parent / f"{input_path.stem}_with_replacements{input_path.suffix}")
    
    print(f"Loading data from {args.input}...")
    with open(args.input, 'r') as f:
        data = [json.loads(line) for line in f]
    
    print(f"Loaded {len(data)} items")
    
    total_subproblems = 0
    successful_replacements = 0
    
    print("\nProcessing items...")
    for idx, item in enumerate(data):
        if (idx + 1) % 10 == 0:
            print(f"Processing item {idx + 1}/{len(data)}...")
        
        triton_replacements = process_item(item)
        item['triton'] = triton_replacements
        item['pytorch'] = 'import torch.nn as nn\n' + 'import torch.nn.functional as F\n' + item['pytorch']
        
        num_subproblems = len(item.get('subproblems', []))
        total_subproblems += num_subproblems
        successful_replacements += len(triton_replacements)
        
        if num_subproblems > 0 and len(triton_replacements) == 0:
            print(f"Warning: Item {idx} had {num_subproblems} subproblems but 0 successful replacements")
    
    # Save results
    output_dir = Path(args.output).parent
    if output_dir and str(output_dir) != '.':
        output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nSaving results to {args.output}...")
    with open(args.output, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')
    
    print("\n" + "="*60)
    print("Processing complete!")
    print(f"Total items: {len(data)}")
    print(f"Total subproblems: {total_subproblems}")
    print(f"Successful replacements: {successful_replacements}")
    if total_subproblems > 0:
        print(f"Success rate: {successful_replacements/total_subproblems*100:.2f}%")
    print(f"Output saved to: {args.output}")
    print("="*60)


if __name__ == "__main__":
    main()