import torch
import re
import ast
import json
import argparse
from pathlib import Path

def remove_comments_and_compact(code):
    """Remove comments and compact multi-line calls by parsing AST properly"""
    lines = code.split('\n')
    
    # First pass: remove comments
    cleaned_lines = []
    for line in lines:
        # Remove inline comments (but preserve strings)
        if '#' in line:
            in_string = False
            string_char = None
            for i, char in enumerate(line):
                if char in ['"', "'"] and (i == 0 or line[i-1] != '\\'):
                    if not in_string:
                        in_string = True
                        string_char = char
                    elif char == string_char:
                        in_string = False
                elif char == '#' and not in_string:
                    line = line[:i].rstrip()
                    break
        if line.strip():
            cleaned_lines.append(line)
    
    code_without_comments = '\n'.join(cleaned_lines)
    
    # Parse and reconstruct to get clean operations
    try:
        tree = ast.parse(code_without_comments)
        
        # Reconstruct code manually to preserve imports and compact operations
        result_lines = []
        
        for node in tree.body:
            if isinstance(node, ast.Import):
                # Preserve import statements
                names = ', '.join(alias.name for alias in node.names)
                result_lines.append(f"import {names}")
            elif isinstance(node, ast.ImportFrom):
                # Preserve from...import statements
                names = ', '.join(alias.name for alias in node.names)
                result_lines.append(f"from {node.module} import {names}")
            elif isinstance(node, ast.FunctionDef):
                # Reconstruct function
                result_lines.append(f"\ndef {node.name}({', '.join(arg.arg for arg in node.args.args)}):")
                
                # Process function body
                for stmt in node.body:
                    if isinstance(stmt, ast.Assign):
                        # Get the assignment as a single line
                        target = stmt.targets[0]
                        if isinstance(target, ast.Name):
                            try:
                                # Try using ast.unparse (Python 3.9+)
                                value_str = ast.unparse(stmt.value)
                                result_lines.append(f"    {target.id} = {value_str}")
                            except AttributeError:
                                # Fallback: use compile to get the line from original code
                                line_no = stmt.lineno - 1
                                if line_no < len(cleaned_lines):
                                    # Get this line and following lines until we have a complete statement
                                    stmt_lines = []
                                    for i in range(line_no, len(cleaned_lines)):
                                        stmt_lines.append(cleaned_lines[i].strip())
                                        # Try to compile to see if complete
                                        try:
                                            compile('\n'.join(stmt_lines), '<string>', 'exec')
                                            break
                                        except SyntaxError:
                                            continue
                                    result_lines.append('    ' + ' '.join(stmt_lines))
                        elif isinstance(target, ast.Tuple):
                            # Handle tuple unpacking like: fan_in, _ = init._calculate_fan_in_and_fan_out(tensor)
                            try:
                                value_str = ast.unparse(stmt.value)
                                target_str = ast.unparse(target)
                                result_lines.append(f"    {target_str} = {value_str}")
                            except AttributeError:
                                # Fallback for older Python
                                line_no = stmt.lineno - 1
                                if line_no < len(cleaned_lines):
                                    stmt_lines = []
                                    for i in range(line_no, len(cleaned_lines)):
                                        stmt_lines.append(cleaned_lines[i].strip())
                                        try:
                                            compile('\n'.join(stmt_lines), '<string>', 'exec')
                                            break
                                        except SyntaxError:
                                            continue
                                    result_lines.append('    ' + ' '.join(stmt_lines))
                    elif isinstance(stmt, ast.Expr):
                        # Handle expression statements (like init.kaiming_uniform_(...))
                        try:
                            expr_str = ast.unparse(stmt.value)
                            result_lines.append(f"    {expr_str}")
                        except AttributeError:
                            # Fallback for older Python
                            line_no = stmt.lineno - 1
                            if line_no < len(cleaned_lines):
                                stmt_lines = []
                                for i in range(line_no, len(cleaned_lines)):
                                    stmt_lines.append(cleaned_lines[i].strip())
                                    try:
                                        compile('\n'.join(stmt_lines), '<string>', 'exec')
                                        break
                                    except SyntaxError:
                                        continue
                                result_lines.append('    ' + ' '.join(stmt_lines))
                    elif isinstance(stmt, ast.If):
                        # Handle if statements (like: if fan_in != 0: ...)
                        try:
                            # Get the condition
                            condition_str = ast.unparse(stmt.test)
                            result_lines.append(f"    if {condition_str}:")
                            
                            # Process the if body
                            for substmt in stmt.body:
                                if isinstance(substmt, ast.Assign):
                                    target = substmt.targets[0]
                                    if isinstance(target, ast.Name):
                                        value_str = ast.unparse(substmt.value)
                                        result_lines.append(f"        {target.id} = {value_str}")
                                elif isinstance(substmt, ast.Expr):
                                    expr_str = ast.unparse(substmt.value)
                                    result_lines.append(f"        {expr_str}")
                        except AttributeError:
                            # Fallback for older Python
                            line_no = stmt.lineno - 1
                            if line_no < len(cleaned_lines):
                                # Find the complete if block
                                stmt_lines = []
                                indent_level = None
                                for i in range(line_no, len(cleaned_lines)):
                                    current_line = cleaned_lines[i]
                                    if indent_level is None:
                                        indent_level = len(current_line) - len(current_line.lstrip())
                                    
                                    # Check if we're still in the if block
                                    current_indent = len(current_line) - len(current_line.lstrip())
                                    if current_line.strip() and current_indent <= indent_level and i > line_no:
                                        break
                                    
                                    stmt_lines.append(current_line)
                                
                                for sl in stmt_lines:
                                    result_lines.append(sl)
                    elif isinstance(stmt, ast.Return):
                        try:
                            value_str = ast.unparse(stmt.value)
                            result_lines.append(f"    return {value_str}")
                        except AttributeError:
                            # Fallback for older Python
                            line_no = stmt.lineno - 1
                            if line_no < len(cleaned_lines):
                                result_lines.append('    ' + cleaned_lines[line_no].strip())
        
        return '\n'.join(result_lines)
    
    except Exception as e:
        print(f"Warning: Could not parse with AST: {e}, returning original")
        return code_without_comments


def normalize_function_names(code):
    """Rename get_inputs2, fused_operator2, etc. to get_inputs and fused_operator"""
    code = re.sub(r'\bget_inputs\d+\b', 'get_inputs', code)
    code = re.sub(r'\bfused_operator\d+\b', 'fused_operator', code)
    return code


def preprocess_code(code):
    """Preprocess code: remove comments, compact calls, normalize names"""
    code = remove_comments_and_compact(code)
    code = normalize_function_names(code)
    return code


def parse_original_code(code):
    """Parse the original code to extract operations"""
    lines = code.strip().split('\n')
    
    # Extract operations from fused_operator
    operations = []
    in_function = False
    current_op = []
    paren_depth = 0
    
    for line in lines:
        if 'def fused_operator' in line:
            in_function = True
            continue
        
        if in_function and re.search(r'\breturn\b', line):
            break
        
        if in_function and 'tensor_' in line:
            # Check if this line starts a new assignment
            if '=' in line and not current_op:
                current_op = [line.strip()]
                # Count parentheses to detect multi-line calls
                paren_depth = line.count('(') - line.count(')')
                
                # If parentheses are balanced, we have a complete operation
                if paren_depth == 0:
                    operations.append(' '.join(current_op))
                    current_op = []
            elif current_op:
                # Continue the current operation
                current_op.append(line.strip())
                paren_depth += line.count('(') - line.count(')')
                
                # If parentheses are balanced, operation is complete
                if paren_depth == 0:
                    operations.append(' '.join(current_op))
                    current_op = []
    
    return operations


def get_input_shapes_dynamically(code, use_cuda=True):
    """Run get_inputs() dynamically to get the actual input shapes"""
    device = torch.device('cuda' if use_cuda and torch.cuda.is_available() else 'cpu')
    
    try:
        import math
        from torch.nn import init
        from torch import nn
        
        global_ns = {
            'torch': torch,
            'math': math,
            'init': init,
            'nn': nn,
            '__builtins__': __builtins__
        }
        local_ns = {}
        
        exec(code, global_ns, local_ns)
        get_inputs_fn = local_ns.get('get_inputs')
        
        if get_inputs_fn is None:
            print("Error: get_inputs function not found")
            return None
        
        inputs = get_inputs_fn()
        
        if use_cuda and torch.cuda.is_available():
            inputs = [x.cuda() for x in inputs]
        
        return_match = re.search(r'return\s+\[(.*?)\]', code, re.DOTALL)
        if not return_match:
            print("Error: Could not parse return statement in get_inputs")
            return None
        
        tensor_names_str = return_match.group(1)
        tensor_names_str = ' '.join(tensor_names_str.split())
        tensor_names = [name.strip() for name in tensor_names_str.split(',')]
        
        if len(tensor_names) != len(inputs):
            print(f"Error: Mismatch between tensor names ({len(tensor_names)}) and inputs ({len(inputs)})")
            return None
        
        tensor_shapes = {}
        tensor_dtypes = {}
        for name, tensor in zip(tensor_names, inputs):
            tensor_shapes[name] = list(tensor.shape)
            tensor_dtypes[name] = tensor.dtype
        
        return tensor_shapes, tensor_dtypes
        
    except Exception as e:
        print(f"Error getting input shapes dynamically: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def infer_all_shapes_dynamically(initial_shapes, initial_dtypes, operations, use_cuda=True):
    """Run operations dynamically to infer all tensor shapes"""
    device = torch.device('cuda' if use_cuda and torch.cuda.is_available() else 'cpu')
    
    tensors = {}
    for name, shape in initial_shapes.items():
        dtype = initial_dtypes[name]
        if dtype in [torch.float16, torch.float32, torch.float64]:
            tensors[name] = torch.randn(shape, dtype=dtype, device=device)
        elif dtype in [torch.int8, torch.int16, torch.int32, torch.int64]:
            tensors[name] = torch.zeros(shape, dtype=dtype, device=device)
        elif dtype == torch.bool:
            tensors[name] = torch.randint(0, 2, shape, dtype=dtype, device=device)
        else:
            print(f"Unsupported dtype: {dtype}")
            return None
    
    all_shapes = initial_shapes.copy()
    
    import torch.nn.functional as F
    
    for op in operations:
        # Check for tuple unpacking: tensor_1, tensor_2, ... = ...
        # Split on '=' to get left-hand side, avoiding matches inside function arguments
        if '=' in op:
            parts = op.split('=', 1)
            lhs = parts[0].strip()
            # Check if LHS is a tuple unpacking pattern (contains comma and is all variable names)
            if ',' in lhs:
                # Match pattern: word, word, word (variable names separated by commas)
                # Handles both: tensor_1, tensor_2, ... and (tensor_1, tensor_2, ...)
                tuple_pattern = r'^\(?(\w+(?:\s*,\s*\w+)+)\)?\s*$'
                tuple_match = re.match(tuple_pattern, lhs)
                if tuple_match:
                    # Strip parentheses if present, then extract names
                    lhs_clean = lhs.strip('()')
                    output_names = [name.strip() for name in lhs_clean.split(',')]
                else:
                    tuple_match = None
            else:
                tuple_match = None
        else:
            tuple_match = None
        
        if tuple_match:
            
            local_ns = {'torch': torch, 'F': F, **tensors}
            
            try:
                exec(op, {}, local_ns)
                # Store shapes for all unpacked variables
                # All variables should be in local_ns after exec
                for output_name in output_names:
                    if output_name not in local_ns:
                        print(f"Warning: Variable {output_name} not found after executing: {op}")
                        return None
                    output_tensor = local_ns[output_name]
                    if isinstance(output_tensor, torch.Tensor):
                        all_shapes[output_name] = list(output_tensor.shape)
                        tensors[output_name] = output_tensor
            except Exception as e:
                print(f"Warning: Could not execute operation: {op}")
                print(f"Error: {e}")
                return None
        else:
            # Single variable assignment
            output_match = re.search(r'(\w+)\s*=', op)
            if not output_match:
                continue
            
            output_name = output_match.group(1)
            
            local_ns = {'torch': torch, 'F': F, **tensors}
            
            try:
                exec(op, {}, local_ns)
                if output_name not in local_ns:
                    print(f"Warning: Variable {output_name} not found after executing: {op}")
                    return None
                output_tensor = local_ns[output_name]
                if isinstance(output_tensor, torch.Tensor):
                    all_shapes[output_name] = list(output_tensor.shape)
                    tensors[output_name] = output_tensor
            except Exception as e:
                print(f"Warning: Could not execute operation: {op}")
                print(f"Error: {e}")
                return None
    
    return all_shapes


def extract_subproblem(initial_shapes, all_shapes, operations, start_line, end_line, original_params):
    """Extract a subproblem from the fused_operator"""
    selected_ops = operations[start_line:end_line + 1]
    
    needed_tensors = set()
    intermediate_tensors = set()
    
    for op in selected_ops:
        # Check for tuple unpacking
        # Split on '=' to get left-hand side, avoiding matches inside function arguments
        if '=' in op:
            parts = op.split('=', 1)
            lhs = parts[0].strip()
            # Check if LHS is a tuple unpacking pattern (contains comma and is all variable names)
            if ',' in lhs:
                # Match pattern: word, word, word (variable names separated by commas)
                # Handles both: tensor_1, tensor_2, ... and (tensor_1, tensor_2, ...)
                tuple_pattern = r'^\(?(\w+(?:\s*,\s*\w+)+)\)?\s*$'
                tuple_match = re.match(tuple_pattern, lhs)
                if tuple_match:
                    # Strip parentheses if present, then extract names
                    lhs_clean = lhs.strip('()')
                    output_names = [name.strip() for name in lhs_clean.split(',')]
                    intermediate_tensors.update(output_names)
                else:
                    # Single variable assignment
                    output_match = re.search(r'(\w+)\s*=', op)
                    if output_match:
                        intermediate_tensors.add(output_match.group(1))
            else:
                # Single variable assignment
                output_match = re.search(r'(\w+)\s*=', op)
                if output_match:
                    intermediate_tensors.add(output_match.group(1))
        # If no '=' in op, skip (no assignment)
    
    for op in selected_ops:
        rhs = op.split('=', 1)[1]
        tensor_refs = re.findall(r'\b(tensor_\d+)\b', rhs)
        for tensor in tensor_refs:
            if tensor not in intermediate_tensors:
                needed_tensors.add(tensor)
    
    # Extract final output(s) from the last operation
    last_op = selected_ops[-1]
    # Split on '=' to get left-hand side, avoiding matches inside function arguments
    if '=' in last_op:
        parts = last_op.split('=', 1)
        lhs = parts[0].strip()
        # Check if LHS is a tuple unpacking pattern
        if ',' in lhs:
            # Match pattern: word, word, word (variable names separated by commas)
            # Handles both: tensor_1, tensor_2, ... and (tensor_1, tensor_2, ...)
            tuple_pattern = r'^\(?(\w+(?:\s*,\s*\w+)+)\)?\s*$'
            tuple_match = re.match(tuple_pattern, lhs)
            if tuple_match:
                # Strip parentheses if present, then extract names
                lhs_clean = lhs.strip('()')
                final_outputs = [name.strip() for name in lhs_clean.split(',')]
            else:
                # Single variable assignment
                output_match = re.search(r'(\w+)\s*=', last_op)
                if output_match:
                    final_outputs = [output_match.group(1)]
                else:
                    final_outputs = []
        else:
            # Single variable assignment
            output_match = re.search(r'(\w+)\s*=', last_op)
            if output_match:
                final_outputs = [output_match.group(1)]
            else:
                final_outputs = []
    else:
        final_outputs = []
    
    # Generate the parameter list for fused_operator using only needed tensors
    sorted_needed_tensors = sorted(needed_tensors)
    params_str = ', '.join(sorted_needed_tensors)
    
    result = "import torch\n\n"
    result += "def get_inputs():\n"
    
    for tensor in sorted_needed_tensors:
        if tensor in all_shapes:
            shape = all_shapes[tensor]
            result += f"    {tensor} = torch.randn({shape}, dtype=torch.float32)\n"
    
    result += f"    return [{', '.join(sorted_needed_tensors)}]\n\n"
    
    # Use only the needed tensors as parameters
    result += f"def fused_operator({params_str}):\n"
    for op in selected_ops:
        result += f"    {op}\n"
    result += f"    return [{', '.join(final_outputs)}]\n"
    
    return result


def extract_all_subproblems(code, max_ops=5, max_subs=None, use_cuda=True):
    """Extract all subproblems with at most max_ops consecutive operations"""
    try:
        code = preprocess_code(code)
 
        initial_shapes, initial_dtypes = get_input_shapes_dynamically(code, use_cuda=use_cuda)
        if initial_shapes is None:
            return [], code
        
        operations = parse_original_code(code)
        if not operations:
            return [], code
        
        all_shapes = infer_all_shapes_dynamically(initial_shapes, initial_dtypes, operations, use_cuda=use_cuda)
        if all_shapes is None:
            return [], code
        
        original_params_match = re.search(r'def fused_operator\(([^)]+)\)', code)
        original_params = original_params_match.group(1) if original_params_match else ''
        
        subproblems = []
        num_ops = len(operations)
        subproblems_cnt = 0

        for length in range(1, min(max_ops, num_ops) + 1):
            for start in range(num_ops - length + 1):
                end = start + length - 1
                subproblem = extract_subproblem(
                    initial_shapes, 
                    all_shapes, 
                    operations, 
                    start, 
                    end, 
                    original_params
                )
                subproblems.append(subproblem)
                subproblems_cnt += 1
                if subproblems_cnt == max_subs:
                    break
            if subproblems_cnt == max_subs:
                break
        
        return subproblems, code
    
    except Exception as e:
        print(f"Error processing code: {e}")
        import traceback
        traceback.print_exc()
        return [], code


def process_jsonl_file(input_file, output_file, max_ops=5, max_subs=None, use_cuda=True):
    """Process a JSONL file and extract subproblems"""
    device_name = 'cuda' if use_cuda and torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device_name}")
    
    if use_cuda and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available, using CPU instead")
    
    input_path = Path(input_file)
    output_path = Path(output_file)
    
    if not input_path.exists():
        print(f"Error: Input file '{input_file}' does not exist")
        return
    
    total_lines = 0
    processed_lines = 0
    total_subproblems = 0
    
    with open(input_path, 'r') as infile, open(output_path, 'w') as outfile:
        for line_num, line in enumerate(infile, 1):
            total_lines += 1
            
            try:
                data = json.loads(line.strip())
                
                if 'pytorch' not in data:
                    print(f"Warning: Line {line_num} missing 'pytorch' field, skipping")
                    data['subproblems'] = []
                    outfile.write(json.dumps(data) + '\n')
                    continue
                
                pytorch_code = data['pytorch']
                
                print(f"Processing line {line_num}...", end=' ')
                subproblems, cleaned_code = extract_all_subproblems(pytorch_code, max_ops=max_ops, max_subs=max_subs, use_cuda=use_cuda)
                
                data['subproblems'] = subproblems
                data['pytorch'] = cleaned_code
                outfile.write(json.dumps(data) + '\n')
                
                processed_lines += 1
                total_subproblems += len(subproblems)
                print(f"Extracted {len(subproblems)} subproblems")
                
            except json.JSONDecodeError as e:
                print(f"Error: Line {line_num} is not valid JSON: {e}")
                continue
            except Exception as e:
                print(f"Error processing line {line_num}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    print("\n" + "="*60)
    print(f"Processing complete!")
    print(f"Total lines: {total_lines}")
    print(f"Successfully processed: {processed_lines}")
    print(f"Total subproblems extracted: {total_subproblems}")
    print(f"Output saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Extract subproblems from PyTorch code in JSONL file'
    )
    parser.add_argument('--input', type=str, required=True, help='Input JSONL file path')
    parser.add_argument('--output', type=str, default=None, help='Output JSONL file path')
    parser.add_argument('--max-ops', type=int, default=5, help='Maximum number of operations per subproblem, inclusive (default: 5)')
    parser.add_argument('--max-subs', type=int, default=1024, help='Maximum number of subproblems')
    parser.add_argument('--no-cuda', action='store_true', help='Disable CUDA')
    
    args = parser.parse_args()
    
    if args.output is None:
        input_path = Path(args.input)
        args.output = str(input_path.parent / f"{input_path.stem}_with_subproblems{input_path.suffix}")
    
    process_jsonl_file(args.input, args.output, max_ops=args.max_ops, max_subs=args.max_subs, use_cuda=not args.no_cuda)


if __name__ == "__main__":
    main()