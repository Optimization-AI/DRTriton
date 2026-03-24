"""
Generate sub fused_operator subproblems from kernelbench metadata.

For each record in a kernelbench_meta JSONL, slide a window of size n
over the compute operators in graph_forward (everything after the ph-unpack
block).  For each window:

  - Inputs  = variables referenced inside the window whose values were
              produced *before* the window (ph keys OR earlier intermediates).
  - Output  = the last assignment target in the window.
  - Generate a self-contained pytorch string with get_inputs() + fused_operator().

Usage:
    python generate_subproblems.py \
        --input_file  kernelbench_meta.jsonl \
        --output_file subproblems.jsonl \
        --window_sizes 1 2 3 4 5
"""

import ast
import json
import argparse
import re
from pathlib import Path


# ── dtype helpers ────────────────────────────────────────────────────────────

def init_expr_for_dtype(dtype_str: str, shape: list) -> str:
    """
    Return a torch expression that creates a random tensor of the right dtype.
    shape=[] means a 0-d scalar tensor.
    """
    shape_arg = str(shape) if shape else "[]"

    # normalise: "torch.float32" -> "float32"
    short = dtype_str.replace("torch.", "")

    float_types = {"float16", "float32", "float64",
                   "bfloat16", "half", "float", "double"}
    int_types   = {"int8", "int16", "int32", "int64",
                   "uint8", "uint16", "uint32", "uint64",
                   "long", "short", "byte", "int"}
    bool_types  = {"bool"}

    if short in float_types:
        return f"torch.randn({shape_arg}, dtype=torch.{short})"
    elif short in int_types:
        return f"torch.randint(0, 10, {shape_arg}, dtype=torch.{short})"
    elif short in bool_types:
        return f"torch.randint(0, 2, {shape_arg}, dtype=torch.bool)"
    else:
        # fallback to float32
        return f"torch.randn({shape_arg}, dtype=torch.float32)"


# ── AST helpers ──────────────────────────────────────────────────────────────

def _find_function(tree: ast.Module, name: str):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def get_graph_forward_compute_stmts(src: str):
    """
    Return the list of ast.Assign statements that appear *after* the
    ph-unpack block inside graph_forward(), plus their original source lines.
    Also returns the set of ph keys (available before the compute block).
    """
    tree = ast.parse(src)
    func = _find_function(tree, "graph_forward")
    if func is None:
        raise ValueError("graph_forward() not found")

    src_lines = src.splitlines()

    # Collect ph-unpack statements and find the last one
    ph_keys = []
    last_ph_idx = -1
    for i, stmt in enumerate(func.body):
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.value, ast.Subscript)
            and isinstance(stmt.value.value, ast.Name)
            and stmt.value.value.id == "ph"
        ):
            key_node = stmt.value.slice
            if isinstance(key_node, ast.Constant):
                ph_keys.append(key_node.value)
            last_ph_idx = i

    if last_ph_idx == -1:
        raise ValueError("No ph['...'] unpacking found in graph_forward()")

    # Collect compute statements (assignments only, skip returns)
    compute = []
    for stmt in func.body[last_ph_idx + 1:]:
        if isinstance(stmt, ast.Return):
            break
        if isinstance(stmt, ast.Assign):
            line = src_lines[stmt.lineno - 1].strip()
            lhs_names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            # collect all Name references on the RHS
            rhs_names = {
                n.id for n in ast.walk(stmt.value)
                if isinstance(n, ast.Name)
            }
            compute.append({
                "stmt":      stmt,
                "line":      line,
                "lhs":       lhs_names,   # usually one name
                "rhs_names": rhs_names,
            })

    return ph_keys, compute


def get_names_referenced(stmts: list) -> set:
    """Union of all RHS names across a list of compute-stmt dicts."""
    result = set()
    for s in stmts:
        result |= s["rhs_names"]
    return result


def get_names_defined(stmts: list) -> set:
    """Union of all LHS names across a list of compute-stmt dicts."""
    result = set()
    for s in stmts:
        result |= set(s["lhs"])
    return result


# ── variable-to-meta lookup ───────────────────────────────────────────────────

def build_var_meta(record: dict) -> dict:
    """
    Build a name -> {shape, dtype} mapping from the 'meta' field.
    meta['variables'], meta['variable_shapes'], meta['variable_dtypes']
    are all parallel lists.

    Entries with None shape/dtype are non-tensor (e.g. scalar int buffers
    like num_batches_tracked).  We store them with shape=[] and dtype
    inferred from the variable name prefix:
      b_*_num_batches_tracked  -> torch.int64
      otherwise                -> skipped (truly unresolvable)
    """
    meta = record["meta"]
    result = {}
    for name, shape, dtype in zip(
        meta["variables"],
        meta["variable_shapes"],
        meta["variable_dtypes"],
    ):
        if shape is not None and dtype is not None:
            result[name] = {"shape": shape, "dtype": dtype}
        elif shape is None and dtype is None:
            result[name] = {"shape": None, "dtype": None, "non_tensor": True}
        elif "num_batches_tracked" in name:
            # scalar integer counter
            result[name] = {"shape": [], "dtype": "torch.int64"}
        # else: truly unresolvable, skip
    return result


# ── subproblem generator ──────────────────────────────────────────────────────

def generate_subproblem(
    window_stmts: list,
    ph_keys: set,
    all_defined_before: set,
    var_meta: dict,
    kernelbench_id: str,
    window_idx: int,
    n: int,
) -> dict | None:
    """
    Given a window of compute statements, build the subproblem dict or
    return None if we can't resolve all input shapes/dtypes.
    """
    # Inputs = names referenced by the window that were defined before it
    available_before = ph_keys | all_defined_before
    raw_inputs = get_names_referenced(window_stmts) & available_before

    non_tensor_inputs = [n for n in raw_inputs if n in var_meta and var_meta[n].get("non_tensor")]
    if non_tensor_inputs:
        return None

    # Filter to only names that are actually tensors (have meta)
    inputs = [n for n in raw_inputs if n in var_meta and not var_meta[n].get("non_tensor")]

    # We need at least one resolvable input
    if not inputs:
        return None

    # Output = LHS of the last statement in the window
    out_names = window_stmts[-1]["lhs"]
    if not out_names:
        return None
    out_name = out_names[-1]

    # Output must have metadata
    if out_name not in var_meta:
        return None
    
    if var_meta[out_name].get("non_tensor"):
        return None

    # Sort inputs for determinism, then assign tensor_0, tensor_1, ...
    inputs = sorted(inputs)

    # Build rename map: original name -> tensor_N
    # inputs first, then intermediate LHS names within the window
    import re as _re
    rename = {}
    counter = 0
    for inp in inputs:
        rename[inp] = f"tensor_{counter}"
        counter += 1
    for s in window_stmts:
        for lhs in s["lhs"]:
            if lhs not in rename:
                rename[lhs] = f"tensor_{counter}"
                counter += 1

    def apply_rename(line):
        result = line
        for orig, new_name in sorted(rename.items(), key=lambda x: -len(x[0])):
            result = _re.sub(r"(?<!\.)\b" + _re.escape(orig) + r"\b", new_name, result)
        return result

    out_shape = var_meta[out_name]["shape"]
    out_dtype = var_meta[out_name]["dtype"]
    renamed_inputs = [rename[inp] for inp in inputs]
    renamed_out    = rename[out_name]

    # ── build get_inputs() ─────────────────────────────────────────────────────────────────────
    get_inputs_lines = ["def get_inputs():"]
    for inp, renamed in zip(inputs, renamed_inputs):
        m = var_meta[inp]
        expr = init_expr_for_dtype(m["dtype"], m["shape"])
        get_inputs_lines.append(f"    {renamed} = {expr}")
    get_inputs_lines.append(f"    return [{', '.join(renamed_inputs)}]")

    # ── build fused_operator() ───────────────────────────────────────────────────────────────────
    fused_lines = [f"def fused_operator({', '.join(renamed_inputs)}):"] 
    for s in window_stmts:
        fused_lines.append(f"    {apply_rename(s['line'])}")
    fused_lines.append(f"    return {renamed_out}")

    pytorch_str = (
        "import torch\n\n"
        + "\n".join(get_inputs_lines)
        + "\n\n"
        + "\n".join(fused_lines)
    )

    meta = {
        "input_shapes":  [var_meta[inp]["shape"] for inp in inputs],
        "input_dtypes":  [var_meta[inp]["dtype"] for inp in inputs],
        "output_shape":  out_shape,
        "output_dtype":  out_dtype,
    }

    return {
        "pytorch":        pytorch_str,
        "difficulty":     n,
        "meta":           meta,
        "kernelbench_id": kernelbench_id,
        "window_idx":     window_idx,
    }


# ── main pipeline ─────────────────────────────────────────────────────────────

def process_record(record: dict, window_sizes: list[int]) -> list[dict]:
    src = record.get("kernelbench", "")
    if not src:
        return []

    kernelbench_id = record.get("kernelbench_id", "unknown")

    try:
        ph_keys, compute_stmts = get_graph_forward_compute_stmts(src)
    except Exception as exc:
        print(f"[{kernelbench_id}] parse error: {exc}")
        return []

    var_meta = build_var_meta(record)
    ph_key_set = set(ph_keys)

    results = []

    for n in window_sizes:
        if n > len(compute_stmts):
            continue

        for start in range(len(compute_stmts) - n + 1):
            window = compute_stmts[start: start + n]

            # Names defined by statements *before* this window
            all_defined_before = get_names_defined(compute_stmts[:start])

            sub = generate_subproblem(
                window_stmts=window,
                ph_keys=ph_key_set,
                all_defined_before=all_defined_before,
                var_meta=var_meta,
                kernelbench_id=kernelbench_id,
                window_idx=start,
                n=n,
            )
            if sub is not None:
                results.append(sub)

    return results


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser(
        description="Generate sub fused_operator subproblems from kernelbench metadata"
    )
    parser.add_argument("--input_file",  required=True,
                        help="Input JSONL (output of extract_kernelbench_meta.py)")
    parser.add_argument("--output_file", required=True,
                        help="Output JSONL with subproblems")
    parser.add_argument("--window_sizes", nargs="+", type=int,
                        default=[1, 2, 3, 4, 5],
                        help="Window sizes n to generate (default: 1 2 3 4 5)")
    args = parser.parse_args()

    records = load_jsonl(args.input_file)
    print(f"Loaded {len(records)} records from {args.input_file}")

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    skipped = 0
    with open(output_path, "w") as fout:
        for i, record in enumerate(records):
            # Assign a stable kernelbench_id if not already present
            if "kernelbench_id" not in record:
                record["kernelbench_id"] = str(i)

            subproblems = process_record(record, args.window_sizes)
            if not subproblems:
                skipped += 1
                continue
            for sub in subproblems:
                fout.write(json.dumps(sub) + "\n")
                total += 1

    print(f"Written {total} subproblems ({skipped} records skipped) -> {output_path}")


if __name__ == "__main__":
    main()