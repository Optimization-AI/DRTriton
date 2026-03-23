"""
Replace a sliding-window segment of graph_forward in a kernelbench source with
a CUDA kernel call, producing a new kernelbench-format record ready for evaluation.

For each valid subproblem result with is_pytorch_and_cuda_code_same=true:

  1. Load the original kernelbench source via kernelbench_id.
  2. Locate the exact window_idx..window_idx+n ops in graph_forward.
  3. Replace those lines with an NVRTC kernel launch that:
       - Takes the window's input tensors (already live as local variables)
       - Writes to a pre-allocated output tensor
       - Calls the compiled cuda_code via the same interface as the rollout harness
  4. Keep get_placeholders() and the __main__ block completely unchanged.

Usage:
    python patch_kernelbench.py \\
        --kernelbench_file  kernelbench_meta.jsonl \\
        --subproblem_file   subproblems_rolled_out.jsonl \\
        --output_file       kernelbench_patched.jsonl

Output: one record per successful patch, with keys:
    kernelbench        – patched source (drop-in replacement for the original)
    kernelbench_id     – same id as input
    window_idx         – which window was replaced
    difficulty         – n (window size)
    cuda_code          – the raw CUDA kernel string
    original_kernelbench – the unmodified source
"""

import ast
import json
import re
import argparse
from pathlib import Path


# ── NVRTC call template injected in place of the replaced ops ────────────────
#
# Calling convention (matches the rollout harness):
#   fused_kernel(void const* const* inputs,
#                void* const* outputs,
#                long long n_inputs,
#                long long n_outputs,
#                long long numel)
#
# We compile once at module level and cache the function.

_NVRTC_MODULE_HEADER = '''
import torch, os as _os

from nvrtc_utils import NVRTC_Kernel

def _get_nvrtc_include_dirs():
    include_dirs_env = _os.environ.get('NVRTC_INCLUDE_DIRS')
    if include_dirs_env:
        dirs = [x for x in include_dirs_env.split(':') if x]
        missing = [d for d in dirs if not _os.path.isdir(d)]
        if missing:
            raise FileNotFoundError(f'NVRTC include directory does not exist: {missing}')
        return dirs
    candidates = []
    cuda_home = _os.environ.get('CUDA_HOME') or _os.environ.get('CUDA_PATH')
    if cuda_home:
        candidates.append(_os.path.join(cuda_home, 'include'))
    candidates.extend(['/usr/local/cuda/include', '/usr/include', '/usr/include/x86_64-linux-gnu'])
    seen, result = set(), []
    for d in candidates:
        if _os.path.isdir(d) and d not in seen:
            seen.add(d)
            result.append(d)
    return result

def _hot_fix_cuda_src(cuda_src):
    return cuda_src.replace('#include <math.h>', '#include <math_functions.h>')

def _make_nvrtc_kernel(cuda_src, input_shapes, input_dtypes, output_shape, output_dtype):
    fixed_src = _hot_fix_cuda_src(cuda_src)
    include_dirs = _get_nvrtc_include_dirs()
    return NVRTC_Kernel(
        input_tensor_shapes=input_shapes,
        input_tensor_dtypes=input_dtypes,
        output_tensor_shapes=[output_shape],
        output_tensor_dtypes=[output_dtype],
        kernel_src=fixed_src,
        include_dirs=include_dirs,
    )
'''

# Module-level kernel init snippet — runs once when the patched file is imported.
# Placed OUTSIDE graph_forward so NVRTC compiles only once, not on every call.
_KERNEL_INIT_TEMPLATE = '''\
_kernel_{uid} = _make_nvrtc_kernel(
    {cuda_code_repr},
    input_shapes={input_shapes_repr},
    input_dtypes={input_dtypes_repr},
    output_shape={out_shape_expr},
    output_dtype={out_dtype_repr},
)
'''

_KERNEL_CALL_TEMPLATE = '''\
    # ── NVRTC kernel replacing ops [{window_idx}:{window_end}] ────────────
    {out_var} = _kernel_{uid}([{input_vars}])
    # ── end NVRTC kernel ───────────────────────────────────────────────────
'''


# ── AST helpers ───────────────────────────────────────────────────────────────

def _find_function(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def get_compute_stmt_line_numbers(src: str):
    """
    Return a list of (lineno, lhs_names, rhs_names) for every compute
    assignment in graph_forward after the ph-unpack block.
    lineno is 1-based, matching ast.
    """
    tree = ast.parse(src)
    func = _find_function(tree, "graph_forward")
    if func is None:
        raise ValueError("graph_forward() not found")

    last_ph_idx = -1
    for i, stmt in enumerate(func.body):
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.value, ast.Subscript)
            and isinstance(stmt.value.value, ast.Name)
            and stmt.value.value.id == "ph"
        ):
            last_ph_idx = i

    if last_ph_idx == -1:
        raise ValueError("No ph['...'] unpacking found")

    stmts = []
    for stmt in func.body[last_ph_idx + 1:]:
        if isinstance(stmt, ast.Return):
            break
        if isinstance(stmt, ast.Assign):
            lhs = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            rhs = {n.id for n in ast.walk(stmt.value) if isinstance(n, ast.Name)}
            stmts.append({
                "lineno":    stmt.lineno,       # 1-based
                "end_lineno": stmt.end_lineno,  # 1-based inclusive
                "lhs":       lhs,
                "rhs_names": rhs,
            })
    return stmts


def get_window_io(compute_stmts, window_idx, n, var_meta):
    """
    Return (input_var_names, output_var_name) for the window,
    using the same logic as generate_subproblems.py.
    input_var_names is sorted for consistency with the subproblem generator.
    """
    window = compute_stmts[window_idx: window_idx + n]

    defined_before = set()
    for s in compute_stmts[:window_idx]:
        defined_before |= set(s["lhs"])

    ph_keys = set(var_meta.keys()) - defined_before  # approximation: ph keys not yet defined
    # More precisely: any name NOT produced by earlier compute stmts is a ph key or literal
    # We recompute properly:
    all_lhs_in_window = set()
    for s in window:
        all_lhs_in_window |= set(s["lhs"])

    all_rhs_in_window = set()
    for s in window:
        all_rhs_in_window |= s["rhs_names"]

    available_before = defined_before | (set(var_meta.keys()) - defined_before)
    # inputs = rhs names that come from before the window AND have known meta
    inputs = sorted(
        n for n in all_rhs_in_window
        if n not in all_lhs_in_window   # not produced inside the window
        and n in var_meta               # has tensor metadata
    )

    out_var = window[-1]["lhs"][-1] if window[-1]["lhs"] else None
    return inputs, out_var


# ── shape expression builder ──────────────────────────────────────────────────

def shape_to_expr(shape: list, var_meta: dict, out_var: str) -> str:
    """
    Build a Python expression for torch.empty's size argument.
    Uses the literal shape list from metadata.
    """
    return repr(shape)


def dtype_to_expr(dtype_str: str) -> str:
    """'torch.float32' -> 'torch.float32'  (already valid Python)."""
    return dtype_str



# ── source patching ───────────────────────────────────────────────────────────
def patch_source(src: str, compute_stmts: list, window_idx: int, n: int,
                 input_vars: list, input_shapes: list, input_dtypes: list,
                 out_var: str, out_shape: list,
                 out_dtype: str, cuda_code: str, uid: str) -> str:
    """
    1. Inject a module-level  _kernel_{uid} = _make_nvrtc_kernel(...)  block
       just before graph_forward so the kernel compiles ONCE at import time.
    2. Replace the window lines inside graph_forward with a single call:
       {out_var} = _kernel_{uid}([...])
    """
    window = compute_stmts[window_idx: window_idx + n]
    first_lineno = window[0]['lineno']       # 1-based
    last_lineno  = window[-1]['end_lineno']  # 1-based inclusive

    src_lines = src.splitlines(keepends=True)

    # ── 1. build the call snippet (replaces window inside graph_forward) ──
    indent_str = src_lines[first_lineno - 1][:len(src_lines[first_lineno - 1]) - len(src_lines[first_lineno - 1].lstrip())]
    call_block = _KERNEL_CALL_TEMPLATE.format(
        window_idx=window_idx,
        window_end=window_idx + n,
        uid=uid,
        out_var=out_var,
        input_vars=', '.join(input_vars),
    )
    # re-indent to match function body
    base = '    '
    indented_call = ''
    for line in call_block.splitlines(keepends=True):
        if line.strip():
            indented_call += indent_str + (line[len(base):] if line.startswith(base) else line)
        else:
            indented_call += line

    # ── 2. build the module-level kernel init snippet ──────────────────────
    init_block = _KERNEL_INIT_TEMPLATE.format(
        uid=uid,
        cuda_code_repr=repr(cuda_code),
        input_shapes_repr=repr(input_shapes),
        input_dtypes_repr=repr(input_dtypes),
        out_shape_expr=repr(out_shape),
        out_dtype_repr=repr(out_dtype),
    )

    # ── 3. find injection point for init: just before graph_forward def ────
    gf_match = re.search(r'^def graph_forward', src, re.MULTILINE)
    if gf_match is None:
        raise ValueError('graph_forward not found in source')
    inject_at_char = gf_match.start()  # character offset

    # splice: replace window lines, then inject init before graph_forward
    before_window = ''.join(src_lines[:first_lineno - 1])
    after_window  = ''.join(src_lines[last_lineno:])
    patched_body  = before_window + indented_call + after_window

    # re-find injection point in the already-spliced string
    gf_match2 = re.search(r'^def graph_forward', patched_body, re.MULTILINE)
    if gf_match2 is None:
        raise ValueError('graph_forward not found after splice')
    ip = gf_match2.start()
    return patched_body[:ip] + init_block + '\n' + patched_body[ip:]


def add_nvrtc_header(src: str) -> str:
    """
    Inject the NVRTC helper functions at module level, right before the first
    function definition (get_placeholders), so they are available when
    graph_forward is called.
    """
    # Find insertion point: just before 'def get_placeholders'
    match = re.search(r'^def get_placeholders', src, re.MULTILINE)
    if match is None:
        # fallback: prepend after the leading docstring/imports
        insert_at = 0
        for line in src.splitlines(keepends=True):
            if line.startswith('def '):
                break
            insert_at += len(line)
    else:
        insert_at = match.start()

    return src[:insert_at] + _NVRTC_MODULE_HEADER.lstrip('\n') + '\n\n' + src[insert_at:]


# ── main pipeline ─────────────────────────────────────────────────────────────

def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_kernelbench_index(kb_records: list) -> dict:
    """Map kernelbench_id -> record."""
    index = {}
    for i, rec in enumerate(kb_records):
        kid = rec.get("kernelbench_id", str(i))
        index[kid] = rec
    return index


def build_var_meta_from_record(kb_record: dict) -> dict:
    """Reconstruct var_meta from the kernelbench meta field."""
    meta = kb_record.get("meta", {})
    result = {}
    for name, shape, dtype in zip(
        meta.get("variables", []),
        meta.get("variable_shapes", []),
        meta.get("variable_dtypes", []),
    ):
        if shape is not None and dtype is not None:
            result[name] = {"shape": shape, "dtype": dtype}
        elif name and "num_batches_tracked" in name:
            result[name] = {"shape": [], "dtype": "torch.int64"}
    return result


def process_subproblem(sub: dict, kb_index: dict) -> dict | None:
    """
    Given one subproblem rollout result, produce a patched kernelbench record.
    Returns None on any error.
    """
    # Filter
    if not sub.get("valid"):
        return None
    if not sub.get("is_pytorch_and_cuda_code_same"):
        return None

    kid        = str(sub.get("kernelbench_id", ""))
    window_idx = sub.get("window_idx", 0)
    n          = sub.get("difficulty", 1)
    cuda_code  = sub.get("cuda_code", "")

    if not cuda_code:
        return None

    kb_record = kb_index.get(kid)
    if kb_record is None:
        print(f"  [skip] kernelbench_id={kid!r} not found in kernelbench file")
        return None

    src = kb_record.get("kernelbench", "")
    if not src:
        return None

    var_meta = build_var_meta_from_record(kb_record)

    try:
        compute_stmts = get_compute_stmt_line_numbers(src)
    except Exception as exc:
        print(f"  [skip] {kid} w={window_idx}: parse error: {exc}")
        return None

    if window_idx + n > len(compute_stmts):
        print(f"  [skip] {kid} w={window_idx} n={n}: window out of range "
              f"(only {len(compute_stmts)} compute stmts)")
        return None

    try:
        input_vars, out_var = get_window_io(compute_stmts, window_idx, n, var_meta)
    except Exception as exc:
        print(f"  [skip] {kid} w={window_idx}: IO resolution error: {exc}")
        return None

    if out_var is None:
        print(f"  [skip] {kid} w={window_idx}: no output variable")
        return None


    # Get input/output shape/dtype from sub's meta (already resolved by subproblem generator)
    sub_meta      = sub.get('meta', {})
    input_shapes  = sub_meta.get('input_shapes', [])
    input_dtypes  = sub_meta.get('input_dtypes', [])
    out_shape     = sub_meta.get('output_shape', [])
    out_dtype     = sub_meta.get('output_dtype', 'torch.float32')

    uid = f'w{window_idx}_n{n}'

    try:
        patched_src = patch_source(
            src, compute_stmts, window_idx, n,
            input_vars, input_shapes, input_dtypes,
            out_var, out_shape, out_dtype,
            cuda_code, uid,
        )
        patched_src = add_nvrtc_header(patched_src)
    except Exception as exc:
        import traceback
        print(f"  [skip] {kid} w={window_idx}: patch error: {exc}\n{traceback.format_exc()}")
        return None

    return {
        "kernelbench":          patched_src,
        "kernelbench_id":       kid,
        "window_idx":           window_idx,
        "difficulty":           n,
        "cuda_code":            cuda_code,
        "original_kernelbench": src,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Patch kernelbench graph_forward with CUDA kernel calls"
    )
    parser.add_argument("--kernelbench_file", required=True,
                        help="kernelbench_meta JSONL (source of truth for original code)")
    parser.add_argument("--subproblem_file",  required=True,
                        help="Subproblem rollout results JSONL")
    parser.add_argument("--output_file",      required=True,
                        help="Output JSONL with patched kernelbench records")
    args = parser.parse_args()

    kb_records = load_jsonl(args.kernelbench_file)
    sub_records = load_jsonl(args.subproblem_file)

    print(f"Loaded {len(kb_records)} kernelbench records")
    print(f"Loaded {len(sub_records)} subproblem results")

    kb_index = build_kernelbench_index(kb_records)

    eligible = [
        s for s in sub_records
        if s.get("valid") and s.get("is_pytorch_and_cuda_code_same")
    ]
    print(f"Eligible (valid + is_pytorch_and_cuda_code_same): {len(eligible)}")

    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ok = fail = 0
    with open(output_path, "w") as fout:
        for sub in eligible:
            result = process_subproblem(sub, kb_index)
            if result is None:
                fail += 1
                continue
            fout.write(json.dumps(result) + "\n")
            ok += 1

    print(f"\nDone: {ok} patched, {fail} skipped -> {output_path}")


if __name__ == "__main__":
    main()