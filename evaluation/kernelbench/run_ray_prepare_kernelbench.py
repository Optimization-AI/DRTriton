"""
Extract variable metadata from kernelbench graph_forward JSONL files.

Usage:
    python extract_kernelbench_meta.py \
        --input_files file1.jsonl file2.jsonl \
        --output_dir ./output \
        --num_gpus_per_worker 1

Strategy: for each record we inject a small shim AFTER the graph_forward
definition that wraps it to record every intermediate tensor, then let the
existing __main__ block run unchanged.  This avoids re-implementing the model
setup and keeps the generated script self-contained.

Output format (one line per input):
{
  "kernelbench": <srccode>,
  "meta": {
    "variables": [runtime_ph_keys..., intermediate_var_names...],
    "variable_shapes": [input_shapes..., intermediate_shapes...],
    "variable_dtypes": [input_dtypes..., intermediate_dtypes...],
    "output_shape": [...],
    "output_dtype": "torch.float32"
  }
}
"""

import ast
import json
import os
import sys
import argparse
import subprocess
import tempfile
from pathlib import Path

import ray


# ---------------------------------------------------------------------------
# AST helpers – pure Python, no GPU needed
# ---------------------------------------------------------------------------

def _find_function(tree: ast.Module, name: str):
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def extract_ph_runtime_keys(src: str) -> list:
    """
    Parse get_placeholders() and return only the keys that come directly
    from *inputs  (i.e.  ph['key'] = inputs[N]  lines).
    """
    tree = ast.parse(src)
    func = _find_function(tree, "get_placeholders")
    if func is None:
        raise ValueError("get_placeholders() not found")

    keys = []
    for stmt in ast.walk(func):
        if not isinstance(stmt, ast.Assign):
            continue
        if len(stmt.targets) != 1:
            continue
        tgt = stmt.targets[0]
        # lhs must be  ph[<key>]
        if not (
            isinstance(tgt, ast.Subscript)
            and isinstance(tgt.value, ast.Name)
            and tgt.value.id == "ph"
        ):
            continue
        val = stmt.value
        # rhs must be  inputs[N]
        if not (
            isinstance(val, ast.Subscript)
            and isinstance(val.value, ast.Name)
            and val.value.id == "inputs"
        ):
            continue
        key_node = tgt.slice
        if isinstance(key_node, ast.Constant):
            keys.append(key_node.value)
    return keys


def extract_intermediate_var_names(src: str) -> list:
    """
    Return assignment targets inside graph_forward() that appear after
    the ph-unpacking block (before the return statement).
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
        raise ValueError("No ph['...'] unpacking found in graph_forward()")

    names = []
    for stmt in func.body[last_ph_idx + 1:]:
        if isinstance(stmt, ast.Return):
            break
        if isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                if isinstance(t, ast.Name):
                    names.append(t.id)
    return names


def extract_all_ph_keys_in_graph_forward(src: str) -> list:
    """All  foo = ph['foo']  keys unpacked at the top of graph_forward."""
    tree = ast.parse(src)
    func = _find_function(tree, "graph_forward")
    keys = []
    for stmt in func.body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.value, ast.Subscript)
            and isinstance(stmt.value.value, ast.Name)
            and stmt.value.value.id == "ph"
        ):
            key_node = stmt.value.slice
            if isinstance(key_node, ast.Constant):
                keys.append(key_node.value)
    return keys


# ---------------------------------------------------------------------------
# Script generation
# ---------------------------------------------------------------------------

# Shim injected immediately after graph_forward's closing line.
# It monkey-patches graph_forward so the existing __main__ block just works.
_SHIM_TEMPLATE = """
# ── injected metadata-capture shim ──────────────────────────────────────────
import json as _json

_all_ph_keys        = {all_ph_keys!r}      # all ph keys in graph_forward order
_intermediate_names = {intermediate_names!r}

_orig_graph_forward = graph_forward

def graph_forward(ph: dict):
    import torch as _torch

    _records = {{}}

    # unpack ph placeholders into local names
{ph_unpack}

    # replay compute lines and record each tensor
{capture_lines}

    # ph inputs first (in graph_forward declaration order)
    ph_shapes = []
    ph_dtypes = []
    for _k in _all_ph_keys:
        _t = ph.get(_k)
        if isinstance(_t, _torch.Tensor):
            ph_shapes.append(list(_t.shape))
            ph_dtypes.append(str(_t.dtype))
        else:
            ph_shapes.append(None)
            ph_dtypes.append(None)

    # then intermediate variables
    inter_shapes = []
    inter_dtypes = []
    for _vn in _intermediate_names:
        _t = _records.get(_vn)
        if isinstance(_t, _torch.Tensor):
            inter_shapes.append(list(_t.shape))
            inter_dtypes.append(str(_t.dtype))
        else:
            inter_shapes.append(None)
            inter_dtypes.append(None)

    # call original to get output (also lets __main__ do correctness check)
    out_tuple = _orig_graph_forward(ph)
    if isinstance(out_tuple, (tuple, list)):
        _out = out_tuple[0]
    else:
        _out = out_tuple

    meta = {{
        "variables":       _all_ph_keys + _intermediate_names,
        "variable_shapes": ph_shapes + inter_shapes,
        "variable_dtypes": ph_dtypes + inter_dtypes,
        "output_shape":    list(_out.shape),
        "output_dtype":    str(_out.dtype),
    }}
    print("__META__:" + _json.dumps(meta))

    return out_tuple
# ── end shim ────────────────────────────────────────────────────────────────
"""


def build_capture_script(src: str) -> str:
    """
    Inject the capture shim into the source right after graph_forward ends.
    The rest of the file (including the __main__ block) is left untouched.
    """
    intermediate_names = extract_intermediate_var_names(src)
    all_ph_keys        = extract_all_ph_keys_in_graph_forward(src)

    # ph-unpack lines for the shim
    ph_unpack = "\n".join(
        f"    {k} = ph.get({k!r})" for k in all_ph_keys
    )

    # capture lines: replay the compute body and record tensors
    tree = ast.parse(src)
    func = _find_function(tree, "graph_forward")
    src_lines = src.splitlines()

    last_ph_idx = max(
        i for i, stmt in enumerate(func.body)
        if (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Subscript)
            and isinstance(stmt.value.value, ast.Name)
            and stmt.value.value.id == "ph"
        )
    )

    capture_parts = []
    for stmt in func.body[last_ph_idx + 1:]:
        if isinstance(stmt, ast.Return):
            break
        if isinstance(stmt, ast.Assign):
            line = src_lines[stmt.lineno - 1].lstrip()
            capture_parts.append(f"    {line}")
            for t in stmt.targets:
                if isinstance(t, ast.Name):
                    capture_parts.append(
                        f"    if isinstance({t.id}, _torch.Tensor): "
                        f"_records[{t.id!r}] = {t.id}"
                    )

    capture_lines = "\n".join(capture_parts) if capture_parts else "    pass"

    shim = _SHIM_TEMPLATE.format(
        intermediate_names=intermediate_names,
        all_ph_keys=all_ph_keys,
        ph_unpack=ph_unpack,
        capture_lines=capture_lines,
    )

    # Inject shim after the last line of graph_forward definition
    inject_after_line = func.body[-1].end_lineno  # 1-based
    lines = src.splitlines(keepends=True)
    injected = (
        "".join(lines[:inject_after_line])
        + shim
        + "".join(lines[inject_after_line:])
    )
    return injected


# ---------------------------------------------------------------------------
# Ray worker
# ---------------------------------------------------------------------------

@ray.remote(num_gpus=1)
def process_batch(records: list, worker_id: int) -> list:
    results = []
    for idx, record in enumerate(records):
        src = record.get("kernelbench", "")
        if not src:
            results.append(None)
            continue

        try:
            script = build_capture_script(src)
        except Exception as exc:
            import traceback
            print(
                f"[worker {worker_id}] record {idx}: AST error: {exc}\n"
                f"{traceback.format_exc()}"
            )
            results.append(None)
            continue

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, dir="/tmp"
        ) as f:
            f.write(script)
            tmp_path = f.name

        try:
            env = os.environ.copy()
            cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            if cuda_visible:
                env["CUDA_VISIBLE_DEVICES"] = cuda_visible

            proc = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                timeout=180,
                env=env,
            )

            meta_line = None
            for line in proc.stdout.splitlines():
                if line.startswith("__META__:"):
                    meta_line = line[len("__META__:"):]
                    break

            if meta_line is None:
                print(
                    f"[worker {worker_id}] record {idx}: no __META__ found.\n"
                    f"  stdout tail: {proc.stdout[-400:]}\n"
                    f"  stderr tail: {proc.stderr[-800:]}"
                )
                results.append(None)
                continue

            meta = json.loads(meta_line)
            out = dict(record)
            out["meta"] = meta
            results.append(out)

        except subprocess.TimeoutExpired:
            print(f"[worker {worker_id}] record {idx}: timeout")
            results.append(None)
        except Exception as exc:
            print(f"[worker {worker_id}] record {idx}: subprocess error: {exc}")
            results.append(None)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    return results


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> list:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser(
        description="Extract kernelbench graph metadata via Ray+GPU"
    )
    parser.add_argument("--input_files", nargs="+", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--num_gpus_per_worker", type=float, default=1.0,
        help="GPUs per Ray worker (use <1 to share a GPU across workers)"
    )
    parser.add_argument(
        "--batch_size", type=int, default=16,
        help="Records per Ray task"
    )
    parser.add_argument("--ray_address", default="auto")
    args = parser.parse_args()

    ray.init(address=args.ray_address, ignore_reinit_error=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for input_file in args.input_files:
        input_path = Path(input_file)
        out_path  = output_dir / (input_path.stem + "_meta.jsonl")
        done_path = output_dir / (input_path.stem + "_meta.done")

        if done_path.exists():
            print(f"Skipping {input_file} (already done)")
            continue

        print(f"Processing {input_file} -> {out_path}")
        records = load_jsonl(input_file)
        print(f"  Loaded {len(records)} records")

        batches = [
            records[i: i + args.batch_size]
            for i in range(0, len(records), args.batch_size)
        ]

        worker_fn = process_batch.options(num_gpus=args.num_gpus_per_worker)
        futures = [
            worker_fn.remote(batch, worker_id=i)
            for i, batch in enumerate(batches)
        ]

        total_ok = total_fail = 0
        with open(out_path, "w") as fout:
            for batch_result in ray.get(futures):
                for result in batch_result:
                    if result is not None:
                        fout.write(json.dumps(result) + "\n")
                        total_ok += 1
                    else:
                        total_fail += 1

        print(f"  Done: {total_ok} ok, {total_fail} failed -> {out_path}")
        done_path.write_text(json.dumps({"ok": total_ok, "fail": total_fail}))

    print("All files processed.")


if __name__ == "__main__":
    main()