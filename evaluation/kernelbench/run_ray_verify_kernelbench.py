"""
Execute kernelbench code from a JSONL file in subprocesses on GPU via Ray.
Each record's __main__ block is run; the printed relative_error is captured
and compared against a threshold. Latency of graph_forward (CUDA) and
model (PyTorch) is also measured and reported.

Usage:
    python eval_kernelbench.py \
        --input_file  kernelbench_patched.jsonl \
        --output_file kernelbench_eval.jsonl \
        --threshold   1e-3 \
        --timeout     120

Output: same records with extra keys:
    eval_passed          : true | false
    eval_relative_error  : float | null
    eval_pytorch_latency : float (seconds) | null
    eval_cuda_latency    : float (seconds) | null
    eval_error           : null | "<error message>"
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import ray


# ── timing code appended verbatim to the kernelbench source ──────────────────
# Runs after the __main__ block, so model / graph_forward / get_inputs /
# get_placeholders are already defined in the module's global scope.
# Sentinels are printed to stdout and parsed by the parent process.

_TIMING_CODE = """
# ── latency measurement (appended by eval_kernelbench.py) ────────────────────
import time as _time, torch as _torch, json as _json

_N_WARMUP  = 3
_N_MEASURE = 10
_device    = _torch.device("cuda:0")

_timing_inputs = get_inputs()
_timing_inputs = [x.cuda() if isinstance(x, _torch.Tensor) else x
                  for x in _timing_inputs]
_timing_ph = get_placeholders(model, *_timing_inputs)

# warm up + time PyTorch model
for _ in range(_N_WARMUP):
    model(*_timing_inputs)
_torch.cuda.synchronize(_device)
_t0 = _time.perf_counter()
for _ in range(_N_MEASURE):
    model(*_timing_inputs)
_torch.cuda.synchronize(_device)
_pytorch_latency = (_time.perf_counter() - _t0) / _N_MEASURE

# warm up + time graph_forward (CUDA kernel path)
for _ in range(_N_WARMUP):
    graph_forward(_timing_ph)
_torch.cuda.synchronize(_device)
_t0 = _time.perf_counter()
for _ in range(_N_MEASURE):
    graph_forward(_timing_ph)
_torch.cuda.synchronize(_device)
_cuda_latency = (_time.perf_counter() - _t0) / _N_MEASURE

print("__PYTORCH_LATENCY__:" + str(_pytorch_latency))
print("__CUDA_LATENCY__:"    + str(_cuda_latency))
# ── end latency measurement ───────────────────────────────────────────────────
"""


def build_eval_script(kernelbench_src: str, extra_paths: list = None) -> str:
    """
    Concatenate sys.path setup + kernelbench source + timing code.
    The result is written to a temp .py file and run as __main__.
    No indentation tricks, no format strings — just plain string concatenation.
    """
    path_setup = ""
    for p in (extra_paths or []):
        path_setup += f"import sys\nif {p!r} not in sys.path: sys.path.insert(0, {p!r})\n"

    return path_setup + "\n" + kernelbench_src + "\n" + _TIMING_CODE


def run_eval(kernelbench_src: str, extra_paths: list, timeout: int,
             cuda_visible: str) -> dict:
    """
    Run one kernelbench record in a subprocess and return a result dict with:
        ok, relative_error, pytorch_latency, cuda_latency, error
    """
    script = build_eval_script(kernelbench_src, extra_paths)

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".py", delete=False, dir="/tmp"
    ) as f:
        f.write(script)
        tmp_path = f.name

    try:
        env = os.environ.copy()
        if cuda_visible:
            env["CUDA_VISIBLE_DEVICES"] = cuda_visible

        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True, text=True,
            timeout=timeout, env=env,
        )
        stdout = proc.stdout
        stderr = proc.stderr

        # Parse sentinel lines from stdout
        relative_error   = None
        pytorch_latency  = None
        cuda_latency     = None

        for line in stdout.splitlines():
            line = line.strip()
            if line.startswith("__PYTORCH_LATENCY__:"):
                try: pytorch_latency = float(line.split(":", 1)[1])
                except ValueError: pass
            elif line.startswith("__CUDA_LATENCY__:"):
                try: cuda_latency = float(line.split(":", 1)[1])
                except ValueError: pass
            else:
                # Try to parse any bare float as relative_error
                # (the kernelbench __main__ prints it as the last line)
                try:
                    v = float(line)
                    relative_error = v   # keep updating; last one wins
                except ValueError:
                    pass

        if proc.returncode != 0 and relative_error is None:
            return {
                "ok": False,
                "relative_error":  None,
                "pytorch_latency": None,
                "cuda_latency":    None,
                "error": f"returncode={proc.returncode}. stderr: {stderr[-600:]}",
            }

        return {
            "ok":              True,
            "relative_error":  relative_error,
            "pytorch_latency": pytorch_latency,
            "cuda_latency":    cuda_latency,
            "error":           None if relative_error is not None
                               else f"No float output found. stderr: {stderr[-400:]}",
        }

    except subprocess.TimeoutExpired:
        return {
            "ok": False, "relative_error": None,
            "pytorch_latency": None, "cuda_latency": None,
            "error": f"Timeout after {timeout}s",
        }
    finally:
        try: os.unlink(tmp_path)
        except OSError: pass


# ── Ray worker ────────────────────────────────────────────────────────────────

@ray.remote(num_gpus=1)
def eval_batch(records: list, worker_id: int, timeout: int,
               threshold: float, extra_paths: list = None) -> list:
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    results = []

    for idx, record in enumerate(records):
        src = record.get("kernelbench", "")
        kid = record.get("kernelbench_id", "?")
        n   = record.get("difficulty", "?")
        w   = record.get("window_idx", "?")

        out = dict(record)

        if not src:
            out.update(eval_passed=False, eval_relative_error=None,
                       eval_pytorch_latency=None, eval_cuda_latency=None,
                       eval_error="Empty kernelbench source")
            results.append(out)
            continue

        res = run_eval(src, extra_paths or [], timeout, cuda_visible)

        rel_err = res["relative_error"]
        passed  = res["ok"] and rel_err is not None and float(rel_err) < threshold

        out["eval_passed"]          = passed
        out["eval_relative_error"]  = rel_err
        out["eval_pytorch_latency"] = res["pytorch_latency"]
        out["eval_cuda_latency"]    = res["cuda_latency"]
        out["eval_error"]           = None if passed else (res["error"] or
                                      f"relative_error={rel_err} >= threshold={threshold}")

        pt = res["pytorch_latency"]
        cu = res["cuda_latency"]
        if passed and pt and cu:
            status = (f"PASS err={rel_err:.2e} "
                      f"pytorch={pt*1e3:.2f}ms cuda={cu*1e3:.2f}ms "
                      f"speedup={pt/cu:.2f}x")
        elif passed:
            status = f"PASS err={rel_err:.2e} (no latency)"
        else:
            status = f"FAIL | {str(out['eval_error'])[:80]}"

        print(f"[worker {worker_id}] {idx+1}/{len(records)} "
              f"id={kid} n={n} w={w} -> {status}")
        results.append(out)

    return results


# ── summary ───────────────────────────────────────────────────────────────────

def print_summary(results: list, threshold: float):
    total  = len(results)
    passed = sum(1 for r in results if r.get("eval_passed"))
    print(f"\n{'='*60}")
    print(f"threshold = {threshold}")
    print(f"TOTAL: {passed}/{total} passed ({100*passed/total:.1f}%)")

    by_n = defaultdict(lambda: {"pass": 0, "total": 0})
    for r in results:
        n = r.get("difficulty", "?")
        by_n[n]["total"] += 1
        if r.get("eval_passed"):
            by_n[n]["pass"] += 1

    print("\nBy difficulty (n):")
    for n in sorted(by_n, key=lambda x: (isinstance(x, str), x)):
        d = by_n[n]
        pct = 100 * d["pass"] / d["total"] if d["total"] else 0
        print(f"  n={n}: {d['pass']}/{d['total']} ({pct:.1f}%)")

    failures = [r for r in results if not r.get("eval_passed")]
    if failures:
        print(f"\nFirst 10 distinct failure reasons:")
        seen, shown = set(), 0
        for r in failures:
            err = str(r.get("eval_error") or "")
            key = err.strip().splitlines()[-1] if err.strip() else "(no error)"
            if key not in seen:
                seen.add(key)
                rel = r.get("eval_relative_error")
                rel_str = f"{rel:.3e}" if rel is not None else "N/A"
                print(f"  [id={r.get('kernelbench_id','?')} "
                      f"n={r.get('difficulty','?')} w={r.get('window_idx','?')} "
                      f"err={rel_str}] {key[:100]}")
                shown += 1
                if shown >= 10:
                    break
    print(f"{'='*60}\n")


# ── driver ────────────────────────────────────────────────────────────────────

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
        description="Evaluate kernelbench code: check relative_error and measure latency"
    )
    parser.add_argument("--input_file",  required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--threshold",   type=float, default=1e-3)
    parser.add_argument("--batch_size",  type=int,   default=8)
    parser.add_argument("--num_gpus_per_worker", type=float, default=1.0)
    parser.add_argument("--timeout",     type=int,   default=120)
    parser.add_argument("--ray_address", default="auto")
    parser.add_argument("--passed_only", action="store_true",
                        help="Only write passing records to the output file")
    parser.add_argument("--extra_paths", nargs="*", default=None,
                        help="Extra directories prepended to sys.path in subprocesses "
                             "(nvrtc_utils.py location). "
                             "The input_file directory is always added automatically.")
    args = parser.parse_args()
 
    ray.init(address=args.ray_address, ignore_reinit_error=True)
 
    extra_paths = list(args.extra_paths) if args.extra_paths else []
    input_dir   = str(Path(args.input_file).resolve().parent)
    script_dir  = str(Path(__file__).resolve().parent.parent)
    for d in [input_dir, script_dir]:
        if d not in extra_paths:
            extra_paths.insert(0, d)
    print(f"sys.path extras: {extra_paths}")
 
    records = load_jsonl(args.input_file)
    print(f"Loaded {len(records)} records | threshold={args.threshold}")
 
    batches  = [records[i: i + args.batch_size]
                for i in range(0, len(records), args.batch_size)]
    worker   = eval_batch.options(num_gpus=args.num_gpus_per_worker)
    futures  = [worker.remote(b, i, args.timeout, args.threshold, extra_paths)
                for i, b in enumerate(batches)]
 
    all_results = []
    for batch_result in ray.get(futures):
        all_results.extend(batch_result)
 
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(output_path, "w") as fout:
        for r in all_results:
            if args.passed_only and not r.get("eval_passed"):
                continue
            fout.write(json.dumps(r) + "\n")
            written += 1
 
    print(f"Written {written} records -> {output_path}")
    print_summary(all_results, args.threshold)
 
 
if __name__ == "__main__":
    main()