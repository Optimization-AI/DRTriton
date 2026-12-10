"""Re-time KernelBench kernels and compare them with baseline timing files.

Reads search (*.jsonl) and single-output (*.json)
results, and a kernel that fails re-timing is reported and not counted as faster. Run it from the
repo root, one process per GPU, with no other work on that GPU:

    CUDA_VISIBLE_DEVICES=0 python evaluation/kernelbench_eval.py \
        --input evaluation_results/kernelbench_l1/drtriton_annotated.jsonl --level 1 \
        --baseline_dir data/kernelbench_baselines/A100_80G_PCIe
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

TRITON_CODE = re.compile(r"<triton_code>(.*?)</triton_code>", re.DOTALL)
EAGER_FILE = "baseline_time_torch.json"
COMPILE_FILE = "baseline_time_torch_compile_inductor_default.json"


def first(value):
    return value[0] if isinstance(value, list) else value


def add_cuda_device(code):
    def replace(match):
        args = match.group(1)
        return match.group(0) if "device=" in args else f"torch.randn({args}, device='cuda')"
    return re.sub(r"torch\.randn\(((?:[^()]|\([^()]*\))+)\)", replace, code)


def run_timing(template, kernel, pytorch, func, num_tests, timeout):
    """Return (time in ms, None), or (None, reason) if the timing failed."""
    script = template.format(triton_code=kernel, pytorch_code=pytorch, num_tests=num_tests, func=func)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tmp:
        tmp.write(script)
    try:
        run = subprocess.run([sys.executable, tmp.name], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout, env=os.environ.copy())
    except subprocess.TimeoutExpired:
        return None, f"{func} timed out after {timeout}s"
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    for line in run.stdout.splitlines():
        if line.startswith("TIME:"):
            return float(line.split(":", 1)[1]), None
    return None, f"{func}: {run.stdout.strip()[-300:]}"


def get_kernel(item, is_single):
    """Return the kernel for a correct result, or None."""
    if is_single:
        if (first(item.get("score")) or 0) < 1.5:
            return None
        matches = TRITON_CODE.findall(item.get("generated") or "")
        return matches[-1].strip() if matches else None
    return item["best_triton"] if item.get("best_triton") and (item.get("best_score") or 0) >= 1.5 else None


def load_baseline(directory, file_name, level):
    """Return baselines in numeric problem-ID order, the order of the result rows."""
    with open(Path(directory) / file_name) as f:
        problems = json.load(f)[f"level{level}"]
    return [problems[name] for name in sorted(problems, key=lambda name: int(name.split("_")[0]))]


def count_faster(times, baseline, factor=1):
    return sum(1 for time, reference in zip(times, baseline) if time and reference and factor * time < reference["mean"])


def main():
    parser = argparse.ArgumentParser(description="Re-time KernelBench kernels and compare them with baselines")
    parser.add_argument("--input", required=True, help="Annotated *.jsonl (search) or *.json (single output)")
    parser.add_argument("--level", type=int, required=True, choices=[1, 2, 3])
    parser.add_argument("--baseline_dir", required=True, help=f"Folder holding {EAGER_FILE} and {COMPILE_FILE}")
    parser.add_argument("--output", help="Default: input with _annotated replaced by _re_evaluated")
    parser.add_argument("--num_tests", type=int, default=20)
    parser.add_argument("--timeout", type=float, default=60.0, help="Seconds allowed for each timing process")
    parser.add_argument("--limit", type=int, help="Only time the first N problems, as a quick test")
    args = parser.parse_args()

    is_single = args.input.endswith(".json")
    with open(args.input) as f:
        items = json.load(f) if is_single else [json.loads(line) for line in f]
    eager = load_baseline(args.baseline_dir, EAGER_FILE, args.level)
    compiled = load_baseline(args.baseline_dir, COMPILE_FILE, args.level)
    if len(items) != len(eager):
        sys.exit(f"{len(items)} result rows but {len(eager)} baseline problems: rows cannot be matched by position")
    if args.limit:
        items, eager, compiled = items[:args.limit], eager[:args.limit], compiled[:args.limit]

    output = args.output or args.input.replace("_annotated", "_re_evaluated")
    if output == args.input:
        sys.exit("Output would overwrite the input; pass --output")
    with open("data/config.yaml") as f:
        template = yaml.safe_load(f)["speedup_evaluation"]

    times, failures = [], []
    correct = 0
    for i, item in enumerate(items):
        kernel = get_kernel(item, is_single)
        for field in ("retime_failed", "retime_error"):
            item.pop(field, None)
        if kernel is None:
            times.append(None)
            continue
        correct += 1
        pytorch = add_cuda_device(item["pytorch"].replace("get_inputs2", "get_inputs").replace("fused_operator2", "fused_operator"))
        if "pytorch_fused_operator" not in pytorch:
            pytorch = pytorch.replace("fused_operator", "pytorch_fused_operator")
        if "triton_fused_operator" not in kernel:
            kernel = kernel.replace("fused_operator", "triton_fused_operator")

        kernel_time, error = run_timing(template, kernel, pytorch, "triton_fused_operator", args.num_tests, args.timeout)
        pytorch_time = None
        if kernel_time is not None:
            pytorch_time, error = run_timing(template, kernel, pytorch, "pytorch_fused_operator", args.num_tests, args.timeout)
        if pytorch_time is None:
            failures.append(i)
            times.append(None)
            item["retime_failed"] = True
            item["retime_error"] = error
            print(f"{i + 1}/{len(items)} FAILED: {error}"[:300], flush=True)
            continue

        speedup = pytorch_time / kernel_time
        times.append(kernel_time)
        if is_single:
            item["triton_elapsed_time"], item["pytorch_elapsed_time"], item["speedup"] = [kernel_time], [pytorch_time], [speedup]
        else:
            item["best_triton_time"], item["best_pytorch_time"], item["best_speedup"] = kernel_time, pytorch_time, speedup
        print(f"{i + 1}/{len(items)} kernel={kernel_time:.4f}ms pytorch={pytorch_time:.4f}ms speedup={speedup:.2f}x", flush=True)

    with open(output, "w") as f:
        if is_single:
            json.dump(items, f, indent=2)
        else:
            for item in items:
                f.write(json.dumps(item) + "\n")

    total = len(items)
    summary = {
        "input": args.input, "level": args.level, "baseline_dir": args.baseline_dir, "problems": total,
        "correct": correct, "retimed": correct - len(failures), "failed_retiming": len(failures),
        "Acc": round(correct / total * 100, 1),
        "TE": round(count_faster(times, eager) / total * 100, 1), "TC": round(count_faster(times, compiled) / total * 100, 1),
        "TE_2x": round(count_faster(times, eager, 2) / total * 100, 1), "TC_2x": round(count_faster(times, compiled, 2) / total * 100, 1),
    }
    print(json.dumps(summary, indent=2))
    if failures:
        print(f"WARNING: {len(failures)} kernels failed re-timing and are not counted as faster: rows {failures}")
    print(f"Results written to {output}")


if __name__ == "__main__":
    main()
