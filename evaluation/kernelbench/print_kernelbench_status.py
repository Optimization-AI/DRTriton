"""
Aggregate kernelbench eval results by kernelbench_id.

For each kernelbench_id, selects the record with the maximum speedup
(pytorch_latency / cuda_latency) among all valid passing results,
then prints a summary table.

Usage:
    python print_kernelbench_status.py <eval_results.jsonl>
    python print_kernelbench_status.py <eval_results.jsonl> --show_all
"""

import json
import sys
import argparse
from collections import defaultdict
from pathlib import Path


def load_jsonl(path: str) -> list:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def speedup(record: dict) -> float:
    pt = record.get("eval_pytorch_latency")
    cu = record.get("eval_cuda_latency")
    if pt and cu and cu > 0:
        return pt / cu
    return 0.0


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate kernelbench eval results, select max speedup per kernelbench_id"
    )
    parser.add_argument("input_file", help="eval_results.jsonl")
    parser.add_argument("--show_all", action="store_true",
                        help="Also show kernelbench_ids with no passing result")
    args = parser.parse_args()

    records = load_jsonl(args.input_file)
    print(f"Loaded {len(records)} records from {args.input_file}\n")

    # Group by kernelbench_id
    groups: dict[str, list] = defaultdict(list)
    for r in records:
        groups[str(r.get("kernelbench_id", "?"))].append(r)

    # For each group, find the best passing record (max speedup)
    results = []
    for kid, recs in sorted(groups.items(), key=lambda x: (len(x[0]), x[0])):
        passing = [r for r in recs if r.get("eval_passed")]
        if not passing:
            results.append({
                "kernelbench_id": kid,
                "best": None,
                "n_total": len(recs),
                "n_passing": 0,
            })
            continue

        best = max(passing, key=speedup)
        results.append({
            "kernelbench_id": kid,
            "best": best,
            "n_total": len(recs),
            "n_passing": len(passing),
        })

    # ── summary stats ─────────────────────────────────────────────────────────
    total_ids    = len(results)
    improved_ids = sum(1 for r in results if r["best"] and speedup(r["best"]) > 1.0)
    fast1d2_ids = sum(1 for r in results if r["best"] and speedup(r["best"]) > 1.2)
    fast1d5_ids = sum(1 for r in results if r["best"] and speedup(r["best"]) > 1.5)
    passing_ids  = sum(1 for r in results if r["best"] is not None)
    speedups     = [speedup(r["best"]) for r in results if r["best"] and speedup(r["best"]) > 0]
    import math as _math
    avg_speedup  = _math.exp(sum(_math.log(s) for s in speedups) / len(speedups)) if speedups else 0.0
    max_speedup  = max(speedups) if speedups else 0.0

    # ── print table ───────────────────────────────────────────────────────────
    header = (f"{'ID':>6}  {'n_pass':>6}  {'n_total':>7}  "
              f"{'speedup':>8}  {'pytorch_ms':>10}  {'cuda_ms':>8}  "
              f"{'n':>3}  {'w':>3}  {'rel_err':>10}")
    sep = "-" * len(header)
    print(header)
    print(sep)

    for r in results:
        kid   = r["kernelbench_id"]
        npass = r["n_passing"]
        ntot  = r["n_total"]
        best  = r["best"]

        if best is None:
            if args.show_all:
                print(f"{kid:>6}  {npass:>6}  {ntot:>7}  {'—':>8}  {'—':>10}  {'—':>8}  {'—':>3}  {'—':>3}  {'—':>10}")
            continue

        sp   = speedup(best)
        pt   = best.get("eval_pytorch_latency") or 0.0
        cu   = best.get("eval_cuda_latency")    or 0.0
        n    = best.get("difficulty", "?")
        w    = best.get("window_idx", "?")
        rerr = best.get("eval_relative_error")
        rerr_str = f"{rerr:.2e}" if rerr is not None else "N/A"
        flag = " ✓" if sp > 1.0 else "  "

        print(f"{kid:>6}  {npass:>6}  {ntot:>7}  "
              f"{sp:>7.3f}x  {pt*1e3:>9.2f}ms  {cu*1e3:>7.2f}ms  "
              f"{str(n):>3}  {str(w):>3}  {rerr_str:>10}{flag}")

    print(sep)
    print(f"\nSummary over {total_ids} kernelbench_ids:")
    print(f"  With at least one passing result : {passing_ids}/{total_ids} ({100*passing_ids/total_ids:.1f}%)")
    print(f"  With speedup > 1.0x              : {improved_ids}/{total_ids} ({100*improved_ids/total_ids:.1f}%)")
    print(f"  With speedup > 1.2x              : {fast1d2_ids}/{total_ids} ({100*fast1d2_ids/total_ids:.1f}%)")
    print(f"  With speedup > 1.5x              : {fast1d5_ids}/{total_ids} ({100*fast1d5_ids/total_ids:.1f}%)")
    print(f"  Geomean speedup (passing)        : {avg_speedup:.3f}x")
    print(f"  Max speedup                      : {max_speedup:.3f}x")


if __name__ == "__main__":
    main()