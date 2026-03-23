import json
import os
from pathlib import Path


def generate_jsonl(kernelbench_dir: str, output_dir: str) -> None:
    kernelbench_path = Path(kernelbench_dir)
    output_path = Path(output_dir)
    levels = ["level1", "level2", "level3"]

    for level in levels:
        level_path = kernelbench_path / level
        if not level_path.exists():
            print(f"Warning: {level_path} does not exist, skipping.")
            continue

        py_files = sorted(level_path.glob("*.py"))
        print(f"Found {len(py_files)} .py files in {level}")

        records = []
        for py_file in py_files:
            code = py_file.read_text(encoding="utf-8")
            records.append({"kernelbench": code})

        level_output_dir = output_path / level
        level_output_dir.mkdir(parents=True, exist_ok=True)
        output_file = level_output_dir / "kernelbench.jsonl"

        with open(output_file, "w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record) + "\n")

        print(f"Written {len(records)} records to '{output_file}'")

    print("\nDone!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate JSONL from KernelBench .py files")
    parser.add_argument(
        "--input",
        default="KernelBench",
        help="Path to the KernelBench folder (default: ./KernelBench)",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs/kernelbench_testset",
        help="Output directory (default: outputs/kernelbench_testset)",
    )
    args = parser.parse_args()

    generate_jsonl(args.input, args.output_dir)