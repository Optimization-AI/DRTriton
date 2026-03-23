import subprocess
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input folder")
    parser.add_argument("--output", required=True, help="Output folder")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = list(input_dir.glob("*.py"))
    print(f"Found {len(files)} files")

    for f in files:
        out_file = output_dir / f.name
        cmd = ["python", "rewriter2.py", "--input", str(f), "--output", str(out_file)]
        print(f"Processing {f.name} ...")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ERROR: {result.stderr}")
        else:
            print(f"  Done -> {out_file}")

if __name__ == "__main__":
    main()