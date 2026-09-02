"""
Convert multi-sample format (gpt-5.2.jsonl) to single-sample format.
Keeps the first correct answer (score >= 1.5), or the last answer if all are wrong.
"""

import json
import argparse
from pathlib import Path


def convert_multi_sample_to_single(input_file: str, output_file: str):
    """
    Convert multi-sample format to single-sample format.
    
    Args:
        input_file: Path to input JSONL file (multi-sample format)
        output_file: Path to output JSON file (single-sample format)
    """
    results = []
    
    # Read input JSONL file
    with open(input_file, 'r') as f:
        for line_num, line in enumerate(f, 1):
            try:
                item = json.loads(line.strip())
                
                # Extract base fields
                pytorch = item.get('pytorch', '')
                difficulty = item.get('difficulty', 0)
                samples = item.get('samples', [])
                
                if not samples:
                    print(f"Warning: Line {line_num} has no samples, skipping")
                    continue
                
                # Find first correct answer (score >= 1.5) or use last answer
                selected_sample = None
                for sample in samples:
                    score = sample.get('score', 0.0)
                    if score >= 1.5:
                        selected_sample = sample
                        break
                
                # If no correct answer found, use the last sample
                if selected_sample is None:
                    selected_sample = samples[-1]
                    print(f"Info: Line {line_num} - no correct answer found, using last sample (score: {selected_sample.get('score', 0.0)})")
                else:
                    print(f"Info: Line {line_num} - using first correct answer (score: {selected_sample.get('score', 0.0)})")
                
                # Extract generated code and score
                generated = selected_sample.get('generated', '')
                score = selected_sample.get('score', 0.0)
                
                # Create output item matching target format
                output_item = {
                    'level': difficulty,  # Map difficulty to level
                    'pytorch': pytorch,
                    'generated': generated,
                    'score': score
                }
                
                results.append(output_item)
                
            except json.JSONDecodeError as e:
                print(f"Error: Failed to parse JSON on line {line_num}: {e}")
                continue
            except Exception as e:
                print(f"Error: Failed to process line {line_num}: {e}")
                continue
    
    # Write output JSON file
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nConversion complete!")
    print(f"Input: {input_file}")
    print(f"Output: {output_file}")
    print(f"Total items converted: {len(results)}")
    
    # Print statistics
    correct_count = sum(1 for item in results if item.get('score', 0.0) >= 1.5)
    total_score = sum(item.get('score', 0.0) for item in results)
    avg_score = total_score / len(results) if results else 0.0
    
    print(f"Items with correct answers (score >= 1.5): {correct_count}")
    print(f"Average score: {avg_score:.3f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Convert multi-sample format (gpt-5.2.jsonl) to single-sample format"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input JSONL file (multi-sample format)"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output JSON file (single-sample format)"
    )
    
    args = parser.parse_args()
    
    convert_multi_sample_to_single(args.input, args.output)


if __name__ == "__main__":
    main()

