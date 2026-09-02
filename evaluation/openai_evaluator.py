"""
OpenAI API evaluator with retry logic.
If generation is incorrect, passes the error to the model to generate again.
Maximum tries = 10.
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from openai import OpenAI
from tqdm import tqdm
import time

# Import evaluation functions from eval_from_json_fast
from eval_from_json_fast import compute_score, extract_triton_code

# Import prompt config
from prompt_config import SYSTEM_PROMPT, get_user_prompt_with_example


class OpenAIEvaluator:
    """Evaluator that uses OpenAI API with retry logic on errors."""
    
    def __init__(self, api_key: str, model: str = "gpt-4o", max_tries: int = 10):
        """
        Initialize the evaluator.
        
        Args:
            api_key: OpenAI API key
            model: Model name to use (default: "gpt-4o")
            max_tries: Maximum number of retry attempts (default: 10)
        """
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.max_tries = max_tries
    
    def generate_with_retry(
        self, 
        pytorch_code: str, 
        initial_prompt: Optional[List[Dict]] = None
    ) -> Tuple[str, float, Optional[Exception], int, List[Dict]]:
        """
        Generate code with retry logic based on evaluation errors.
        
        Args:
            pytorch_code: The PyTorch ground truth code
            initial_prompt: Optional initial prompt (if None, will be generated)
            
        Returns:
            Tuple of (generated_code, final_score, error, num_attempts, messages)
        """
        # Prepare initial prompt
        if initial_prompt is None:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": get_user_prompt_with_example(pytorch_code)}
            ]
        else:
            messages = initial_prompt.copy()
        
        last_error = None
        last_score = 0.0
        last_generation = None
        
        for attempt in range(1, self.max_tries + 1):
            # Generate code using OpenAI API
            if self.model == "gpt-5.1-codex-max":
                # Handle gpt-5 model (if using responses API)
                # Note: gpt-5 API format may vary, adjust as needed
                response = self.client.responses.create(
                    model="gpt-5.1-codex-max",
                    reasoning={"effort": "low"},
                    input=messages,
                )
                generated_code = response.output_text
            elif self.model == "gpt-5.2":
                response = self.client.responses.create(
                    model="gpt-5.2",
                    reasoning={"effort": "low"},
                    input=messages,
                )
                generated_code = response.output_text
            elif self.model == "gpt-5.1":
                response = self.client.responses.create(
                    model="gpt-5.1",
                    reasoning={"effort": "low"},
                    input=messages,
                )
                generated_code = response.output_text
            elif self.model == "gpt-5":
                response = self.client.responses.create(
                    model="gpt-5",
                    reasoning={"effort": "low"},
                    input=messages,
                )
                generated_code = response.output_text
            else:
                # Standard chat completion API
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages
                )
                generated_code = response.choices[0].message.content
            
            last_generation = generated_code
            
            # Evaluate the generation
            score, error = compute_score(
                solution_str=generated_code,
                ground_truth=pytorch_code
            )
            print(error)
            
            last_score = score
            last_error = error
            
            # Check if generation is correct (score >= 1.5 indicates success)
            if score >= 1.5 and error is None:
                # Add the final successful generation to messages
                messages.append({
                    "role": "assistant",
                    "content": generated_code
                })
                return generated_code, score, None, attempt, messages
            
            # If incorrect, prepare error message for next attempt
            error_message = str(error) if error else "Unknown error"
            
            # Check if error is a timeout - if so, provide optimization-focused feedback
            is_timeout = "Process timed out" in error_message or "timeout" in error_message.lower() or "timed out" in error_message.lower()
            
            if is_timeout:
                # Optimization-focused feedback for timeout errors
                error_feedback = f"""The previous generation timed out during execution. The kernel is too slow and needs optimization."""
            else:
                # Standard error feedback for non-timeout errors
                error_feedback = f"""The previous generation was incorrect. Error details:
{error_message}"""
            
            messages.append({
                "role": "assistant",
                "content": generated_code
            })
            messages.append({
                "role": "user",
                "content": error_feedback
            })
        
        # Return the best attempt (last one) with messages
        # Add the last generation to messages if not already added
        if last_generation and (not messages or messages[-1].get("content") != last_generation):
            messages.append({
                "role": "assistant",
                "content": last_generation
            })
        return last_generation, last_score, last_error, self.max_tries, messages
    
    def evaluate_dataset(
        self,
        input_file: str,
        output_file: str,
        pytorch_key: str = "pytorch",
        id_key: str = "id"
    ):
        """
        Evaluate a dataset of PyTorch code examples.
        
        Args:
            input_file: Path to input JSON/JSONL file
            output_file: Path to output JSON/JSONL file
            pytorch_key: Key for PyTorch code in input data
            id_key: Key for item ID in input data
        """
        # Load input data
        input_path = Path(input_file)
        if input_path.suffix == ".jsonl" or "jsonl" in input_path.name:
            data = []
            with open(input_path, "r") as f:
                for line in f:
                    data.append(json.loads(line))
        else:
            with open(input_path, "r") as f:
                data = json.load(f)
        
        # Determine output format
        output_path = Path(output_file)
        is_jsonl = output_path.suffix == ".jsonl" or "jsonl" in output_path.name
        
        # Clear output file if it exists (for fresh start)
        if output_path.exists():
            output_path.unlink()
        
        results = []
        
        # Process each item and write immediately (active writing)
        for item in tqdm(data, desc="Evaluating with OpenAI"):
            pytorch_code = item[pytorch_key]
            item_id = item.get(id_key, len(results))
            
            # Generate with retry
            generated_code, score, error, num_attempts, messages = self.generate_with_retry(pytorch_code)
            
            # Prepare result
            result = {
                **item,
                "generated": generated_code,
                "score": score,
                "num_attempts": num_attempts,
                "error": str(error) if error else None,
                "messages": messages
            }
            
            # Extract triton code if available
            triton_code = extract_triton_code(generated_code)
            if triton_code:
                result["triton_code"] = triton_code
            
            results.append(result)
            
            # Write immediately after each result (active writing)
            # Always write as JSONL format for efficient incremental writing
            with open(output_path, "a") as f:
                f.write(json.dumps(result) + "\n")
                f.flush()  # Ensure data is written to disk immediately
        
        # If JSON format was requested (not JSONL), convert to JSON array at the end
        if not is_jsonl and results:
            # Read back the JSONL we wrote and convert to JSON array
            with open(output_path, "r") as f:
                jsonl_data = [json.loads(line) for line in f]
            with open(output_path, "w") as f:
                json.dump(jsonl_data, f, indent=2)
        
        print(f"\nEvaluation complete. Results saved to: {output_file}")
        print(f"Total items: {len(results)}")
        print(f"Successful (score >= 1.5): {sum(1 for r in results if r['score'] >= 1.5)}")
        print(f"Average attempts: {sum(r['num_attempts'] for r in results) / len(results):.2f}")


def main():
    """Main entry point for command-line usage."""
    if len(sys.argv) < 4:
        print("Usage: python openai_evaluator.py <api_key> <input_file> <output_file> [model] [max_tries]")
        print("Example: python openai_evaluator.py sk-... input.json output.json gpt-4o 10")
        sys.exit(1)
    
    api_key = sys.argv[1]
    input_file = sys.argv[2]
    output_file = sys.argv[3]
    model = sys.argv[4] if len(sys.argv) > 4 else "gpt-4o"
    max_tries = int(sys.argv[5]) if len(sys.argv) > 5 else 10
    
    evaluator = OpenAIEvaluator(api_key=api_key, model=model, max_tries=max_tries)
    evaluator.evaluate_dataset(input_file, output_file)


if __name__ == "__main__":
    main()

