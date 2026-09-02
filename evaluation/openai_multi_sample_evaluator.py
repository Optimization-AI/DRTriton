"""
OpenAI API evaluator with multi-sample generation using Batch API.
For each task, samples n times and records all results.
Uses OpenAI Batch API to reduce cost.
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional
from openai import OpenAI
from tqdm import tqdm

# Import prompt config
from prompt_config import SYSTEM_PROMPT, get_user_prompt_with_example


class OpenAIMultiSampleEvaluator:
    """Evaluator that generates multiple samples per task using OpenAI Batch API."""
    
    def __init__(self, api_key: str, model: str = "gpt-4o", num_samples: int = 5, temperature: float = 0.7):
        """
        Initialize the evaluator.
        
        Args:
            api_key: OpenAI API key
            model: Model name to use (default: "gpt-4o")
            num_samples: Number of samples to generate per task (default: 5)
            temperature: Sampling temperature for generation (default: 0.7, used for samples 2+)
        """
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.num_samples = num_samples
        self.temperature = temperature
    
    def _get_endpoint_and_body(self, messages: List[Dict], sample_idx: int) -> tuple[str, Dict]:
        """
        Get the endpoint URL and request body for a given model and sample index.
        
        Args:
            messages: List of message dictionaries
            sample_idx: Index of the sample (0 = first, uses temperature=0)
            
        Returns:
            Tuple of (endpoint_url, request_body)
        """
        # First generation uses temperature=0 (greedy), rest use default temperature
        use_temperature = 0.0 if sample_idx == 0 else self.temperature
        
        if self.model == "gpt-5.1-codex-max":
            return "/v1/responses", {
                "model": "gpt-5.1-codex-max",
                "reasoning": {"effort": "low"},
                "input": messages
            }
        elif self.model == "gpt-5.2":
            return "/v1/responses", {
                "model": "gpt-5.2",
                "reasoning": {"effort": "none"},
                "input": messages,
                "temperature": use_temperature
            }
        elif self.model == "gpt-5.1":
            return "/v1/responses", {
                "model": "gpt-5.1",
                "reasoning": {"effort": "low"},
                "input": messages
            }
        elif self.model == "gpt-5":
            return "/v1/responses", {
                "model": "gpt-5",
                "reasoning": {"effort": "low"},
                "input": messages
            }
        else:
            # Standard chat completion API
            body = {
                "model": self.model,
                "messages": messages,
                "temperature": use_temperature
            }
            return "/v1/chat/completions", body
    
    def _create_batch_input_file(self, data: List[Dict], pytorch_key: str = "pytorch", batch_file_path: str = "batch_input.jsonl") -> str:
        """
        Create a batch input JSONL file with all requests.
        
        Args:
            data: List of input items
            pytorch_key: Key for PyTorch code in input data
            batch_file_path: Path to save the batch input file
            
        Returns:
            Path to the created batch file
        """
        batch_requests = []
        request_mapping = {}  # Maps custom_id to (item_idx, sample_idx)
        
        for item_idx, item in enumerate(data):
            pytorch_code = item[pytorch_key]
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": get_user_prompt_with_example(pytorch_code)}
            ]
            
            # Create a request for each sample
            for sample_idx in range(self.num_samples):
                endpoint, body = self._get_endpoint_and_body(messages, sample_idx)
                custom_id = f"item-{item_idx}-sample-{sample_idx}"
                
                batch_request = {
                    "custom_id": custom_id,
                    "method": "POST",
                    "url": endpoint,
                    "body": body
                }
                batch_requests.append(batch_request)
                request_mapping[custom_id] = (item_idx, sample_idx)
        
        # Write batch input file
        with open(batch_file_path, "w") as f:
            for request in batch_requests:
                f.write(json.dumps(request) + "\n")
        
        # Save mapping for later use
        mapping_file = batch_file_path.replace(".jsonl", "_mapping.json")
        with open(mapping_file, "w") as f:
            json.dump(request_mapping, f, indent=2)
        
        print(f"Created batch input file: {batch_file_path}")
        print(f"Total requests: {len(batch_requests)}")
        return batch_file_path
    
    def _upload_batch_file(self, batch_file_path: str) -> str:
        """
        Upload batch input file to OpenAI.
        
        Args:
            batch_file_path: Path to the batch input file
            
        Returns:
            File ID from OpenAI
        """
        print(f"Uploading batch file: {batch_file_path}")
        with open(batch_file_path, "rb") as f:
            batch_input_file = self.client.files.create(
                file=f,
                purpose="batch"
            )
        print(f"Uploaded file ID: {batch_input_file.id}")
        return batch_input_file.id
    
    def _create_batch_job(self, file_id: str, completion_window: str = "24h") -> str:
        """
        Create a batch job from the uploaded file.
        
        Args:
            file_id: File ID from OpenAI
            completion_window: Completion window for the batch (default: "24h")
            
        Returns:
            Batch ID
        """
        # Determine endpoint based on model
        if self.model in ["gpt-5.1-codex-max", "gpt-5.2", "gpt-5.1", "gpt-5"]:
            endpoint = "/v1/responses"
        else:
            endpoint = "/v1/chat/completions"
        
        print(f"Creating batch job with endpoint: {endpoint}")
        batch = self.client.batches.create(
            input_file_id=file_id,
            endpoint=endpoint,
            completion_window=completion_window,
            metadata={
                "description": f"Multi-sample evaluation with {self.num_samples} samples per item",
                "model": self.model
            }
        )
        print(f"Batch job created: {batch.id}")
        print(f"Batch status: {batch.status}")
        return batch.id
    
    def _wait_for_batch_completion(self, batch_id: str, poll_interval: int = 60) -> Dict:
        """
        Wait for batch job to complete and return the batch object.
        
        Args:
            batch_id: Batch ID
            poll_interval: Seconds between status checks (default: 60)
            
        Returns:
            Batch object with results
        """
        print(f"Waiting for batch {batch_id} to complete...")
        while True:
            batch = self.client.batches.retrieve(batch_id)
            print(f"Batch status: {batch.status} (processed: {batch.request_counts.completed}/{batch.request_counts.total})")
            
            if batch.status == "completed":
                print("Batch completed successfully!")
                return batch
            elif batch.status in ["failed", "expired", "cancelled"]:
                raise Exception(f"Batch {batch_id} failed with status: {batch.status}")
            
            time.sleep(poll_interval)
    
    def _download_batch_results(self, batch_id: str, output_file: str) -> List[Dict]:
        """
        Download and parse batch results.
        
        Args:
            batch_id: Batch ID
            output_file: Path to save the results file
            
        Returns:
            List of result dictionaries
        """
        batch = self.client.batches.retrieve(batch_id)
        
        if batch.output_file_id:
            print(f"Downloading results from file ID: {batch.output_file_id}")
            file_response = self.client.files.content(batch.output_file_id)
            
            # Save results to file
            with open(output_file, "wb") as f:
                f.write(file_response.read())
            
            # Parse results
            results = []
            with open(output_file, "r") as f:
                for line in f:
                    results.append(json.loads(line))
            
            print(f"Downloaded {len(results)} results")
            return results
        else:
            raise Exception("Batch has no output file")
    
    def _process_batch_results(self, batch_results: List[Dict], data: List[Dict], mapping_file: str, pytorch_key: str = "pytorch") -> List[Dict]:
        """
        Process batch results and format according to requested structure.
        
        Args:
            batch_results: List of batch result dictionaries
            data: Original input data
            mapping_file: Path to the request mapping file
            pytorch_key: Key for PyTorch code in input data
            
        Returns:
            List of formatted result dictionaries
        """
        # Load mapping
        with open(mapping_file, "r") as f:
            request_mapping = json.load(f)
        
        # Group results by item
        item_results = {}
        for result in batch_results:
            custom_id = result.get("custom_id")
            if custom_id in request_mapping:
                item_idx, sample_idx = request_mapping[custom_id]
                
                if item_idx not in item_results:
                    item_results[item_idx] = {}
                
                # Extract generated code from response
                generated_code = ""
                if result.get("status") == "completed":
                    response_body = result.get("response", {}).get("body", {})
                    if isinstance(response_body, dict):
                        if "output_text" in response_body:
                            generated_code = response_body["output_text"] or ""
                        elif "choices" in response_body and len(response_body["choices"]) > 0:
                            generated_code = response_body["choices"][0].get("message", {}).get("content", "") or ""
                elif result.get("status") == "failed":
                    error = result.get("error", {})
                    print(f"Warning: Request {custom_id} failed: {error.get('message', 'Unknown error')}")
                
                item_results[item_idx][sample_idx] = generated_code
        
        # Format results
        formatted_results = []
        for item_idx, item in enumerate(data):
            level = item.get("level", 0)
            pytorch_code = item[pytorch_key]
            
            result = {
                "level": level,
                "pytorch": pytorch_code,
            }
            
            # Add generations
            if item_idx in item_results:
                samples = item_results[item_idx]
                # Always include "generated" field (first sample)
                result["generated"] = samples.get(0, "")
                
                # Add additional generations as generated2, generated3, etc.
                for sample_idx in range(1, self.num_samples):
                    result[f"generated{sample_idx + 1}"] = samples.get(sample_idx, "")
            else:
                # No results for this item - initialize with empty strings
                result["generated"] = ""
                for sample_idx in range(1, self.num_samples):
                    result[f"generated{sample_idx + 1}"] = ""
            
            formatted_results.append(result)
        
        return formatted_results
    
    def evaluate_dataset(
        self,
        input_file: str,
        output_file: str,
        pytorch_key: str = "pytorch",
        id_key: str = "id",
        batch_file_path: Optional[str] = None,
        wait_for_completion: bool = True
    ):
        """
        Evaluate a dataset of PyTorch code examples with multiple samples per task using Batch API.
        
        Args:
            input_file: Path to input JSON/JSONL file
            output_file: Path to output JSON file
            pytorch_key: Key for PyTorch code in input data
            id_key: Key for item ID in input data
            batch_file_path: Optional path for batch input file (default: auto-generated)
            wait_for_completion: Whether to wait for batch completion (default: True)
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
        
        print(f"Loaded {len(data)} items from {input_file}")
        
        # Create batch input file
        if batch_file_path is None:
            batch_file_path = f"batch_input_{int(time.time())}.jsonl"
        
        self._create_batch_input_file(data, pytorch_key, batch_file_path)
        mapping_file = batch_file_path.replace(".jsonl", "_mapping.json")
        
        # Upload batch file
        file_id = self._upload_batch_file(batch_file_path)
        
        # Create batch job
        batch_id = self._create_batch_job(file_id)
        
        if wait_for_completion:
            # Wait for completion
            batch = self._wait_for_batch_completion(batch_id)
            
            # Download results
            batch_results_file = batch_file_path.replace(".jsonl", "_results.jsonl")
            batch_results = self._download_batch_results(batch_id, batch_results_file)
            
            # Process and format results
            results = self._process_batch_results(batch_results, data, mapping_file, pytorch_key)
            
            # Write final output
            output_path = Path(output_file)
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)
            
            # Print summary statistics
            print(f"\nEvaluation complete. Results saved to: {output_file}")
            print(f"Total items: {len(results)}")
            print(f"Total samples generated: {len(results) * self.num_samples}")
        else:
            print(f"\nBatch job created: {batch_id}")
            print(f"Use this batch ID to check status and retrieve results later:")
            print(f"  batch = client.batches.retrieve('{batch_id}')")
            print(f"  # When completed, download results and process them")


def main():
    """Main entry point for command-line usage."""
    if len(sys.argv) < 4:
        print("Usage: python openai_multi_sample_evaluator.py <api_key> <input_file> <output_file> [model] [num_samples] [temperature] [wait_for_completion]")
        print("Example: python openai_multi_sample_evaluator.py sk-... input.json output.json gpt-4o 5 0.7 true")
        sys.exit(1)
    
    api_key = sys.argv[1]
    input_file = sys.argv[2]
    output_file = sys.argv[3]
    model = sys.argv[4] if len(sys.argv) > 4 else "gpt-4o"
    num_samples = int(sys.argv[5]) if len(sys.argv) > 5 else 5
    temperature = float(sys.argv[6]) if len(sys.argv) > 6 else 0.7
    wait_for_completion = sys.argv[7].lower() == "true" if len(sys.argv) > 7 else True
    
    evaluator = OpenAIMultiSampleEvaluator(
        api_key=api_key, 
        model=model, 
        num_samples=num_samples,
        temperature=temperature
    )
    evaluator.evaluate_dataset(input_file, output_file, wait_for_completion=wait_for_completion)


if __name__ == "__main__":
    main()
