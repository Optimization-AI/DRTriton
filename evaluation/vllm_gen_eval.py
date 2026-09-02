import torch
import os
import sys
import json
import argparse
import time

# Add parent directory to sys.path to allow absolute imports
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# print(parent_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from datasets import load_dataset, Dataset
from evaluation.prompt_config import get_user_prompt, get_user_prompt_with_example, SYSTEM_PROMPT


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate model using vLLM, Claude API, Gemini API, or SGLang API")
    parser.add_argument(
        "--generation_method",
        type=str,
        choices=["vllm", "claude", "gemini", "sglang"],
        default="vllm",
        help="Generation method to use: 'vllm' for local vLLM inference, 'claude' for Claude API, 'gemini' for Gemini API, 'sglang' for SGLang API (default: vllm)"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the model (for vLLM) or model identifier (for Claude API: 'claude-3-5-sonnet-20241022', for Gemini API: 'gemini-3-flash-preview', for SGLang: model name or 'default')"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to the data file (jsonl, json, parquet) or HuggingFace dataset identifier"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Output file path for evaluation results (JSON format)"
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=2,
        help="Tensor parallel size for vLLM (default: 2, only used with --generation_method vllm)"
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="API key (default: uses ANTHROPIC_API_KEY for Claude, GOOGLE_API_KEY for Gemini, SGLANG_KEY for SGLang, only used with --generation_method claude, gemini, or sglang)"
    )
    parser.add_argument(
        "--server_address",
        type=str,
        default="localhost",
        help="Server address for SGLang API (default: localhost, only used with --generation_method sglang)"
    )
    parser.add_argument(
        "--server_port",
        type=int,
        default=30000,
        help="Server port for SGLang API (default: 30000, only used with --generation_method sglang)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for generation (default: 42). Note: Claude API may not fully support seed parameter."
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature (default: 1.0)"
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=1.0,
        help="Top-p sampling parameter (default: 1.0, only used with --generation_method vllm or sglang)"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=50,
        help="Top-k sampling parameter (default: 50, only used with --generation_method vllm)"
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=4096,
        help="Maximum tokens to generate (default: 4096)"
    )
    parser.add_argument(
        "--prompt_style",
        type=str,
        choices=["openai", "original"],
        default="openai",
        help="Prompt style to use: 'openai' uses get_user_prompt_with_example, 'original' uses get_user_prompt (default: openai)"
    )
    parser.add_argument(
        "--rollout_n",
        type=int,
        default=1,
        help="Number of samples to generate per item (default: 1). First sample uses temperature=0, rest use input temperature."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Batch size for processing (default: None, process all at once, only used with --generation_method vllm)"
    )
    parser.add_argument(
        "--use_chat_completion",
        action="store_true",
        help="Use chat completion API for SGLang instead of text completion (default: False, only used with --generation_method sglang)"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=1,
        help="Number of parallel workers for API calls (default: 1, only used with --generation_method claude, gemini, or sglang)"
    )
    return parser.parse_args()


# ==================== vLLM Generation Functions ====================

def batch_generate_vllm(llm, sampling_params, prompts, batch_size):
    """Generate text using vLLM in batches."""
    if batch_size:
        all_results = []
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i+batch_size]
            batch_results = llm.generate(batch_prompts, sampling_params)
            all_results.extend(batch_results)
    else:
        all_results = llm.generate(prompts, sampling_params)
    return all_results


# ==================== Claude API Generation Functions ====================

def generate_with_claude(client, model, messages, system_prompt, temperature, max_tokens):
    """
    Generate text using Claude API for a single message prompt.

    Args:
        client: Anthropic client instance
        model: Model identifier
        messages: Message dictionary or list of message dictionaries (each with 'role' and 'content')
        system_prompt: System prompt string
        temperature: Unused for Claude — kept for signature parity with the other backends.
            Sonnet 5 / Opus 4.6+ reject any explicit temperature/top_p/top_k with a 400 error,
            so this is never forwarded to the API.
        max_tokens: Maximum tokens to generate

    Returns:
        Generated text string
    """
    try:
        # Ensure messages is a list
        if not isinstance(messages, list):
            messages = [messages]

        # Prepare API parameters. No temperature/top_p/top_k here — current-generation
        # models (Sonnet 5, Opus 4.6+) 400 on any non-default sampling parameter.
        # Thinking is explicitly disabled since Sonnet 5 runs adaptive thinking by
        # default when the "thinking" field is omitted, which would otherwise add
        # unpredictable latency/cost to every generation.
        api_params = {
            "model": model,
            "max_tokens": max_tokens,
            "thinking": {"type": "disabled"},
            "messages": messages,
        }

        # Add system prompt if provided
        if system_prompt:
            api_params["system"] = system_prompt
        
        # Make API call
        response = client.messages.create(**api_params)

        # Extract text from response
        # Claude API returns content as a list of content blocks
        text = ""
        for content_block in response.content:
            if hasattr(content_block, 'text'):
                text += content_block.text
            elif isinstance(content_block, dict) and 'text' in content_block:
                text += content_block['text']
        
        return text
    except Exception as e:
        print(f"Error generating text: {e}")
        return ""


def batch_generate_claude(client, model, messages_list, system_prompts_list, temperature, max_tokens, num_workers=1):
    """
    Generate text using Claude API.
    
    Args:
        client: Anthropic client instance
        model: Model identifier
        messages_list: List of message dictionaries
        system_prompts_list: List of system prompt strings (or single string for all)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        num_workers: Number of parallel workers
        
    Returns:
        List of generated text strings
    """
    # Try to import tqdm for progress bar, fall back to simple prints
    try:
        from tqdm import tqdm
        use_tqdm = True
    except ImportError:
        use_tqdm = False
    
    # Handle system_prompts_list - can be a single string or a list
    if isinstance(system_prompts_list, str):
        system_prompts_list = [system_prompts_list] * len(messages_list)
    elif len(system_prompts_list) != len(messages_list):
        # Pad or truncate to match length
        if len(system_prompts_list) == 0:
            system_prompts_list = [SYSTEM_PROMPT] * len(messages_list)
        else:
            system_prompts_list = [system_prompts_list[i % len(system_prompts_list)] 
                                 for i in range(len(messages_list))]
    
    total_items = len(messages_list)
    
    if num_workers > 1:
        # Parallel execution
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        results = [None] * total_items
        
        def process_item(idx, messages, system_prompt):
            result = generate_with_claude(
                client, model, messages, system_prompt,
                temperature, max_tokens
            )
            return idx, result
        
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(process_item, i, messages_list[i], system_prompts_list[i]): i
                for i in range(total_items)
            }
            
            if use_tqdm:
                with tqdm(total=total_items, desc="Generating", unit="item") as pbar:
                    for future in as_completed(futures):
                        idx, result = future.result()
                        results[idx] = result
                        pbar.update(1)
            else:
                completed = 0
                for future in as_completed(futures):
                    idx, result = future.result()
                    results[idx] = result
                    completed += 1
                    print(f"Processing item {completed}/{total_items}", end='\r')
                print()  # New line after completion
    else:
        # Sequential execution
        results = []
        
        # Create iterator with progress bar
        iterator = enumerate(messages_list)
        if use_tqdm:
            iterator = tqdm(enumerate(messages_list), desc="Generating", total=total_items, unit="item")
        
        for i, messages in iterator:
            if not use_tqdm:
                print(f"Processing item {i + 1}/{total_items}", end='\r')
            
            result = generate_with_claude(
                client, model, messages, system_prompts_list[i],
                temperature, max_tokens
            )
            results.append(result)
        
        if not use_tqdm:
            print()  # New line after completion
    
    return results


# ==================== Gemini API Generation Functions ====================

def generate_with_gemini(client, model, contents, system_instruction, temperature, max_tokens):
    """
    Generate text using Gemini API for a single prompt.
    
    Args:
        client: Google genai Client instance
        model: Model identifier (e.g., 'gemini-3-flash-preview')
        contents: Content string or list of content strings
        system_instruction: System instruction string
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate (max_output_tokens in Gemini API)
        
    Returns:
        Generated text string
    """
    try:
        from google.genai import types
        
        # Create config with temperature and system instruction
        config_params = {
            "temperature": temperature,
        }
        
        # Add max_output_tokens if specified
        if max_tokens:
            config_params["max_output_tokens"] = max_tokens
        
        # Add system instruction if provided
        if system_instruction:
            config_params["system_instruction"] = system_instruction
        
        config = types.GenerateContentConfig(**config_params)
        
        # Prepare API parameters
        api_params = {
            "model": model,
            "contents": contents,
            "config": config,
        }
        
        # Make API call
        response = client.models.generate_content(**api_params)
        if response.text is None:
            return ""
        
        return response.text
    except Exception as e:
        print(f"Error generating text: {e}")
        return ""


def batch_generate_gemini(client, model, contents_list, system_instructions_list, temperature, max_tokens, num_workers=1):
    """
    Generate text using Gemini API.
    
    Args:
        client: Google genai Client instance
        model: Model identifier
        contents_list: List of content strings
        system_instructions_list: List of system instruction strings (or single string for all)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        num_workers: Number of parallel workers
        
    Returns:
        List of generated text strings
    """
    # Try to import tqdm for progress bar, fall back to simple prints
    try:
        from tqdm import tqdm
        use_tqdm = True
    except ImportError:
        use_tqdm = False
    
    # Handle system_instructions_list - can be a single string or a list
    if isinstance(system_instructions_list, str):
        system_instructions_list = [system_instructions_list] * len(contents_list)
    elif len(system_instructions_list) != len(contents_list):
        # Pad or truncate to match length
        if len(system_instructions_list) == 0:
            system_instructions_list = [SYSTEM_PROMPT] * len(contents_list)
        else:
            system_instructions_list = [system_instructions_list[i % len(system_instructions_list)] 
                                       for i in range(len(contents_list))]
    
    total_items = len(contents_list)
    
    if num_workers > 1:
        # Parallel execution
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        results = [None] * total_items
        
        def process_item(idx, contents, system_instruction):
            result = generate_with_gemini(
                client, model, contents, system_instruction,
                temperature, max_tokens
            )
            return idx, result
        
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(process_item, i, contents_list[i], system_instructions_list[i]): i
                for i in range(total_items)
            }
            
            if use_tqdm:
                with tqdm(total=total_items, desc="Generating", unit="item") as pbar:
                    for future in as_completed(futures):
                        idx, result = future.result()
                        results[idx] = result
                        pbar.update(1)
            else:
                completed = 0
                for future in as_completed(futures):
                    idx, result = future.result()
                    results[idx] = result
                    completed += 1
                    print(f"Processing item {completed}/{total_items}", end='\r')
                print()  # New line after completion
    else:
        # Sequential execution
        results = []
        
        # Create iterator with progress bar
        iterator = enumerate(contents_list)
        if use_tqdm:
            iterator = tqdm(enumerate(contents_list), desc="Generating", total=total_items, unit="item")
        
        for i, contents in iterator:
            if not use_tqdm:
                print(f"Processing item {i + 1}/{total_items}", end='\r')
            
            result = generate_with_gemini(
                client, model, contents, system_instructions_list[i],
                temperature, max_tokens
            )
            results.append(result)
        
        if not use_tqdm:
            print()  # New line after completion
    
    return results


# ==================== SGLang API Generation Functions ====================

def generate_with_sglang(client, model_id, prompt, temperature, max_tokens, top_p, use_chat):
    """
    Generate text using SGLang API for a single prompt.
    
    Args:
        client: OpenAI client instance
        model_id: Model identifier
        prompt: Text prompt (string) or messages (list of dicts for chat)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        top_p: Top-p sampling parameter
        use_chat: Whether to use chat completion API
        
    Returns:
        Generated text string
    """
    try:
        if use_chat or isinstance(prompt, list):
            # Chat completion
            response = client.chat.completions.create(
                model=model_id,
                messages=prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                n=1,
            )
            return response.choices[0].message.content
        else:
            # Text completion
            response = client.completions.create(
                model=model_id,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                n=1,
            )
            return response.choices[0].text
    except Exception as e:
        print(f"Error generating text: {e}")
        return ""


def batch_generate_sglang(client, model_id, prompts_list, temperature, max_tokens, top_p, use_chat, num_workers=1):
    """
    Generate text using SGLang API.
    
    Args:
        client: OpenAI client instance
        model_id: Model identifier
        prompts_list: List of prompts (strings or message lists)
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        top_p: Top-p sampling parameter
        use_chat: Whether to use chat completion API
        num_workers: Number of parallel workers
        
    Returns:
        List of generated text strings
    """
    # Try to import tqdm for progress bar, fall back to simple prints
    try:
        from tqdm import tqdm
        use_tqdm = True
    except ImportError:
        use_tqdm = False
    
    total_items = len(prompts_list)
    
    if num_workers > 1:
        # Parallel execution
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        results = [None] * total_items
        
        def process_item(idx, prompt):
            result = generate_with_sglang(
                client, model_id, prompt, temperature, max_tokens, top_p, use_chat
            )
            return idx, result
        
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(process_item, i, prompts_list[i]): i
                for i in range(total_items)
            }
            
            if use_tqdm:
                with tqdm(total=total_items, desc="Generating", unit="item") as pbar:
                    for future in as_completed(futures):
                        idx, result = future.result()
                        results[idx] = result
                        pbar.update(1)
            else:
                completed = 0
                for future in as_completed(futures):
                    idx, result = future.result()
                    results[idx] = result
                    completed += 1
                    print(f"Processing item {completed}/{total_items}", end='\r')
                print()  # New line after completion
    else:
        # Sequential execution
        results = []
        
        # Create iterator with progress bar
        iterator = enumerate(prompts_list)
        if use_tqdm:
            iterator = tqdm(enumerate(prompts_list), desc="Generating", total=total_items, unit="item")
        
        for i, prompt in iterator:
            if not use_tqdm:
                print(f"Processing item {i + 1}/{total_items}", end='\r')
            
            result = generate_with_sglang(
                client, model_id, prompt, temperature, max_tokens, top_p, use_chat
            )
            results.append(result)
        
        if not use_tqdm:
            print()  # New line after completion
    
    return results


# ==================== Main Function ====================

def main():
    args = parse_args()
    
    model_path = args.model_path
    data_path = args.data_path
    output_dir = args.output_dir
    generation_method = args.generation_method

    # Initialize generation backend
    if generation_method == "vllm":
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        llm = LLM(
            model=model_path,
            tensor_parallel_size=args.tensor_parallel_size,
            seed=args.seed
        )
        
        # Create sampling params for first sample (temperature=0) and remaining samples (input temperature)
        sampling_params_first = SamplingParams(
            temperature=0.0,
            max_tokens=args.max_tokens,
            seed=args.seed,
            top_p=1.0,
            top_k=-1
        )
        sampling_params_rest = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_tokens
        )
        client = None
        model_id = None
    elif generation_method == "claude":
        from anthropic import Anthropic
        
        api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Anthropic API key is required. Set ANTHROPIC_API_KEY environment variable or use --api_key argument.")
        
        client = Anthropic(api_key=api_key)
        tokenizer = None  # Not needed for Claude API
        llm = None
        model_id = None
    elif generation_method == "gemini":
        from google import genai
        
        api_key = args.api_key or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("Google API key is required. Set GOOGLE_API_KEY environment variable or use --api_key argument.")
        
        client = genai.Client(api_key=api_key)
        tokenizer = None  # Not needed for Gemini API
        llm = None
        model_id = None
    else:  # sglang
        from openai import OpenAI
        import requests
        
        url = f"http://{args.server_address}:{args.server_port}"
        # Use dummy API key for local servers if not set (local servers don't require real API keys)
        api_key = args.api_key or os.environ.get("SGLANG_KEY", "dummy")
        # Set a reasonable timeout for long generations (10 minutes)
        timeout_seconds = 600
        client = OpenAI(
            api_key=api_key, 
            base_url=f"{url}/v1", 
            timeout=timeout_seconds, 
            max_retries=0
        )
        print(f"SGLang server URL: {url}/v1")
        
        # Use actual model name if provided, otherwise try to get first model from server
        if model_path and model_path not in ["default", "None", None]:
            model_id = model_path
        else:
            # Try to get the first available model from the server
            try:
                models_response = requests.get(f"{url}/v1/models", timeout=5)
                if models_response.status_code == 200:
                    models_data = models_response.json()
                    if models_data.get("data") and len(models_data["data"]) > 0:
                        model_id = models_data["data"][0]["id"]
                        print(f"Using model from server: {model_id}")
                    else:
                        raise ValueError("No models available on server")
                else:
                    raise ValueError(f"Failed to get models from server: {models_response.status_code}")
            except Exception as e:
                raise ValueError(f"Could not determine model name. Please specify model_path. Error: {e}")
        
        tokenizer = None  # Not needed for SGLang API
        llm = None

    def process_local_data(example):
        example['level'] = example.get('difficulty', example.get('level', 0))
        if 'pytorch' not in example:
            example['pytorch'] = example.get('pytorch_inputs', '') + '\n\n' + example.get('pytorch_code', '').replace("import torch\n", "")
        
        # Choose prompt style based on argument
        if args.prompt_style == "openai":
            user_content = get_user_prompt_with_example(example['pytorch'] + '\n')
        else:  # original
            user_content = get_user_prompt(example['pytorch'] + '\n')
        
        if generation_method == "vllm":
            example["prompt"] = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": user_content
                }
            ]
            example["prompt"] = tokenizer.apply_chat_template(example['prompt'], tokenize=False, add_generation_prompt=True)
        elif generation_method == "claude":
            example["messages"] = [
                {
                    "role": "user",
                    "content": user_content
                }
            ]
            example["system_prompt"] = SYSTEM_PROMPT
        elif generation_method == "gemini":
            example["contents"] = user_content
            example["system_instruction"] = SYSTEM_PROMPT
        else:  # sglang
            if args.use_chat_completion:
                # For chat completion, use messages format
                example["sglang_prompt"] = [
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": user_content
                    }
                ]
            else:
                # For text completion, combine system and user prompts
                example["sglang_prompt"] = f"{SYSTEM_PROMPT}\n\n{user_content}"
        return example

    # Load and process data
    if 'jsonl' in data_path:
        with open(data_path, 'r') as f:
            data = [json.loads(line) for line in f.readlines()]
        data = Dataset.from_list(data)
        data = data.map(process_local_data)
    elif 'json' in data_path:
        with open(data_path, 'r') as f:
            data = json.load(f)
        data = Dataset.from_list(data)
        data = data.map(process_local_data)
    elif 'parquet' in data_path:
        data = load_dataset("parquet", data_files={"test": data_path})
        data = data["test"]
        data = data.map(process_local_data)

    # Prepare prompts/messages based on generation method
    if generation_method == "vllm":
        prompts_list = data['prompt']
        sum_len = sum(len(prompt) for prompt in prompts_list)
        print(f"First prompt: {prompts_list[0] if prompts_list else 'N/A'}")
        print(f"Total prompt length: {sum_len}")
    elif generation_method == "claude":
        messages_list = []
        system_prompts_list = []
        
        for i in range(len(data)):
            if 'messages' in data[i]:
                messages_list.append(data[i]['messages'])
                # Extract system prompt from messages if present
                system_prompt = None
                for msg in data[i]['messages']:
                    if isinstance(msg, dict) and msg.get('role') == 'system':
                        system_prompt = msg.get('content', SYSTEM_PROMPT)
                        # Remove system message from messages list (Claude API uses separate system parameter)
                        messages_list[-1] = [m for m in messages_list[-1] if m.get('role') != 'system']
                        break
                system_prompts_list.append(system_prompt or SYSTEM_PROMPT)
            else:
                # Fallback: create user message from prompt if it's a string
                messages_list.append([{"role": "user", "content": data[i].get('prompt', '')}])
                system_prompts_list.append(SYSTEM_PROMPT)
        
        # For local data, use the system_prompt field if available
        if 'system_prompt' in data.column_names:
            system_prompts_list = data['system_prompt']
            # Ensure it's a list
            if not isinstance(system_prompts_list, list):
                system_prompts_list = list(system_prompts_list)
            # Ensure length matches
            if len(system_prompts_list) != len(messages_list):
                system_prompts_list = [system_prompts_list[i] if i < len(system_prompts_list) else SYSTEM_PROMPT 
                                       for i in range(len(messages_list))]
        
        sum_len = sum(len(str(msg)) for msg in messages_list)
        print(f"First prompt: {messages_list[0] if messages_list else 'N/A'}")
        print(f"Total prompt length: {sum_len}")
    elif generation_method == "gemini":
        contents_list = []
        system_instructions_list = []
        
        for i in range(len(data)):
            if 'contents' in data[i]:
                contents_list.append(data[i]['contents'])
            else:
                # Fallback: create content from prompt if it's a string
                contents_list.append(data[i].get('prompt', ''))
            
            # Get system instruction
            if 'system_instruction' in data[i]:
                system_instructions_list.append(data[i]['system_instruction'])
            else:
                system_instructions_list.append(SYSTEM_PROMPT)
        
        # For local data, use the system_instruction field if available
        if 'system_instruction' in data.column_names:
            system_instructions_list = data['system_instruction']
            # Ensure it's a list
            if not isinstance(system_instructions_list, list):
                system_instructions_list = list(system_instructions_list)
            # Ensure length matches
            if len(system_instructions_list) != len(contents_list):
                system_instructions_list = [system_instructions_list[i] if i < len(system_instructions_list) else SYSTEM_PROMPT 
                                           for i in range(len(contents_list))]
        
        sum_len = sum(len(str(contents)) for contents in contents_list)
        print(f"First prompt: {contents_list[0] if contents_list else 'N/A'}")
        print(f"Total prompt length: {sum_len}")
    else:  # sglang
        sglang_prompts_list = data['sglang_prompt']
        sum_len = sum(len(str(prompt)) for prompt in sglang_prompts_list)
        print(f"First prompt: {sglang_prompts_list[0] if sglang_prompts_list else 'N/A'}")
        print(f"Total prompt length: {sum_len}")

    start = time.time()
    results_gathered = []
    
    if args.rollout_n > 0:
        if generation_method == "vllm":
            # First sample: temperature=0 (greedy)
            print(f"Generating first samples (temperature=0) for {len(prompts_list)} items...")
            first_results = batch_generate_vllm(llm, sampling_params_first, prompts_list, args.batch_size)
            first_results_text = [r.outputs[0].text for r in first_results]
            results_gathered.extend(first_results_text)
            
            # Remaining samples: use input temperature
            if args.rollout_n > 1:
                print(f"Generating remaining {args.rollout_n - 1} samples (temperature={args.temperature}) for {len(prompts_list)} items...")
                for sample_idx in range(1, args.rollout_n):
                    rest_results = batch_generate_vllm(llm, sampling_params_rest, prompts_list, args.batch_size)
                    rest_results_text = [r.outputs[0].text for r in rest_results]
                    results_gathered.extend(rest_results_text)
        elif generation_method == "claude":
            # First sample: temperature=0 (greedy)
            print(f"Generating first samples (temperature=0) for {len(messages_list)} items...")
            first_results = batch_generate_claude(
                client, model_path, messages_list, system_prompts_list,
                temperature=0.0, max_tokens=args.max_tokens, num_workers=args.num_workers
            )
            results_gathered.extend(first_results)
            
            # Remaining samples: use input temperature
            if args.rollout_n > 1:
                print(f"Generating remaining {args.rollout_n - 1} samples (temperature={args.temperature}) for {len(messages_list)} items...")
                for sample_idx in range(1, args.rollout_n):
                    rest_results = batch_generate_claude(
                        client, model_path, messages_list, system_prompts_list,
                        temperature=args.temperature, max_tokens=args.max_tokens, num_workers=args.num_workers
                    )
                    results_gathered.extend(rest_results)
        elif generation_method == "gemini":
            # First sample: temperature=0 (greedy)
            print(f"Generating first samples (temperature=0) for {len(contents_list)} items...")
            first_results = batch_generate_gemini(
                client, model_path, contents_list, system_instructions_list,
                temperature=0.0, max_tokens=args.max_tokens, num_workers=args.num_workers
            )
            results_gathered.extend(first_results)
            
            # Remaining samples: use input temperature
            if args.rollout_n > 1:
                print(f"Generating remaining {args.rollout_n - 1} samples (temperature={args.temperature}) for {len(contents_list)} items...")
                for sample_idx in range(1, args.rollout_n):
                    rest_results = batch_generate_gemini(
                        client, model_path, contents_list, system_instructions_list,
                        temperature=args.temperature, max_tokens=args.max_tokens, num_workers=args.num_workers
                    )
                    results_gathered.extend(rest_results)
        else:  # sglang
            # First sample: temperature=0 (greedy)
            print(f"Generating first samples (temperature=0) for {len(sglang_prompts_list)} items...")
            first_results = batch_generate_sglang(
                client, model_id, sglang_prompts_list,
                temperature=0.0, max_tokens=args.max_tokens, 
                top_p=args.top_p, use_chat=args.use_chat_completion, num_workers=args.num_workers
            )
            results_gathered.extend(first_results)
            
            # Remaining samples: use input temperature
            if args.rollout_n > 1:
                print(f"Generating remaining {args.rollout_n - 1} samples (temperature={args.temperature}) for {len(sglang_prompts_list)} items...")
                for sample_idx in range(1, args.rollout_n):
                    rest_results = batch_generate_sglang(
                        client, model_id, sglang_prompts_list,
                        temperature=args.temperature, max_tokens=args.max_tokens,
                        top_p=args.top_p, use_chat=args.use_chat_completion, num_workers=args.num_workers
                    )
                    results_gathered.extend(rest_results)

    # Clean up results
    if generation_method == "vllm":
        eos_token = tokenizer.eos_token if tokenizer.eos_token else ""
        results = [r.replace(eos_token, "").lstrip() for r in results_gathered]
    else:  # claude, gemini, or sglang
        results = [r.lstrip() for r in results_gathered]

    timediff = time.time() - start
    print(f"time elapsed: {timediff}")
    new_data = []

    # Group results by item and format output
    # Results are organized as: [all_first_samples, all_second_samples, ..., all_nth_samples]
    if generation_method == "vllm":
        num_items = len(prompts_list)
    elif generation_method == "claude":
        num_items = len(messages_list)
    elif generation_method == "gemini":
        num_items = len(contents_list)
    else:  # sglang
        num_items = len(sglang_prompts_list)
    
    # Access dataset fields directly (HuggingFace Dataset objects use [] not .get())
    if 'level' in data.column_names:
        level_list = data['level']
    else:
        level_list = [0] * num_items
    
    if 'pytorch' in data.column_names:
        pytorch_list = data['pytorch']
    else:
        pytorch_list = [''] * num_items
    
    for i in range(num_items):
        d = {
            "level": level_list[i] if i < len(level_list) else 0,
            "pytorch": pytorch_list[i] if i < len(pytorch_list) else "",
            "generated": results[i] if i < len(results) else "",
        }
        
        # Add additional generations as generated2, generated3, etc.
        # Second sample is at index num_items + i, third at 2*num_items + i, etc.
        for sample_idx in range(1, args.rollout_n):
            result_idx = sample_idx * num_items + i
            if result_idx < len(results):
                d[f"generated{sample_idx + 1}"] = results[result_idx]
            else:
                d[f"generated{sample_idx + 1}"] = ""
        
        new_data.append(d)

    output_dir_path = os.path.dirname(output_dir)
    if output_dir_path:
        os.makedirs(output_dir_path, exist_ok=True)

    with open(output_dir, 'w') as f:
        json.dump(new_data, f, indent=2)


if __name__ == "__main__":
    main()