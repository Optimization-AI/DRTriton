import anthropic
import time
import os
import json
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from evaluation.prompt_config import get_user_prompt, get_user_prompt_with_example, SYSTEM_PROMPT

# Models that predate the adaptive-thinking / effort API surface: no
# `output_config.effort`, and `thinking` only accepts the legacy
# {"type": "enabled", "budget_tokens": N}} form (or omit it entirely).
LEGACY_MODEL_PREFIXES = (
    "claude-sonnet-4-5",
    "claude-haiku-4-5",
    "claude-opus-4-5",
    "claude-opus-4-1",
    "claude-opus-4-0",
    "claude-sonnet-4-0",
)


def is_legacy_model(model):
    return model.startswith(LEGACY_MODEL_PREFIXES)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Triton code for subproblems using the Claude API")
    parser.add_argument(
        "--model",
        type=str,
        default="claude-sonnet-5",
        help="Claude model ID to use (default: claude-sonnet-5)"
    )
    parser.add_argument(
        "--data_path",
        type=str,
        required=True,
        help="Path to the subproblems JSONL file"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Output JSONL file path for results"
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=4096,
        help="Maximum tokens to generate (default: 4096)"
    )
    parser.add_argument(
        "--effort",
        type=str,
        choices=["low", "medium", "high", "xhigh", "max"],
        default="high",
        help="Thinking/output effort level (default: high)"
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="Enable adaptive thinking (off by default; adds latency/cost)"
    )
    parser.add_argument(
        "--prompt_style",
        type=str,
        choices=["openai", "original"],
        default="openai",
        help="Prompt style to use: 'openai' uses get_user_prompt_with_example, 'original' uses get_user_prompt (default: openai)"
    )
    parser.add_argument(
        "--max_concurrency",
        type=int,
        default=8,
        help="Number of concurrent API requests (default: 8)"
    )
    parser.add_argument(
        "--max_retries",
        type=int,
        default=5,
        help="Max retries per request for transient API errors (default: 5)"
    )
    return parser.parse_args()


def get_user_content(subproblem_code, prompt_style):
    """Build the user-turn content for a single subproblem."""
    if prompt_style == "openai":
        return get_user_prompt_with_example(subproblem_code)
    return get_user_prompt(subproblem_code)


def generate_one(client, model, user_content, max_tokens, effort, thinking, max_retries):
    """Call the Claude API for a single prompt, with manual retry on transient errors."""
    kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": user_content}],
    }
    if is_legacy_model(model):
        # No `effort` on these models (errors on Sonnet 4.5 / Haiku 4.5), and
        # thinking has no adaptive/disabled config — only an explicit token budget.
        if thinking:
            budget = max(1024, min(max_tokens - 256, max_tokens // 2))
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": budget}
    else:
        kwargs["output_config"] = {"effort": effort}
        # On claude-sonnet-5 adaptive thinking runs by default when "thinking" is
        # omitted, so disable it explicitly unless the caller opted in.
        if thinking:
            kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}
        else:
            kwargs["thinking"] = {"type": "disabled"}

    last_exception = None
    for attempt in range(max_retries):
        try:
            response = client.messages.create(**kwargs)
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError) as e:
            last_exception = e
            time.sleep(min(2 ** attempt, 30))
            continue
        except anthropic.APIStatusError:
            raise

        if response.stop_reason == "refusal":
            return ""

        return "".join(block.text for block in response.content if block.type == "text").lstrip()

    raise last_exception


def main():
    args = parse_args()

    client = anthropic.Anthropic()

    if is_legacy_model(args.model):
        print(f"Note: '{args.model}' is a legacy model — ignoring --effort (unsupported) "
              f"and using token-budget thinking instead of adaptive.")

    print(f"Loading data from {args.data_path}...")
    with open(args.data_path, 'r') as f:
        data = [json.loads(line) for line in f]

    print(f"Loaded {len(data)} items")

    # Flatten all subproblems into a single list of (item_idx, subproblem_idx, user_content)
    all_requests = []
    for idx, item in enumerate(data):
        if 'subproblems' not in item or not item['subproblems']:
            print(f"Warning: Item {idx} has no subproblems, skipping")
            continue

        for subproblem_idx, subproblem_code in enumerate(item['subproblems']):
            user_content = get_user_content(subproblem_code, args.prompt_style)
            all_requests.append((idx, subproblem_idx, user_content))

    print(f"Total requests to generate: {len(all_requests)}")

    if len(all_requests) == 0:
        print("No prompts to process. Exiting.")
        return

    print("\nExample prompt (first subproblem):")
    print("=" * 60)
    example = all_requests[0][2]
    print(example[:500] + "..." if len(example) > 500 else example)
    print("=" * 60)

    results = {}  # (item_idx, subproblem_idx) -> generated text
    start_time = time.time()

    print(f"\nGenerating with {args.max_concurrency} concurrent workers...")
    with ThreadPoolExecutor(max_workers=args.max_concurrency) as executor:
        future_to_key = {
            executor.submit(
                generate_one, client, args.model, user_content,
                args.max_tokens, args.effort, args.thinking, args.max_retries
            ): (item_idx, subproblem_idx)
            for item_idx, subproblem_idx, user_content in all_requests
        }

        for future in tqdm(as_completed(future_to_key), total=len(future_to_key), desc="Generating"):
            key = future_to_key[future]
            try:
                results[key] = future.result()
            except Exception as e:
                print(f"\nError on item {key}: {e}")
                results[key] = ""

    elapsed_time = time.time() - start_time
    print(f"\nGeneration completed in {elapsed_time:.2f} seconds")
    print(f"Average time per prompt: {elapsed_time / len(all_requests):.2f} seconds")

    # Organize results back into the original data structure
    print("\nOrganizing results...")
    for item in data:
        item['subproblems_triton'] = []

    for idx, item in enumerate(data):
        if 'subproblems' not in item or not item['subproblems']:
            continue
        for subproblem_idx in range(len(item['subproblems'])):
            item['subproblems_triton'].append(results.get((idx, subproblem_idx), ""))

    # Save results
    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print(f"\nSaving results to {args.output_path}...")
    with open(args.output_path, 'w') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')

    print(f"\nDone! Processed {len(data)} items with {len(all_requests)} total subproblems")

    subproblems_per_item = [len(item.get('subproblems', [])) for item in data]
    if subproblems_per_item:
        print(f"Subproblems per item - Min: {min(subproblems_per_item)}, Max: {max(subproblems_per_item)}, Avg: {sum(subproblems_per_item) / len(subproblems_per_item):.2f}")


if __name__ == "__main__":
    main()
