"""
Configuration file for prompt templates used in PyTorch to Triton conversion tasks.
This file contains shared prompt information used across multiple scripts.
"""

TL_METHODS = [
    'PropagateNan', 'TRITON_MAX_TENSOR_NUMEL', 'abs', 'advance', 'arange',
    'argmax', 'argmin', 'associative_scan', 'atomic_add', 'atomic_and',
    'atomic_cas', 'atomic_max', 'atomic_min', 'atomic_or', 'atomic_xchg',
    'atomic_xor', 'bfloat16', 'block_type', 'broadcast', 'broadcast_to',
    'cast', 'cat', 'cdiv', 'ceil', 'clamp', 'const', 'const_pointer_type',
    'constexpr', 'cos', 'cumprod', 'cumsum', 'debug_barrier', 'device_assert',
    'device_print', 'div_rn', 'dot', 'dtype', 'erf', 'exp', 'exp2',
    'expand_dims', 'fdiv', 'flip', 'float16', 'float32', 'float64',
    'float8e4b15', 'float8e4b8', 'float8e4nv', 'float8e5', 'float8e5b16',
    'floor', 'fma', 'full', 'function_type', 'histogram',
    'inline_asm_elementwise', 'int1', 'int16', 'int32', 'int64', 'int8',
    'interleave', 'join', 'load', 'log', 'log2', 'make_block_ptr', 'max',
    'max_constancy', 'max_contiguous', 'maximum', 'min', 'minimum',
    'multiple_of', 'num_programs', 'pair_uniform_to_normal', 'permute',
    'philox', 'pi32_t', 'pointer_type', 'program_id', 'rand', 'rand4x',
    'randint', 'randint4x', 'randn', 'randn4x', 'range', 'ravel', 'reduce',
    'reshape', 'rsqrt', 'sigmoid', 'sin', 'softmax', 'sort', 'split', 'sqrt',
    'sqrt_rn', 'static_assert', 'static_print', 'static_range', 'store',
    'str_to_ty', 'sum', 'swizzle2d', 'tensor', 'trans', 'uint16', 'uint32',
    'uint64', 'uint8', 'uint_to_uniform_float', 'umulhi', 'view', 'void',
    'where', 'xor_sum', 'zeros', 'zeros_like'
]

SYSTEM_PROMPT = """You are a helpful assistant that converts PyTorch code into Triton kernels."""


def get_user_prompt(pytorch_impl):
    """
    Generate a user prompt for converting PyTorch code to Triton kernel.
    
    Args:
        pytorch_impl: The PyTorch implementation code as a string
        
    Returns:
        A formatted prompt string for the conversion task
    """
    prompt = f"""Convert this PyTorch implementation into an equivalent Triton kernel:

<torch_code>
{pytorch_impl}
</torch_code>

The Triton kernel should:
1. Import torch, triton, and triton.language as tl and other necessary modules
2. Use @triton.jit decorator on the kernel implementation (not the entrypoint function)
3. Have proper grid and block sizes
4. Use a mask in the load/store operations
5. Use typed constants (tl.constexpr)
6. Handle tensor dimensions correctly
7. Return output matching PyTorch's implementation
8. Do not include any test code in your response, only the Triton kernel implementation and entrypoint function

The triton.language (tl) module supports the following methods: {", ".join(TL_METHODS)}

The entrypoint function must be named: triton_fused_operator

No computation logic should be done within the entrypoint function. All computation logic should be done within the Triton kernel implementation.

The final generated code in the response must start with <triton_code> and end with </triton_code> tags."""

    return prompt


def get_user_prompt_with_example(pytorch_impl):
    """
    Generate a user prompt for converting PyTorch code to Triton kernel with detailed explanation and example.
    Designed for API models like GPT, Claude, Gemini, etc.
    
    Args:
        pytorch_impl: The PyTorch implementation code as a string
        
    Returns:
        A formatted prompt string for the conversion task with example
    """
    prompt = f"""## Task: Convert PyTorch to Efficient Triton Kernel

Convert the PyTorch `fused_operator()` function into an **efficient** Triton GPU kernel that produces identical numerical results while maximizing performance.

## Requirements

1. **Kernel Structure**: Use `@triton.jit` on **exactly one** kernel function; create entrypoint `triton_fused_operator` to launch the kernel. **Only one kernel is allowed** - all operations must be fused into a single kernel.
2. **Memory Efficiency**: 
   - Use `tl.load()`/`tl.store()` with masks for bounds checking
   - Ensure coalesced memory access patterns (contiguous loads/stores)
   - Handle tensor strides correctly to minimize memory transactions
   - Minimize redundant loads/stores
3. **Constants**: Use `tl.constexpr` for block sizes and compile-time constants
4. **Grid/Block Optimization**: 
   - Calculate grid dimensions from tensor shapes using `triton.cdiv()`
   - Choose block sizes (typically 128-1024) that maximize GPU utilization
5. **Computation Efficiency**:
   - **All operations must be fused into a single kernel** - only one `@triton.jit` decorated function is allowed
   - Use vectorized operations when applicable
   - Minimize register pressure by reusing variables
6. **Entrypoint**: Only handle tensor prep, kernel launch, and return results; NO computation logic
7. **Output**: Wrap code in `<triton_code>` tags (no markdown blocks); include imports

**Important**: Handle the tensor shapes from `get_inputs()` - use masks to prevent out-of-bounds access. **Prioritize efficiency** - the kernel should be optimized for GPU execution.

Available triton.language methods: {", ".join(TL_METHODS)}

## Example

**Input (PyTorch):**
```python
def get_inputs():
    tensor_0 = torch.randn([128], dtype=torch.float32)
    tensor_1 = torch.randn([128], dtype=torch.float32)
    return [tensor_0, tensor_1]

def fused_operator(tensor_0, tensor_1):
    tensor_2 = torch.add(tensor_0, tensor_1)
    return [tensor_2]
```

**Output (Triton):**
<triton_code>
import torch
import triton
import triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)

def triton_fused_operator(tensor_0, tensor_1):
    n_elements = tensor_0.numel()
    output = torch.empty_like(tensor_0)
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
    add_kernel[grid](tensor_0, tensor_1, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return [output]
</triton_code>

## Convert This Code

<torch_code>
{pytorch_impl}
</torch_code>

Generate an **efficient** Triton kernel that:
- Uses **exactly one kernel function** (only one `@triton.jit` decorated function)
- Minimizes memory transactions (coalesced access)
- Uses optimal block sizes for the tensor shapes
- Fuses all operations into the single kernel
- Maximizes GPU utilization

Return only the Triton code wrapped in <triton_code> tags."""

    return prompt

