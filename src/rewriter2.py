import textwrap
from typing import Any
import argparse
from pathlib import Path
import torch

def parse_args():
    parser = argparse.ArgumentParser(description="Export compute graph of Pytorch Module")
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the Pytorch Module"
    )
    parser.add_argument(
        "--output",
        type=str,
        help="Path to the output file"
    )
    return parser.parse_args()

def _arg_to_str(arg: Any) -> str:
    """Recursively convert an FX node argument to its source-code representation."""
    import torch
    from torch.fx.node import Node

    if isinstance(arg, Node):
        return arg.name                          # reference another node by name

    if isinstance(arg, (list, tuple)):
        inner = ", ".join(_arg_to_str(a) for a in arg)
        return f"[{inner}]" if isinstance(arg, list) else f"({inner},)" if len(arg) == 1 else f"({inner})"

    if isinstance(arg, torch.dtype):
        return f"torch.{str(arg).split('.')[-1]}"   # e.g. torch.float32

    if isinstance(arg, torch.device):
        return repr(arg)                         # device(type='cuda', index=0)

    if isinstance(arg, torch.memory_format):
        return f"torch.{str(arg).split('.')[-1]}"

    if isinstance(arg, float):
        # preserve full precision for constants like 0.7978845608028654
        return repr(arg)

    return repr(arg)


def _kwargs_to_str(kwargs: dict) -> str:
    if not kwargs:
        return ""
    parts = [f"{k}={_arg_to_str(v)}" for k, v in kwargs.items()]
    return ", " + ", ".join(parts)


def _target_to_str(target: Any) -> str:
    """Convert a call_function target to a fully-qualified aten string."""
    import operator
    
    # Handle common builtins
    if target is operator.getitem:
        return "operator.getitem"

    if hasattr(target, "__module__") and hasattr(target, "__name__"):
        # e.g. <OpOverload(op='aten.add', overload='Tensor')>
        name = str(target)                       # 'aten.add.Tensor'
        if name.startswith("aten."):
            return f"torch.ops.{name}"
        return name
    return str(target)


# ── main code generator ───────────────────────────────────────────────────────

def generate_code(graph, function_name: str = "graph_forward") -> str:
    import torch.fx as fx

    placeholders: list[str] = []
    body_lines:   list[str] = []
    output_expr:  str       = "None"

    for node in graph.nodes:
        if node.op == "placeholder":
            placeholders.append(node.name)
            body_lines.append(f"{node.name} = ph['{node.name}']")

        elif node.op == "call_function":
            args_str   = ", ".join(_arg_to_str(a) for a in node.args)
            kwargs_str = _kwargs_to_str(node.kwargs)
            target_str = _target_to_str(node.target)
            body_lines.append(f"{node.name} = {target_str}({args_str}{kwargs_str})")

        elif node.op == "call_method":
            # e.g. tensor.contiguous()
            self_arg   = _arg_to_str(node.args[0])
            rest_args  = ", ".join(_arg_to_str(a) for a in node.args[1:])
            kwargs_str = _kwargs_to_str(node.kwargs)
            sep        = ", " if rest_args else ""
            body_lines.append(
                f"{node.name} = {self_arg}.{node.target}({rest_args}{sep}{kwargs_str})"
            )

        elif node.op == "call_module":
            # rare in exported graphs, but handle gracefully
            args_str   = ", ".join(_arg_to_str(a) for a in node.args)
            kwargs_str = _kwargs_to_str(node.kwargs)
            body_lines.append(
                f"{node.name} = modules['{node.target}']({args_str}{kwargs_str})"
            )
        
        elif node.op == "get_attr":
            body_lines.append(f"{node.name} = ph['{node.name}']")  # keep this as-is

        elif node.op == "output":
            # node.args[0] is a tuple/list of output nodes
            output_expr = _arg_to_str(node.args[0])

    # ── assemble the file ─────────────────────────────────────────────────────
    ph_params = ", ".join(f"ph['{p}']" for p in placeholders)

    # docstring for the placeholder dict
    ph_doc_lines = [
        '    """',
        "    ph: dict mapping placeholder names to tensors.",
        "    Expected keys:",
    ] + [f"        '{p}'" for p in placeholders] + ['    """']

    # function signature – accept a dict so callers can do ph = get_placeholders(...)
    sig = f"def {function_name}(ph: dict):"

    body_indented = textwrap.indent("\n".join(body_lines), "    ")

    return_stmt   = f"    return {output_expr}"

    code = "\n".join([
        '"""',
        "Auto-generated forward pass from torch.export graph.",
        "Call graph_forward(ph) where ph is a dict of placeholder tensors.",
        '"""',
        "",
        "import torch",
        "import operator",
        "",
        "",
        sig,
        "\n".join(ph_doc_lines),
        body_indented,
        return_stmt,
        "",
    ])

    return code


# ── convenience: also generate the get_placeholders() helper ─────────────────

def generate_placeholder_loader(graph, constants, exported, submods: dict) -> str:
    from torch.export.graph_signature import InputKind
    import torch

    placeholder_names: list[str] = [
        node.name for node in graph.nodes if node.op == "placeholder"
    ]

    param_placeholders  = [n for n in placeholder_names if n.startswith("p_")]
    buffer_placeholders = [n for n in placeholder_names if n.startswith("b_")]
    const_placeholders  = [n for n in placeholder_names if n.startswith("c_")]
    input_placeholders  = [
        n for n in placeholder_names
        if not n.startswith(("p_", "b_", "c_"))
    ]

    # Build mapping: ph_name -> original dotted parameter/buffer name
    param_map  = {}  # ph_name -> target
    buffer_map = {}  # ph_name -> target
    for inp in exported.graph_signature.input_specs:
        if inp.kind == InputKind.PARAMETER:
            param_map[inp.arg.name] = inp.target
        elif inp.kind == InputKind.BUFFER:
            buffer_map[inp.arg.name] = inp.target

    # Emit hardcoded mapping
    param_map_str  = repr(param_map)
    buffer_map_str = repr(buffer_map)

    lines = [
        "def get_placeholders(model, *inputs):",
        '    """',
        "    Collect all placeholder tensors needed by graph_forward().",
        '    """',
        "    ph = {}",
        "",
        "    # ── parameters ──────────────────────────────────────────────",
        f"    _param_map = {param_map_str}",
        "    _params = dict(model.named_parameters(remove_duplicate=False))",
        "    for ph_name, target in _param_map.items():",
        "        ph[ph_name] = _params[target]",
        "",
        "    # ── buffers ─────────────────────────────────────────────────",
        f"    _buffer_map = {buffer_map_str}",
        "    _buffers = dict(model.named_buffers())",
        "    for ph_name, target in _buffer_map.items():",
        "        ph[ph_name] = _buffers[target]",
        "",
    ]
    
    for name, tensor in constants.items():
        cname = 'c_' + name.replace('.', '_')
        if cname in const_placeholders:
            lines.append(
                f"    ph['{cname}'] = torch.tensor({tensor.item()!r}, "
                f"dtype=torch.{str(tensor.dtype).split('.')[-1]})"
            )

    if input_placeholders:
        lines += [
            "    # ── runtime inputs ───────────────────────────────────────",
        ]
        for i, name in enumerate(input_placeholders):
            lines.append(f"    ph['{name}'] = inputs[{i}]")
        lines.append("")
    
    if submods:
        lines.append("    # ── nested submodules ───────────────────────────────────────")
        for ph_name in submods:
            lines.append(f"    ph['{ph_name}'] = {ph_name}_forward")
        lines.append("")

    lines += [
        "    return ph",
        "",
    ]

    return "\n".join(lines)

# ── example usage helper ──────────────────────────────────────────────────────

def generate_example_usage(src):
    lines = [
        'if __name__ == "__main__":',
        textwrap.indent(src, "    "),
        "",
        "    model = Model(*get_init_inputs()).cuda()",
        "    inputs = get_inputs()",
        "    inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in inputs]",
        "    ph = get_placeholders(model, *inputs)",
        "    a, = graph_forward(ph)",
        "    b  = model(*inputs)",
        "    relative_error = (torch.abs(a - b) / (torch.abs(a) + 1e-8)).mean().item()",
        "    print(relative_error)"
    ]

    return "\n".join(lines)


# ── full pipeline helper ──────────────────────────────────────────────────────
def collect_submods(graph, graph_module) -> dict:
    """Recursively collect all get_attr GraphModule nodes."""
    import torch

    submods = {}
    for node in graph.nodes:
        if node.op == "get_attr":
            obj = graph_module
            for attr in node.target.split('.'):
                obj = getattr(obj, attr)
            print(obj.code)
            obj.graph.print_tabular()
            if isinstance(obj, torch.fx.GraphModule):
                submods[node.name] = obj
                # recurse into nested submods
                nested = collect_submods(obj.graph, obj)
                submods.update(nested)
    return submods


def generate_submods(submods: dict) -> str:
    lines = []
    for ph_name, gm in submods.items():
        # submod forward takes (ph_dict, *args) — but its graph uses
        # placeholder nodes directly, so generate with a ph dict too
        subgraph_code = generate_code(gm.graph, function_name=f"{ph_name}_forward")
        lines.append(subgraph_code)
    return "\n\n".join(lines)

def export_and_generate(src, model, example_inputs: tuple, output_path: str = "forward_generated.py"):
    import torch

    print("Exporting model with torch.export ...")
    exported = torch.export.export(model, args=example_inputs, strict=False)
    graph    = exported.graph

    print(f"Graph has {sum(1 for n in graph.nodes)} nodes")
    print("Generating code ...")

    # Collect all nested GraphModules
    submods = collect_submods(graph, exported.graph_module)
    print(f"Found {len(submods)} nested submodules: {list(submods.keys())}")

    submod_code      = generate_submods(submods)
    forward_code     = generate_code(graph)
    placeholder_code = generate_placeholder_loader(graph, exported.constants, exported, submods)
    example_code     = generate_example_usage(src)

    full_code = "\n\n".join(filter(bool, [
        '"""Auto-generated from torch.export graph."""',
        "import torch\nimport operator\nfrom torch import device",
        submod_code,      # submod functions first (referenced by placeholder_code)
        placeholder_code, # get_placeholders() which refs submod functions
        forward_code,     # main graph_forward()
        example_code      # __main__ block
    ]))

    with open(output_path, "w") as f:
        f.write(full_code)

    print(f"Written to {output_path}")
    return full_code


# ── demo / standalone usage ───────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    input_path = args.input
    output_path = args.output
    if output_path is None:
        path = Path(input_path)
        output_path = str(path.parent / f"{path.stem}_rewritten{path.suffix}")

    with open(input_path, "r") as f:
        src = f.read()
    context = {}
    exec(src, context)

    get_inputs = context.get("get_inputs")
    get_init_inputs = context.get("get_init_inputs")
    Model = context.get("Model")
    model = Model(*get_init_inputs()).cuda()
    model.eval()
    inputs = get_inputs()
    inputs = tuple([x.cuda() if isinstance(x, torch.Tensor) else x for x in inputs])
    
    export_and_generate(
        src,
        model,
        example_inputs=inputs,
        output_path=output_path,
    )