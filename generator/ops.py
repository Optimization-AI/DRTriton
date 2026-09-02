from ortools.sat.python import cp_model
import torch
import random
from typing import Dict, List, Optional
import warnings
from abc import ABC, abstractmethod

MAX_DIM = 5
MAX_SIZE = 8192
MAX_SIZE_TENSOR = 2 ** 30
MIN_SIZE_TENSOR = 2 ** 5
MAX_SIZE_PRODUCT = 2 ** 48
MAX_KERNEL_SIZE = 16
MIN_KERNEL_SIZE = 3
MIN_IN_CHANNELS = 16

def infer_dtype(*input_dtypes):
    if any(d is None for d in input_dtypes):
        return None
    
    dtypes = list(input_dtypes)
    
    if len(dtypes) == 1:
        return dtypes[0]
    
    dtype_priority = {
        torch.bool: 0,
        torch.uint8: 1,
        torch.int8: 2,
        torch.int16: 3,
        torch.int32: 4,
        torch.int64: 5,
        torch.float16: 6,
        torch.bfloat16: 7,
        torch.float32: 8,
        torch.float64: 9,
        torch.complex64: 10,
        torch.complex128: 11,
    }
    
    return max(dtypes, key=lambda d: dtype_priority.get(d, -1))


def format_dtype(dtype: Optional[torch.dtype]) -> Optional[str]:
    if dtype is None:
        return None
    return str(dtype)

class ParamsDict(dict):
    """A dictionary that automatically adds decision strategies when parameters are set."""
    def __init__(self, model: cp_model.CpModel):
        super().__init__()
        self.model = model
    
    def _is_cp_var(self, value):
        """Check if value is a CP-SAT variable (IntVar or BoolVar)."""
        if value is None:
            return False
        type_str = str(type(value))
        class_name = value.__class__.__name__ if hasattr(value, '__class__') else ''
        return 'IntVar' in type_str or 'BoolVar' in type_str or class_name in ('IntVar', 'BoolVar')
    
    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        # Check if value is a CP-SAT variable (IntVar or BoolVar)
        if self._is_cp_var(value):
            # Add decision strategy only for the newly added value
            self.model.add_decision_strategy(
                [value], cp_model.CHOOSE_FIRST, cp_model.SELECT_RANDOM_HALF
            )

class Edge:
    _next_id = 0
    
    def __init__(self, model: cp_model.CpModel, dtype = None):
        self.id = Edge._next_id
        Edge._next_id += 1
        self.model = model
        self.num = model.new_int_var(0, MAX_DIM, f'num_{self.id}')
        self.shape = [model.new_int_var(1, MAX_SIZE, f'var_{self.id}_{i}') for i in range(MAX_DIM)]
        for i in range(MAX_DIM):
            is_active = model.new_bool_var(f"active_{self.id}_{i}")
            self.model.add(self.num > MAX_DIM - 1 - i).only_enforce_if(is_active)
            self.model.add(self.num <= MAX_DIM - 1 - i).only_enforce_if(~is_active)
            self.model.add(self.shape[i] == 1).only_enforce_if(~is_active)
        
        prod = model.new_constant(1)
        for i in range(1, MAX_DIM + 1):
            geqi = model.new_bool_var("geqi")
            self.model.add(self.num >= i).only_enforce_if(geqi)
            self.model.add(self.num < i).only_enforce_if(~geqi)
            next_prod = model.new_int_var(1, MAX_SIZE_TENSOR, f'prod_{self.id}_{i}')
            new_prod = model.new_int_var(1, MAX_SIZE_TENSOR, f'new_prod_{self.id}_{i}')
            self.model.add_multiplication_equality(new_prod, [prod, self.shape[-i]])
            self.model.add(next_prod == new_prod).only_enforce_if(geqi)
            self.model.add(next_prod == prod).only_enforce_if(~geqi)
            prod = next_prod

        self.size = prod
        self.model.add(self.size <= MAX_SIZE_TENSOR)

        # size == 1 (scalar, num == 0) OR size >= MIN_SIZE_TENSOR
        is_scalar = model.new_bool_var(f'is_scalar_{self.id}')
        self.model.add(self.size == 1).only_enforce_if(is_scalar)
        self.model.add(self.num == 0).only_enforce_if(is_scalar)
        self.model.add(self.size >= MIN_SIZE_TENSOR).only_enforce_if(~is_scalar)
        self.model.add(self.num > 0).only_enforce_if(~is_scalar)

        self.dtype = dtype
        self.model.add_decision_strategy(
            self.shape + [self.num], cp_model.CHOOSE_FIRST, cp_model.SELECT_RANDOM_HALF
        )
            
    def __repr__(self):
        return f"Edge_{self.id}"

    def determine_shape(self, solver: cp_model.CpSolver):
        self.num = int(solver.Value(self.num))
        resolved_shape = [int(solver.Value(var)) for var in self.shape]
        if self.num == 0:
            self.shape = []
        else:
            self.shape = resolved_shape[-self.num:]

class BasicOp(ABC):
    def __init__(self, model: cp_model.CpModel, ins: List[Edge], dtype: Optional[torch.dtype] = None):
        self.model = model
        self.ins = ins
        if dtype:
            self.out = Edge(model, dtype)    
        else:
            self.out = Edge(model, infer_dtype(*[_.dtype for _ in self.ins]))
        self.params = ParamsDict(model)
        self.resolved_params: Dict[str, object] = {}
    
    @property
    @abstractmethod
    def torch_func(self) -> str:
        """Subclasses must define torch_func as a class attribute or property."""
        ...

    def __repr__(self):
        tensors = ", ".join(repr(t) for t in self.ins)
        args = ", ".join([f"{k} = {v}" for k, v in self.params.items()])
        return f"{self.out} = {self.__class__.__name__}({tensors}, {args})"

    def _product_var(
        self, factors: List[cp_model.IntVar], name: str
    ) -> cp_model.IntVar:
        if not factors:
            return self.model.new_constant(1)
        if len(factors) == 1:
            return factors[0]
        bound = MAX_SIZE_PRODUCT
        prod = self.model.new_int_var(1, bound, f"{name}_{self.out.id}")
        self.model.add_multiplication_equality(prod, factors)
        return prod

    def render(self, tensor_names: Dict[int, str]) -> Optional[str]:
        raise NotImplementedError

    def render_input(self, tensor_names: Dict[int, str]) -> Optional[str]:
        return None

    def flop(self) -> cp_model.LinearExpr:
        raise NotImplementedError

class UniqueVars:
    """Ensures all CP-SAT variables in the list take distinct values."""
    def __init__(self, model: cp_model.CpModel, vars: List[cp_model.IntVar]):
        for k1 in range(len(vars)):
            for k2 in range(k1 + 1, len(vars)):
                model.add(vars[k1] != vars[k2])


class MultiShapeRemove:
    """Constrains out_edge to have the shape of in_edge with the given positions removed."""
    def __init__(self, model: cp_model.CpModel, in_edge: Edge, out_edge: Edge, positions: List[cp_model.IntVar]):
        self.in_edge = in_edge
        self.out_edge = out_edge
        self.positions = positions

        model.add(in_edge.num >= len(positions))
        model.add(out_edge.num == in_edge.num - len(positions))

        UniqueVars(model, positions)

        for i in range(MAX_DIM):
            num_removed_before = model.new_int_var(0, len(positions), f'num_removed_before_{out_edge.id}_{i}')
            indicators = []
            for k, pos in enumerate(positions):
                is_before_or_at = model.new_bool_var(f'is_before_or_at_{out_edge.id}_{i}_{k}')
                model.add(MAX_DIM - in_edge.num + pos <= i).only_enforce_if(is_before_or_at)
                model.add(MAX_DIM - in_edge.num + pos > i).only_enforce_if(~is_before_or_at)
                indicators.append(is_before_or_at)
            model.add(num_removed_before == sum(indicators))

            is_removed = model.new_bool_var(f'is_removed_{out_edge.id}_{i}')
            per_pos_removed = []
            for k, pos in enumerate(positions):
                is_this_pos = model.new_bool_var(f'is_this_pos_{out_edge.id}_{i}_{k}')
                model.add(MAX_DIM - in_edge.num + pos == i).only_enforce_if(is_this_pos)
                model.add(MAX_DIM - in_edge.num + pos != i).only_enforce_if(~is_this_pos)
                per_pos_removed.append(is_this_pos)
            model.add_bool_or([*per_pos_removed, ~is_removed])
            for p in per_pos_removed:
                model.add(is_removed == 1).only_enforce_if(p)

            for j in range(MAX_DIM):
                is_target = model.new_bool_var(f'is_target_{out_edge.id}_{i}_{j}')
                model.add(i - num_removed_before + len(positions) == j).only_enforce_if(is_target)
                model.add(i - num_removed_before + len(positions) != j).only_enforce_if(~is_target)
                both = model.new_bool_var(f'both_{out_edge.id}_{i}_{j}')
                model.add_bool_and([~is_removed, is_target]).only_enforce_if(both)
                model.add_bool_or([is_removed, ~is_target]).only_enforce_if(~both)
                model.add(out_edge.shape[j] == in_edge.shape[i]).only_enforce_if(both)

class MultiShapeRemoveKeepDim:
    """Constrains out_edge to have the shape of in_edge with the given positions set to 1."""
    def __init__(self, model: cp_model.CpModel, in_edge: Edge, out_edge: Edge, positions: List[cp_model.IntVar]):
        self.in_edge = in_edge
        self.out_edge = out_edge
        self.positions = positions

        model.add(in_edge.num == out_edge.num)

        UniqueVars(model, positions)

        for i in range(MAX_DIM):
            is_removed = model.new_bool_var(f'is_removed_keepdim_{out_edge.id}_{i}')
            per_pos_removed = []
            for k, pos in enumerate(positions):
                is_this_pos = model.new_bool_var(f'is_this_pos_keepdim_{out_edge.id}_{i}_{k}')
                model.add(MAX_DIM - in_edge.num + pos == i).only_enforce_if(is_this_pos)
                model.add(MAX_DIM - in_edge.num + pos != i).only_enforce_if(~is_this_pos)
                per_pos_removed.append(is_this_pos)
            model.add_bool_or([*per_pos_removed, ~is_removed])
            for p in per_pos_removed:
                model.add(is_removed == 1).only_enforce_if(p)

            model.add(out_edge.shape[i] == 1).only_enforce_if(is_removed)
            model.add(out_edge.shape[i] == in_edge.shape[i]).only_enforce_if(~is_removed)


class Randn(BasicOp):
    torch_func = "torch.randn"
    def __init__(self, model):
        super().__init__(model, [], torch.float32)
    
    def render_input(self, tensor_names: Dict[int, str]) -> str:
        dtype_name = format_dtype(self.out.dtype)
        dtype_arg = f", dtype={dtype_name}" if dtype_name else ""
        return f"    {tensor_names[self.out.id]} = torch.randn({self.out.shape}{dtype_arg})"

    def flop(self) -> cp_model.LinearExpr:
        return 0

class Ones(BasicOp):
    torch_func = "torch.ones"
    def __init__(self, model):
        super().__init__(model, [], torch.float32)
    
    def render_input(self, tensor_names: Dict[int, str]) -> str:
        dtype_name = format_dtype(self.out.dtype)
        dtype_arg = f", dtype={dtype_name}" if dtype_name else ""
        return f"    {tensor_names[self.out.id]} = torch.ones({self.out.shape}{dtype_arg})"

    def flop(self) -> cp_model.LinearExpr:
        return 0

class Zeros(BasicOp):
    torch_func = "torch.zeros"
    def __init__(self, model):
        super().__init__(model, [], torch.float32)
    
    def render_input(self, tensor_names: Dict[int, str]) -> str:
        dtype_name = format_dtype(self.out.dtype)
        dtype_arg = f", dtype={dtype_name}" if dtype_name else ""
        return f"    {tensor_names[self.out.id]} = torch.zeros({self.out.shape}{dtype_arg})"

    def flop(self) -> cp_model.LinearExpr:
        return 0

class ElementwiseOp(BasicOp):
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 2, "ElementwiseOp must have 2 inputs"
        self.in1, self.in2 = ins

        for i in range(MAX_DIM):
            eq = self.model.new_bool_var("eq")
            in1_eq_1 = self.model.new_bool_var("in1_eq_1")
            in2_eq_1 = self.model.new_bool_var("in2_eq_1")
            self.model.add(self.in1.shape[i] == self.in2.shape[i]).only_enforce_if(eq)
            self.model.add(self.in1.shape[i] != self.in2.shape[i]).only_enforce_if(~eq)
            self.model.add(self.in1.shape[i] == 1).only_enforce_if(in1_eq_1)
            self.model.add(self.in1.shape[i] != 1).only_enforce_if(~in1_eq_1)
            self.model.add(self.in2.shape[i] == 1).only_enforce_if(in2_eq_1)
            self.model.add(self.in2.shape[i] != 1).only_enforce_if(~in2_eq_1)
            self.model.add_bool_or([eq, in1_eq_1, in2_eq_1])
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(eq)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(in2_eq_1)
            self.model.add(self.out.shape[i] == self.in2.shape[i]).only_enforce_if(in1_eq_1)
        
        self.model.add_max_equality(self.out.num, [self.in1.num, self.in2.num])

    def render(self, tensor_names: Dict[int, str]) -> str:
        args = ", ".join(tensor_names[edge.id] for edge in self.ins)
        return f"    {tensor_names[self.out.id]} = {self.torch_func}({args})"

    def flop(self) -> cp_model.LinearExpr:
        return self.out.size

class ReduceOp(BasicOp):
    def __init__(self, model, ins: List[Edge], allow_list_dim: bool = True):
        super().__init__(model, ins)
        assert len(ins) == 1, "ReduceOp must have 1 input"
        self.in1 = ins[0]
        self.params["keepdim"] = model.new_bool_var(f"keepdim_{self.out.id}")
        self.model.add_hint(self.params["keepdim"], random.choice([True, False]))
        if allow_list_dim:
            self.num_reduce = random.randint(1, MAX_DIM)
        else:
            self.num_reduce = 1
        model.add(self.num_reduce <= self.in1.num)

        # Pool of dim variables; slot k is active iff k < num_reduce
        self.dims = []
        for k in range(self.num_reduce):
            self.params[f"dims_{k}"] = model.new_int_var(0, MAX_DIM - 1, f'dim_{self.out.id}_{k}')
            self.dims.append(self.params[f"dims_{k}"])
            model.add(self.params[f"dims_{k}"] < self.in1.num)
        
        # Each active reduced dim must have size > 1
        for k in range(self.num_reduce):
            for i in range(MAX_DIM):
                is_this_dim = model.new_bool_var(f'is_this_dim_{self.out.id}_{k}_{i}')
                model.add(MAX_DIM - self.in1.num + self.dims[k] == i).only_enforce_if(is_this_dim)
                model.add(MAX_DIM - self.in1.num + self.dims[k] != i).only_enforce_if(~is_this_dim)
                model.add(self.in1.shape[i] > 1).only_enforce_if(is_this_dim)

        out_keepdim    = Edge(model, self.out.dtype)
        out_no_keepdim = Edge(model, self.out.dtype)

        MultiShapeRemoveKeepDim(model, self.in1, out_keepdim, self.dims)
        MultiShapeRemove(model, self.in1, out_no_keepdim, self.dims)

        # Link to actual out based on keepdim flag
        for i in range(MAX_DIM):
            model.add(self.out.shape[i] == out_keepdim.shape[i]).only_enforce_if(self.params["keepdim"])
            model.add(self.out.shape[i] == out_no_keepdim.shape[i]).only_enforce_if(~self.params["keepdim"])

        model.add(self.out.num == out_keepdim.num).only_enforce_if(self.params["keepdim"])
        model.add(self.out.num == out_no_keepdim.num).only_enforce_if(~self.params["keepdim"])

    def render_kwargs(self) -> str:
        pieces: List[str] = []
        dims = [self.resolved_params[f'dims_{k}'] for k in range(self.num_reduce)]
        for i, d in enumerate(dims):
            if random.random() < 0.5: 
                dims[i] -= self.in1.num

        if len(dims) == 1:
            pieces.append(f"dim={dims[0]}")
        else:
            pieces.append(f"dim={dims}")
        if self.resolved_params.get("keepdim"):
            pieces.append("keepdim=True")
        return ", ".join(pieces)

    def render(self, tensor_names: Dict[int, str]) -> str:
        args = tensor_names[self.in1.id]
        line = f"    {tensor_names[self.out.id]} = {self.torch_func}({args}"
        kwargs = self.render_kwargs()
        if kwargs:
            line += f", {kwargs}"
        line += ")"
        return line

    def flop(self) -> cp_model.LinearExpr:
        return self.in1.size

class ReduceOpAllDim(BasicOp):
    """Reduces all dimensions to a scalar (no dim argument)."""
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "ReduceOpAllDim must have 1 input"
        self.in1 = ins[0]
        # scalar output
        self.model.add(self.out.num == 0)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return f"    {tensor_names[self.out.id]} = {self.torch_func}({tensor_names[self.in1.id]})"

    def flop(self) -> cp_model.LinearExpr:
        return self.in1.size
    
class UnaryOp(BasicOp):
    extra_args: Optional[str] = None
    flop_multiplier: int = 1

    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "UnaryOp requires a single input"
        self.in1 = ins[0]
        for i in range(MAX_DIM):
            self.model.add(self.out.shape[i] == self.in1.shape[i])
        self.model.add(self.out.num == self.in1.num)

    def render(self, tensor_names: Dict[int, str]) -> str:
        extras = f", {self.extra_args}" if self.extra_args else ""
        return (
            f"    {tensor_names[self.out.id]} = {self.torch_func}("
            f"{tensor_names[self.in1.id]}{extras})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return self.out.size * self.flop_multiplier

class Add(ElementwiseOp):
    torch_func = "torch.add"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)

class Mul(ElementwiseOp):
    torch_func = "torch.mul"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)

class Sub(ElementwiseOp):
    torch_func = "torch.sub"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
    
class Div(ElementwiseOp):
    torch_func = "torch.div"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.in2.id]} = torch.clamp({tensor_names[self.in2.id]}, min=1e-6)\n"
            f"    {tensor_names[self.out.id]} = torch.div("
            f"{tensor_names[self.in1.id]}, "
            f"{tensor_names[self.in2.id]})"
        )

class AddScalar(UnaryOp):
    torch_func = "torch.add"
    flop_multiplier = 1

    def render(self, tensor_names: Dict[int, str]) -> str:
        value = random.uniform(-5.0, 5.0)
        return (
            f"    {tensor_names[self.out.id]} = torch.add({tensor_names[self.in1.id]}, {value:.1f})"
        )

class MulScalar(UnaryOp):
    torch_func = "torch.mul"
    flop_multiplier = 1

    def render(self, tensor_names: Dict[int, str]) -> str:
        value = random.uniform(-5.0, 5.0)
        return (
            f"    {tensor_names[self.out.id]} = torch.mul({tensor_names[self.in1.id]}, {value:.1f})"
        )

class SubScalar(UnaryOp):
    torch_func = "torch.sub"
    flop_multiplier = 1

    def render(self, tensor_names: Dict[int, str]) -> str:
        value = random.uniform(-5.0, 5.0)
        return (
            f"    {tensor_names[self.out.id]} = torch.sub({tensor_names[self.in1.id]}, {value:.1f})"
        )

class DivScalar(UnaryOp):
    torch_func = "torch.div"
    flop_multiplier = 1

    def render(self, tensor_names: Dict[int, str]) -> str:
        value = random.uniform(1.0, 5.0)
        return (
            f"    {tensor_names[self.out.id]} = torch.div({tensor_names[self.in1.id]}, {value:.1f})"
        )

class Max(ReduceOp):
    torch_func = "torch.max"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, allow_list_dim = False)
    
    def render(self, tensor_names: Dict[int, str]) -> str:
        args = tensor_names[self.in1.id]
        line = f"    {tensor_names[self.out.id]}, _ = {self.torch_func}({args}"
        kwargs = self.render_kwargs()
        if kwargs:
            line += f", {kwargs}"
        line += ")"
        return line

class Min(ReduceOp):
    torch_func = "torch.min"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, allow_list_dim = False)
    
    def render(self, tensor_names: Dict[int, str]) -> str:
        args = tensor_names[self.in1.id]
        line = f"    {tensor_names[self.out.id]}, _ = {self.torch_func}({args}"
        kwargs = self.render_kwargs()
        if kwargs:
            line += f", {kwargs}"
        line += ")"
        return line

class Sum(ReduceOp):
    torch_func = "torch.sum"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
    
class Mean(ReduceOp):
    torch_func = "torch.mean"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
    
class ArgMax(ReduceOp):
    torch_func = "torch.argmax"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, allow_list_dim = False)
    
    def render(self, tensor_names: Dict[int, str]) -> str:
        line = super().render(tensor_names)
        line += '\n'
        line += f"    {tensor_names[self.out.id]} = {tensor_names[self.out.id]}.to(torch.float32)"
        return line
    
class ArgMin(ReduceOp):
    torch_func = "torch.argmin"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, allow_list_dim = False)
    
    def render(self, tensor_names: Dict[int, str]) -> str:
        line = super().render(tensor_names)
        line += '\n'
        line += f"    {tensor_names[self.out.id]} = {tensor_names[self.out.id]}.to(torch.float32)"
        return line

class SumAll(ReduceOpAllDim):
    torch_func = "torch.sum"

class MeanAll(ReduceOpAllDim):
    torch_func = "torch.mean"

class MaxAll(ReduceOpAllDim):
    torch_func = "torch.max"

class MinAll(ReduceOpAllDim):
    torch_func = "torch.min"
    
class Matmul(BasicOp):
    torch_func = "torch.matmul"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 2, "Matmul must have 2 inputs"
        self.in1, self.in2 = ins
    
        for i in range(MAX_DIM - 2):
            eq = self.model.new_bool_var("eq")
            in1_eq_1 = self.model.new_bool_var("in1_eq_1")
            in2_eq_1 = self.model.new_bool_var("in2_eq_1")
            self.model.add(self.in1.shape[i] == self.in2.shape[i]).only_enforce_if(eq)
            self.model.add(self.in1.shape[i] != self.in2.shape[i]).only_enforce_if(~eq)
            self.model.add(self.in1.shape[i] == 1).only_enforce_if(in1_eq_1)
            self.model.add(self.in1.shape[i] != 1).only_enforce_if(~in1_eq_1)
            self.model.add(self.in2.shape[i] == 1).only_enforce_if(in2_eq_1)
            self.model.add(self.in2.shape[i] != 1).only_enforce_if(~in2_eq_1)
            self.model.add_bool_or([eq, in1_eq_1, in2_eq_1])
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(eq)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(in2_eq_1)
            self.model.add(self.out.shape[i] == self.in2.shape[i]).only_enforce_if(in1_eq_1)
        
        self.model.add(self.in1.shape[-1] == self.in2.shape[-2])
        self.model.add(self.out.shape[-2] == self.in1.shape[-2])
        self.model.add(self.out.shape[-1] == self.in2.shape[-1])
        self.model.add(self.in1.num >= 2)
        self.model.add(self.in2.num >= 2)
        self.model.add_max_equality(self.out.num, [self.in1.num, self.in2.num])
        
        self.product = self.model.new_int_var(1, MAX_SIZE_PRODUCT, f'product_{self.out.id}')
        self.model.add_multiplication_equality(self.product, [self.out.size, self.in1.shape[-1]])
    
    def render(self, tensor_names: Dict[int, str]) -> str:
        args = ", ".join(tensor_names[edge.id] for edge in self.ins)
        return f"    {tensor_names[self.out.id]} = torch.matmul({args})"
    
    def flop(self) -> cp_model.LinearExpr:
        return 2 * self.product

class Transpose(BasicOp):
    torch_func = "torch.transpose"
    def __init__(self, model, ins: List[Edge]):
        warnings.warn(
            "Transpose is deprecated, use TransposeInt instead.",
            DeprecationWarning,
            stacklevel=2
        )
        super().__init__(model, ins)
        assert len(ins) == 1, "Transpose requires a single input"
        self.in1 = ins[0]
        self.model.add(self.in1.num >= 2)
        for i in range(MAX_DIM - 2):
            self.model.add(self.out.shape[i] == self.in1.shape[i])
        self.model.add(self.out.shape[-2] == self.in1.shape[-1])
        self.model.add(self.out.shape[-1] == self.in1.shape[-2])
        self.model.add(self.out.num == self.in1.num)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = torch.transpose("
            f"{tensor_names[self.in1.id]}, -2, -1)"
        )
    
    def flop(self) -> cp_model.LinearExpr:
        return 0

class UnaryOpWithDim(UnaryOp):
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        self.params["dim"] = model.new_int_var(0, MAX_DIM - 1, f'dim_{self.out.id}')
        self.model.add(self.params["dim"] < self.in1.num)
        # Constraint: input size on the selected dimension must be > 1
        # Map dim to the actual shape index: dim + MAX_DIM - self.in1.num
        for i in range(MAX_DIM):
            eqi = model.new_bool_var(f"eqi_{self.out.id}_{i}")
            self.model.add(self.params["dim"] + MAX_DIM - self.in1.num == i).only_enforce_if(eqi)
            self.model.add(self.params["dim"] + MAX_DIM - self.in1.num != i).only_enforce_if(~eqi)
            # If this is the selected dimension, ensure shape[i] > 1
            self.model.add(self.in1.shape[i] > 1).only_enforce_if(eqi)

    def render(self, tensor_names: Dict[int, str]) -> str:
        extras = f", {self.extra_args}" if self.extra_args else ""
        return (
            f"    {tensor_names[self.out.id]} = {self.torch_func}("
            f"{tensor_names[self.in1.id]}, dim={self.resolved_params['dim']}{extras})"
        )

class ReLU(UnaryOp):
    torch_func = "torch.relu"
    flop_multiplier = 1

class LeakyReLU(UnaryOp):
    torch_func = "torch.nn.functional.leaky_relu"
    flop_multiplier = 2

    def render(self, tensor_names: Dict[int, str]) -> str:
        if random.random() < 0.5:
            return (
                f"    {tensor_names[self.out.id]} = "
                f"torch.nn.functional.leaky_relu({tensor_names[self.in1.id]})"
            )
        else:
            negative_slope = random.uniform(0.01, 0.3)
            return (
                f"    {tensor_names[self.out.id]} = "
                f"torch.nn.functional.leaky_relu({tensor_names[self.in1.id]}, {negative_slope:.2f})"
            )

class Sigmoid(UnaryOp):
    torch_func = "torch.sigmoid"
    flop_multiplier = 4

class Tanh(UnaryOp):
    torch_func = "torch.tanh"
    flop_multiplier = 3  # tanh requires exp(2x) computation, typically ~3 FLOPs per element

class Softmax(UnaryOpWithDim):
    torch_func = "torch.softmax"
    flop_multiplier = 3
    
class LogSoftmax(UnaryOpWithDim):
    torch_func = "torch.log_softmax"
    flop_multiplier = 3
        
class Swish(UnaryOp):
    torch_func = "torch.nn.functional.silu"
    flop_multiplier = 5

class GELU(UnaryOp):
    torch_func = "torch.nn.functional.gelu"
    flop_multiplier = 8

class SELU(UnaryOp):
    torch_func = "torch.selu"
    flop_multiplier = 4

class Hardsigmoid(UnaryOp):
    torch_func = "torch.nn.functional.hardsigmoid"
    flop_multiplier = 3

class Softplus(UnaryOp):
    torch_func = "torch.nn.functional.softplus"
    flop_multiplier = 3

class Softsign(UnaryOp):
    torch_func = "torch.nn.functional.softsign"
    flop_multiplier = 3

class ELU(UnaryOp):
    torch_func = "torch.nn.functional.elu"
    extra_args = "1.0"
    flop_multiplier = 4

class HardTanh(UnaryOp):
    torch_func = "torch.nn.functional.hardtanh"
    extra_args = None
    flop_multiplier = 2

    def render(self, tensor_names: Dict[int, str]) -> str:
        if random.random() < 0.5:
            return (
                f"    {tensor_names[self.out.id]} = "
                f"torch.nn.functional.hardtanh({tensor_names[self.in1.id]})"
            )
        else:
            min_val = random.uniform(-6.0, 0.0)
            max_val = random.uniform(0.0, 6.0)
            return (
                f"    {tensor_names[self.out.id]} = "
                f"torch.nn.functional.hardtanh({tensor_names[self.in1.id]}, "
                f"{min_val}, {max_val})"
            )

class Clamp(UnaryOp):
    torch_func = "torch.clamp"
    flop_multiplier = 2

    def render(self, tensor_names: Dict[int, str]) -> str:
        min_val = random.uniform(-10.0, 0.0)
        max_val = random.uniform(0.0, 10.0)
        use_max = random.random() < 0.5

        if use_max:
            return (
                f"    {tensor_names[self.out.id]} = torch.clamp("
                f"{tensor_names[self.in1.id]}, {min_val:.1f}, {max_val:.1f})"
            )
        else:
            return (
                f"    {tensor_names[self.out.id]} = torch.clamp("
                f"{tensor_names[self.in1.id]}, {min_val:.1f})"
            )

class BatchNorm(BasicOp):
    torch_func = "torch.nn.functional.batch_norm"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 5, "BatchNorm requires input, weight, bias, running_mean, running_var"
        self.in1 = ins[0]
        self.weight = ins[1]
        self.bias = ins[2]
        self.running_mean = ins[3]
        self.running_var = ins[4]
        self.model.add(self.in1.num >= 2)

        # weight, bias, running_mean, running_var are all 1D tensors of size num_channels
        # channel dim is at absolute index MAX_DIM - in1.num + 1
        for aux in [self.weight, self.bias, self.running_mean, self.running_var]:
            self.model.add(aux.num == 1)

        for i in range(MAX_DIM):
            eqc = self.model.new_bool_var(f"eqc_{self.out.id}_{i}")
            self.model.add(MAX_DIM - self.in1.num + 1 == i).only_enforce_if(eqc)
            self.model.add(MAX_DIM - self.in1.num + 1 != i).only_enforce_if(~eqc)
            self.model.add(self.out.size > self.in1.shape[i]).only_enforce_if(eqc)
            self.model.add(self.out.shape[i] == self.in1.shape[i])
            # all aux tensors match the channel dim size
            for aux in [self.weight, self.bias, self.running_mean, self.running_var]:
                self.model.add(aux.shape[-1] == self.in1.shape[i]).only_enforce_if(eqc)

        self.model.add(self.out.num == self.in1.num)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = torch.nn.functional.batch_norm("
            f"{tensor_names[self.in1.id]}, "
            f"{tensor_names[self.running_mean.id]}, "
            f"{tensor_names[self.running_var.id]}, "
            f"{tensor_names[self.weight.id]}, "
            f"{tensor_names[self.bias.id]}, "
            f"training=True, momentum=0.1, eps=1e-5)"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 7 * self.out.size

class LayerNorm(BasicOp):
    torch_func = "torch.nn.functional.layer_norm"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 3, "LayerNorm requires input, weight, and bias"
        self.in1 = ins[0]
        self.weight = ins[1]
        self.bias = ins[2]
        self.params["normalized_dims"] = model.new_int_var(1, MAX_DIM, f'normalized_dims_{self.out.id}')
        self.model.add(self.in1.num >= self.params["normalized_dims"])

        # weight and bias have the same shape as the normalized dims
        # i.e. they are 1D..MAX_DIM tensors matching the last normalized_dims of in1
        self.model.add(self.weight.num == self.params["normalized_dims"])
        self.model.add(self.bias.num == self.params["normalized_dims"])

        for i in range(MAX_DIM):
            self.model.add(self.out.shape[i] == self.in1.shape[i])

            # weight/bias shape matches the last normalized_dims of in1
            # absolute index i in weight/bias corresponds to absolute index i in in1
            # when i >= MAX_DIM - normalized_dims  (i.e. in the normalized suffix)
            is_normalized = model.new_bool_var(f'is_normalized_{self.out.id}_{i}')
            self.model.add(
                self.params["normalized_dims"] > MAX_DIM - 1 - i
            ).only_enforce_if(is_normalized)
            self.model.add(
                self.params["normalized_dims"] <= MAX_DIM - 1 - i
            ).only_enforce_if(~is_normalized)
            self.model.add(self.weight.shape[i] == self.in1.shape[i]).only_enforce_if(is_normalized)
            self.model.add(self.bias.shape[i] == self.in1.shape[i]).only_enforce_if(is_normalized)

        self.model.add(self.out.num == self.in1.num)
        self.params["normalized_dims"] = self.params["normalized_dims"]  # already registered

    def render(self, tensor_names: Dict[int, str]) -> str:
        nd = self.resolved_params["normalized_dims"]
        feature = self.in1.shape[-nd:]
        feature_str = ", ".join(str(f) for f in feature)
        return (
            f"    {tensor_names[self.out.id]} = torch.nn.functional.layer_norm("
            f"{tensor_names[self.in1.id]}, ({feature_str},), "
            f"{tensor_names[self.weight.id]}, "
            f"{tensor_names[self.bias.id]})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 7 * self.out.size

class GroupNorm(BasicOp):
    torch_func = "torch.nn.functional.group_norm"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 3, "GroupNorm requires input, weight, and bias"
        self.in1, self.weight, self.bias = ins
        self.model.add(self.in1.num >= 2)
        self.params["num_groups"] = model.new_int_var(4, 512, f'num_groups_{self.out.id}')
        # weight and bias are 1D tensors of size num_channels
        self.model.add(self.weight.num == 1)
        self.model.add(self.bias.num == 1)
        # The channel dimension is at index MAX_DIM - self.in1.num + 1
        channels_per_group = model.new_int_var(1, MAX_SIZE, f'channels_per_group_{self.out.id}')
        for i in range(MAX_DIM):
            is_channel_dim = model.new_bool_var(f"is_channel_dim_{self.out.id}_{i}")
            self.model.add(MAX_DIM - self.in1.num + 1 == i).only_enforce_if(is_channel_dim)
            self.model.add(MAX_DIM - self.in1.num + 1 != i).only_enforce_if(~is_channel_dim)
            channels_times_groups = model.new_int_var(1, MAX_SIZE_PRODUCT, f'channels_times_groups_{self.out.id}_{i}')
            self.model.add_multiplication_equality(channels_times_groups, [channels_per_group, self.params["num_groups"]])
            self.model.add(self.in1.shape[i] == channels_times_groups).only_enforce_if(is_channel_dim)
            # weight and bias sizes match the channel dim
            self.model.add(self.weight.shape[-1] == self.in1.shape[i]).only_enforce_if(is_channel_dim)
            self.model.add(self.bias.shape[-1] == self.in1.shape[i]).only_enforce_if(is_channel_dim)
            self.model.add(self.out.shape[i] == self.in1.shape[i])
        self.model.add(self.out.num == self.in1.num)

    def render(self, tensor_names: Dict[int, str]) -> str:
        num_groups = self.resolved_params["num_groups"]
        return (
            f"    {tensor_names[self.out.id]} = torch.nn.functional.group_norm("
            f"{tensor_names[self.in1.id]}, {num_groups}, "
            f"{tensor_names[self.weight.id]}, "
            f"{tensor_names[self.bias.id]})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 7 * self.out.size

class InstanceNorm(BasicOp):
    torch_func = "torch.nn.functional.instance_norm"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "InstanceNorm requires one input"
        self.in1 = ins[0]
        self.model.add(self.in1.num >= 3)

        prod = model.new_constant(1)
        for i in range(MAX_DIM):
            self.model.add(self.out.shape[i] == self.in1.shape[i])
            in_spatial_index = self.model.new_bool_var("in_spatial_index")
            self.model.add(i >= MAX_DIM - self.in1.num + 2).only_enforce_if(in_spatial_index)
            self.model.add(i < MAX_DIM - self.in1.num + 2).only_enforce_if(~in_spatial_index)
            
            next_prod = model.new_int_var(1, MAX_SIZE_PRODUCT, f'next_prod_{self.out.id}_{i}')
            new_prod = model.new_int_var(1, MAX_SIZE_PRODUCT, f'new_prod_{self.out.id}_{i}')
            self.model.add_multiplication_equality(new_prod, [prod, self.in1.shape[i]])
            
            self.model.add(next_prod == new_prod).only_enforce_if(in_spatial_index)
            self.model.add(next_prod == prod).only_enforce_if(~in_spatial_index)
            prod = next_prod

        self.model.add(self.out.num == self.in1.num)
        self.model.add(prod > 1)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = torch.nn.functional.instance_norm("
            f"{tensor_names[self.in1.id]}, eps=1e-5)"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 7 * self.out.size

class AvgPoolNd(BasicOp):
    def __init__(self, model, ins: List[Edge], nd: Optional[int] = None):
        super().__init__(model, ins)
        assert len(ins) == 1, "Pool requires one input"
        self.in1 = ins[0]
        self.params["spatial_dims"] = model.new_int_var(1, 3, f'spatial_dims_{self.out.id}')
        if nd is not None:
            self.model.add(self.params["spatial_dims"] == nd)
        self.model.add(self.in1.num >= self.params["spatial_dims"] + 1)
        self.model.add(self.in1.num <= self.params["spatial_dims"] + 2)
        self.model.add(self.out.num == self.in1.num)
        self.params["kernel_size"] = model.new_int_var(MIN_KERNEL_SIZE, MAX_KERNEL_SIZE, f'kernel_size_{self.out.id}')
        self.params["stride"] = model.new_int_var(1, MAX_KERNEL_SIZE, f'stride_{self.out.id}')
        self.params["padding"] = model.new_int_var(0, MAX_KERNEL_SIZE, f'padding_{self.out.id}')
        self.model.add(self.params["stride"] <= self.params["kernel_size"])
        self.model.add(2 * self.params["padding"] <= self.params["kernel_size"])

        for i in range(MAX_DIM):
            lt = self.model.new_bool_var("lt")
            self.model.add(i < MAX_DIM - self.params["spatial_dims"]).only_enforce_if(lt)
            self.model.add(i >= MAX_DIM - self.params["spatial_dims"]).only_enforce_if(~lt)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(lt)
            '''
                d_out = (d_in - kernel_size + 2 * padding) // stride + 1
            '''
            numerator = model.new_int_var(0, 2 * MAX_SIZE, f'numerator_{self.out.id}_{i}')
            div = model.new_int_var(0, MAX_SIZE, f'div_{self.out.id}_{i}')
            
            # Need this in avgpool, but not in maxpool. 
            # Otherwise, it will raise RuntimeError: input image (T: 5 H: 5 W: 5) smaller than kernel size (kT: 7 kH: 7 kW: 7) even if padding is 1.
            self.model.add(self.in1.shape[i] >= self.params["kernel_size"]).only_enforce_if(~lt)
            
            self.model.add(numerator == self.in1.shape[i] - self.params["kernel_size"] + 2 * self.params["padding"]).only_enforce_if(~lt)
            self.model.add_division_equality(div, numerator, self.params["stride"])
            self.model.add(self.out.shape[i] == div + 1).only_enforce_if(~lt)

        # Compute kernel_volume = kernel_size^spatial_dims
        # Since spatial_dims can be 1, 2, or 3, we use conditional logic
        kernel_squared = model.new_int_var(1, MAX_KERNEL_SIZE ** 2, f'kernel_squared_{self.out.id}')
        self.model.add_multiplication_equality(kernel_squared, [self.params["kernel_size"], self.params["kernel_size"]])
        
        kernel_cubed = model.new_int_var(1, MAX_KERNEL_SIZE ** 3, f'kernel_cubed_{self.out.id}')
        self.model.add_multiplication_equality(kernel_cubed, [kernel_squared, self.params["kernel_size"]])
        
        self.kernel_volume = model.new_int_var(1, MAX_KERNEL_SIZE ** 3, f'kernel_volume_{self.out.id}')
        
        is_dim1 = model.new_bool_var(f'is_dim1_{self.out.id}')
        is_dim2 = model.new_bool_var(f'is_dim2_{self.out.id}')
        is_dim3 = model.new_bool_var(f'is_dim3_{self.out.id}')
        
        self.model.add(self.params["spatial_dims"] == 1).only_enforce_if(is_dim1)
        self.model.add(self.params["spatial_dims"] != 1).only_enforce_if(~is_dim1)
        self.model.add(self.params["spatial_dims"] == 2).only_enforce_if(is_dim2)
        self.model.add(self.params["spatial_dims"] != 2).only_enforce_if(~is_dim2)
        self.model.add(self.params["spatial_dims"] == 3).only_enforce_if(is_dim3)
        self.model.add(self.params["spatial_dims"] != 3).only_enforce_if(~is_dim3)
        
        self.model.add(self.kernel_volume == self.params["kernel_size"]).only_enforce_if(is_dim1)
        self.model.add(self.kernel_volume == kernel_squared).only_enforce_if(is_dim2)
        self.model.add(self.kernel_volume == kernel_cubed).only_enforce_if(is_dim3)
        
        # Compute kernel_volume * output_size for FLOPS
        self.kernel_volume_times_output = model.new_int_var(1, MAX_SIZE_PRODUCT, f'kernel_vol_times_out_{self.out.id}')
        self.model.add_multiplication_equality(self.kernel_volume_times_output, [self.out.size, self.kernel_volume])

    def render(self, tensor_names: Dict[int, str]) -> str:
        kernel_arg = str(self.resolved_params["kernel_size"])
        stride_arg = str(self.resolved_params["stride"])
        padding_arg = str(self.resolved_params["padding"])
        return (
            f"    {tensor_names[self.out.id]} = "
            f"torch.nn.functional.avg_pool{self.resolved_params['spatial_dims']}d("
            f"{tensor_names[self.in1.id]}, kernel_size={kernel_arg}, stride={stride_arg}, padding={padding_arg})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return self.kernel_volume_times_output

class AvgPool1d(AvgPoolNd):
    torch_func = "torch.nn.functional.avg_pool1d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 1)

class AvgPool2d(AvgPoolNd):
    torch_func = "torch.nn.functional.avg_pool2d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 2)

class AvgPool3d(AvgPoolNd):
    torch_func = "torch.nn.functional.avg_pool3d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 3)

class MaxPoolNd(BasicOp):
    def __init__(self, model, ins: List[Edge], nd: Optional[int] = None):
        super().__init__(model, ins)
        assert len(ins) == 1, "Pool requires one input"
        self.in1 = ins[0]
        self.params["spatial_dims"] = model.new_int_var(1, 3, f'spatial_dims_{self.out.id}')
        if nd is not None:
            self.model.add(self.params["spatial_dims"] == nd)
        self.model.add(self.in1.num >= self.params["spatial_dims"] + 1)
        self.model.add(self.in1.num <= self.params["spatial_dims"] + 2)
        self.model.add(self.out.num == self.in1.num)
        self.params["kernel_size"] = model.new_int_var(MIN_KERNEL_SIZE, MAX_KERNEL_SIZE, f'kernel_size_{self.out.id}')
        self.params["stride"] = model.new_int_var(1, MAX_KERNEL_SIZE, f'stride_{self.out.id}')
        self.params["padding"] = model.new_int_var(0, MAX_KERNEL_SIZE, f'padding_{self.out.id}')
        self.params["dilation"] = model.new_int_var(1, MAX_KERNEL_SIZE, f'dilation_{self.out.id}')
        self.model.add(self.params["stride"] <= self.params["kernel_size"])
        self.model.add(2 * self.params["padding"] <= self.params["kernel_size"])

        for i in range(MAX_DIM):
            lt = self.model.new_bool_var("lt")
            self.model.add(i < MAX_DIM - self.params["spatial_dims"]).only_enforce_if(lt)
            self.model.add(i >= MAX_DIM - self.params["spatial_dims"]).only_enforce_if(~lt)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(lt)
            '''
                d_out = floor((d_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1
            '''
            # Compute dilation * (kernel_size - 1)
            kernel_minus_one = model.new_int_var(0, MAX_KERNEL_SIZE - 1, f'kernel_minus_one_{self.out.id}_{i}')
            self.model.add(kernel_minus_one == self.params["kernel_size"] - 1)
            dilation_times_kernel_minus_one = model.new_int_var(0, MAX_KERNEL_SIZE * (MAX_KERNEL_SIZE - 1), f'dilation_times_kernel_minus_one_{self.out.id}_{i}')
            self.model.add_multiplication_equality(dilation_times_kernel_minus_one, [self.params["dilation"], kernel_minus_one])
            
            # Compute d_in + 2 * padding - dilation * (kernel_size - 1) - 1
            numerator = model.new_int_var(0, 2 * MAX_SIZE, f'numerator_{self.out.id}_{i}')
            self.model.add(numerator == self.in1.shape[i] + 2 * self.params["padding"] - dilation_times_kernel_minus_one - 1).only_enforce_if(~lt)
            div = model.new_int_var(0, MAX_SIZE, f'div_{self.out.id}_{i}')
            self.model.add_division_equality(div, numerator, self.params["stride"])
            self.model.add(self.out.shape[i] == div + 1).only_enforce_if(~lt)

        # Compute kernel_volume = kernel_size^spatial_dims
        # Since spatial_dims can be 1, 2, or 3, we use conditional logic
        kernel_squared = model.new_int_var(1, MAX_KERNEL_SIZE ** 2, f'kernel_squared_{self.out.id}')
        self.model.add_multiplication_equality(kernel_squared, [self.params["kernel_size"], self.params["kernel_size"]])
        
        kernel_cubed = model.new_int_var(1, MAX_KERNEL_SIZE ** 3, f'kernel_cubed_{self.out.id}')
        self.model.add_multiplication_equality(kernel_cubed, [kernel_squared, self.params["kernel_size"]])
        
        self.kernel_volume = model.new_int_var(1, MAX_KERNEL_SIZE ** 3, f'kernel_volume_{self.out.id}')
        
        is_dim1 = model.new_bool_var(f'is_dim1_{self.out.id}')
        is_dim2 = model.new_bool_var(f'is_dim2_{self.out.id}')
        is_dim3 = model.new_bool_var(f'is_dim3_{self.out.id}')
        
        self.model.add(self.params["spatial_dims"] == 1).only_enforce_if(is_dim1)
        self.model.add(self.params["spatial_dims"] != 1).only_enforce_if(~is_dim1)
        self.model.add(self.params["spatial_dims"] == 2).only_enforce_if(is_dim2)
        self.model.add(self.params["spatial_dims"] != 2).only_enforce_if(~is_dim2)
        self.model.add(self.params["spatial_dims"] == 3).only_enforce_if(is_dim3)
        self.model.add(self.params["spatial_dims"] != 3).only_enforce_if(~is_dim3)
        
        self.model.add(self.kernel_volume == self.params["kernel_size"]).only_enforce_if(is_dim1)
        self.model.add(self.kernel_volume == kernel_squared).only_enforce_if(is_dim2)
        self.model.add(self.kernel_volume == kernel_cubed).only_enforce_if(is_dim3)
        
        # Compute kernel_volume * output_size for FLOPS
        self.kernel_volume_times_output = model.new_int_var(1, MAX_SIZE_PRODUCT, f'kernel_vol_times_out_{self.out.id}')
        self.model.add_multiplication_equality(self.kernel_volume_times_output, [self.out.size, self.kernel_volume])

    def render(self, tensor_names: Dict[int, str]) -> str:
        kernel_arg = str(self.resolved_params["kernel_size"])
        stride_arg = str(self.resolved_params["stride"])
        padding_arg = str(self.resolved_params["padding"])
        dilation_arg = str(self.resolved_params["dilation"])
        return (
            f"    {tensor_names[self.out.id]} = "
            f"torch.nn.functional.max_pool{self.resolved_params['spatial_dims']}d("
            f"{tensor_names[self.in1.id]}, kernel_size={kernel_arg}, stride={stride_arg}, padding={padding_arg}, dilation={dilation_arg})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return self.kernel_volume_times_output

class MaxPool1d(MaxPoolNd):
    torch_func = "torch.nn.functional.max_pool1d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 1)

class MaxPool2d(MaxPoolNd):
    torch_func = "torch.nn.functional.max_pool2d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 2)

class MaxPool3d(MaxPoolNd):
    torch_func = "torch.nn.functional.max_pool3d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 3)

class ConvNd(BasicOp):
    def __init__(self, model, ins: List[Edge], nd: Optional[int] = None):
        super().__init__(model, ins)
        assert len(ins) in [2, 3], "Conv requires input, weight, and optional bias"
        self.in1 = ins[0]
        self.weight = ins[1]
        self.has_bias = len(ins) == 3
        self.params["spatial_dims"] = model.new_int_var(1, 3, f'spatial_dims_{self.out.id}')
        if nd is not None:
            self.model.add(self.params["spatial_dims"] == nd)
        self.params["out_channels"] = model.new_int_var(1, MAX_SIZE, f'out_ch_{self.out.id}')
        self.params["stride"] = model.new_int_var(1, MAX_KERNEL_SIZE, f'stride_{self.out.id}')
        self.params["padding"] = model.new_int_var(0, MAX_KERNEL_SIZE, f'padding_{self.out.id}')
        self.params["dilation"] = model.new_int_var(1, MAX_KERNEL_SIZE, f'dilation_{self.out.id}')
        self.params["groups"] = model.new_int_var(1, 32, f'groups_{self.out.id}')
        self.model.add(self.in1.num == self.params["spatial_dims"] + 2)
        self.model.add(self.out.num == self.params["spatial_dims"] + 2)
        self.model.add(self.weight.num == self.params["spatial_dims"] + 2)

        # bias: 1D tensor of size out_channels
        if self.has_bias:
            self.bias = ins[2]
            self.model.add(self.bias.num == 1)
            self.model.add(self.bias.shape[-1] == self.params["out_channels"])

        # Constraints for stride and padding
        self.model.add(2 * self.params["padding"] <= MAX_KERNEL_SIZE)
        
        # Constraints for groups
        in_channels_per_group = model.new_int_var(1, MAX_SIZE, f'in_channels_per_group_{self.out.id}')
        out_channels_per_group = model.new_int_var(1, MAX_SIZE, f'out_channels_per_group_{self.out.id}')
        in_channels_times_groups = model.new_int_var(MIN_IN_CHANNELS, MAX_SIZE_PRODUCT, f'in_channels_times_groups_{self.out.id}')
        out_channels_times_groups = model.new_int_var(1, MAX_SIZE_PRODUCT, f'out_channels_times_groups_{self.out.id}')
        self.model.add_multiplication_equality(in_channels_times_groups, [in_channels_per_group, self.params["groups"]])
        self.model.add_multiplication_equality(out_channels_times_groups, [out_channels_per_group, self.params["groups"]])
        # Ensure out_channels is divisible by groups
        self.model.add(self.params["out_channels"] == out_channels_times_groups)
        # Ensure in_channels is at least MIN_IN_CHANNELS so the model learns non-trivial kernels
        self.model.add(in_channels_times_groups >= MIN_IN_CHANNELS)

        for i in range(MAX_DIM):
            is_channel_dim = model.new_bool_var(f"is_channel_dim_{self.out.id}_{i}")
            self.model.add(MAX_DIM - self.in1.num + 1 == i).only_enforce_if(is_channel_dim)
            self.model.add(MAX_DIM - self.in1.num + 1 != i).only_enforce_if(~is_channel_dim)
            # For the channel dimension, ensure in_channels is divisible by groups
            self.model.add(self.in1.shape[i] == in_channels_times_groups).only_enforce_if(is_channel_dim)

        prod = self.out.size

        for i in range(MAX_DIM):
            is_batch_index = self.model.new_bool_var("is_batch_index")
            is_channel_index = self.model.new_bool_var("is_channel_index")
            self.model.add(i == MAX_DIM - self.params["spatial_dims"] - 2).only_enforce_if(is_batch_index)
            self.model.add(i != MAX_DIM - self.params["spatial_dims"] - 2).only_enforce_if(~is_batch_index)
            self.model.add(i == MAX_DIM - self.params["spatial_dims"] - 1).only_enforce_if(is_channel_index)
            self.model.add(i != MAX_DIM - self.params["spatial_dims"] - 1).only_enforce_if(~is_channel_index)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(is_batch_index)
            self.model.add(self.out.shape[i] == self.params["out_channels"]).only_enforce_if(is_channel_index)
            in_spatial_index = self.model.new_bool_var("in_spatial_index")
            kernel = model.new_int_var(MIN_KERNEL_SIZE, MAX_KERNEL_SIZE, f'kernel_{self.out.id}_{i}')
            self.model.add(i >= MAX_DIM - self.params["spatial_dims"]).only_enforce_if(in_spatial_index)
            self.model.add(i < MAX_DIM - self.params["spatial_dims"]).only_enforce_if(~in_spatial_index)
            self.model.add(self.in1.shape[i] >= kernel).only_enforce_if(in_spatial_index)

            # Update output shape calculation with stride, padding, and dilation
            # d_out = floor((d_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1
            # Compute dilation * (kernel_size - 1)
            kernel_minus_one = model.new_int_var(0, MAX_KERNEL_SIZE - 1, f'kernel_minus_one_{self.out.id}_{i}')
            self.model.add(kernel_minus_one == kernel - 1)
            dilation_times_kernel_minus_one = model.new_int_var(0, MAX_KERNEL_SIZE * (MAX_KERNEL_SIZE - 1), f'dilation_times_kernel_minus_one_{self.out.id}_{i}')
            self.model.add_multiplication_equality(dilation_times_kernel_minus_one, [self.params["dilation"], kernel_minus_one])

            # Compute d_in + 2 * padding - dilation * (kernel_size - 1) - 1
            numerator = model.new_int_var(0, 2 * MAX_SIZE, f'numerator_{self.out.id}_{i}')
            self.model.add(numerator == self.in1.shape[i] + 2 * self.params["padding"] - dilation_times_kernel_minus_one - 1)
            div = model.new_int_var(0, MAX_SIZE, f'div_{self.out.id}_{i}')
            self.model.add_division_equality(div, numerator, self.params["stride"])
            self.model.add(self.out.shape[i] == div + 1).only_enforce_if(in_spatial_index)

            self.params[f'kernel_{i}'] = kernel
            self.model.add(self.weight.shape[i] == kernel).only_enforce_if(in_spatial_index)
            self.model.add(self.weight.shape[i] == in_channels_per_group).only_enforce_if(is_channel_index)
            self.model.add(self.weight.shape[i] == self.params["out_channels"]).only_enforce_if(is_batch_index)

            next_prod = model.new_int_var(1, MAX_SIZE_PRODUCT, f'next_prod_{self.out.id}_{i}')
            new_prod = model.new_int_var(1, MAX_SIZE_PRODUCT, f'new_prod_{self.out.id}_{i}')
            new_prod_channel = model.new_int_var(1, MAX_SIZE_PRODUCT, f'new_prod_channel_{self.out.id}_{i}')
            self.model.add_multiplication_equality(new_prod, [prod, kernel])
            self.model.add_multiplication_equality(new_prod_channel, [prod, in_channels_per_group])
            '''
            if is_channel_index:
                next_prod = new_prod_channel
            elif in_spatial_index:
                next_prod = new_prod
            else:
                next_prod = prod
            
            is_channel_index => next_prod = new_prod_channel
            in_spatial_index => next_prod = new_prod
            ~in_spatial_index and ~is_channel_index => next_prod = prod
            '''

            self.model.add(next_prod == new_prod).only_enforce_if(in_spatial_index)
            self.model.add(next_prod == new_prod_channel).only_enforce_if(is_channel_index)
            q = self.model.new_bool_var("q")
            self.model.add_bool_or([in_spatial_index, is_channel_index, q])
            self.model.add(next_prod == prod).only_enforce_if(q)
            prod = next_prod

        self.conv_base = prod

    def render(self, tensor_names: Dict[int, str]) -> str:
        stride_arg   = str(self.resolved_params["stride"])
        padding_arg  = str(self.resolved_params["padding"])
        dilation_arg = str(self.resolved_params["dilation"])
        groups_arg   = str(self.resolved_params["groups"])
        bias_arg = tensor_names[self.bias.id] if self.has_bias else None
        return (
            f"    {tensor_names[self.out.id]} = torch.nn.functional.conv{self.resolved_params['spatial_dims']}d("
            f"{tensor_names[self.in1.id]}, {tensor_names[self.weight.id]}, "
            f"{bias_arg}, "
            f"stride={stride_arg}, padding={padding_arg}, dilation={dilation_arg}, groups={groups_arg})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 2 * self.conv_base

class Conv1d(ConvNd):
    torch_func = "torch.nn.functional.conv1d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 1)

class Conv2d(ConvNd):
    torch_func = "torch.nn.functional.conv2d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 2)

class Conv3d(ConvNd):
    torch_func = "torch.nn.functional.conv3d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 3)

class ConvTransposeNd(BasicOp):
    def __init__(self, model, ins: List[Edge], nd: Optional[int] = None):
        super().__init__(model, ins)
        assert len(ins) in [2, 3], "ConvTranspose requires one input, one weight, and one optional bias"
        self.in1 = ins[0]
        self.weight = ins[1]
        self.has_bias = len(ins) == 3
        self.params["spatial_dims"] = model.new_int_var(1, 3, f'spatial_dims_{self.out.id}')
        if nd is not None:
            self.model.add(self.params["spatial_dims"] == nd)
        self.params["out_channels"] = model.new_int_var(1, MAX_SIZE, f'out_ch_{self.out.id}')
        self.params["stride"] = model.new_int_var(1, MAX_KERNEL_SIZE, f'stride_{self.out.id}')
        self.params["padding"] = model.new_int_var(0, MAX_KERNEL_SIZE, f'padding_{self.out.id}')
        self.params["output_padding"] = model.new_int_var(0, MAX_KERNEL_SIZE - 1, f'output_padding_{self.out.id}')
        self.params["dilation"] = model.new_int_var(1, MAX_KERNEL_SIZE, f'dilation_{self.out.id}')
        self.params["groups"] = model.new_int_var(1, 32, f'groups_{self.out.id}')
        self.model.add(self.in1.num == self.params["spatial_dims"] + 2)
        self.model.add(self.out.num == self.params["spatial_dims"] + 2)
        self.model.add(self.weight.num == self.params["spatial_dims"] + 2)
        # Constraints for stride and padding
        self.model.add(2 * self.params["padding"] <= MAX_KERNEL_SIZE)
        # Constraint: output_padding must be < stride
        self.model.add(self.params["output_padding"] < self.params["stride"])

        # bias: 1D tensor of size out_channels
        if self.has_bias:
            self.bias = ins[2]
            self.model.add(self.bias.num == 1)
            self.model.add(self.bias.shape[-1] == self.params["out_channels"])

        in_channels_per_group = model.new_int_var(1, MAX_SIZE, f'in_channels_per_group_{self.out.id}')
        out_channels_per_group = model.new_int_var(1, MAX_SIZE, f'out_channels_per_group_{self.out.id}')
        in_channels_times_groups = model.new_int_var(MIN_IN_CHANNELS, MAX_SIZE_PRODUCT, f'in_channels_times_groups_{self.out.id}')
        out_channels_times_groups = model.new_int_var(1, MAX_SIZE_PRODUCT, f'out_channels_times_groups_{self.out.id}')
        self.model.add_multiplication_equality(in_channels_times_groups, [in_channels_per_group, self.params["groups"]])
        self.model.add_multiplication_equality(out_channels_times_groups, [out_channels_per_group, self.params["groups"]])
        # Ensure out_channels is divisible by groups
        self.model.add(self.params["out_channels"] == out_channels_times_groups)
        # Ensure in_channels is at least MIN_IN_CHANNELS so the model learns non-trivial kernels
        self.model.add(in_channels_times_groups >= MIN_IN_CHANNELS)

        for i in range(MAX_DIM):
            is_channel_dim = model.new_bool_var(f"is_channel_dim_{self.out.id}_{i}")
            self.model.add(MAX_DIM - self.in1.num + 1 == i).only_enforce_if(is_channel_dim)
            self.model.add(MAX_DIM - self.in1.num + 1 != i).only_enforce_if(~is_channel_dim)
            # For the channel dimension, ensure in_channels is divisible by groups
            self.model.add(self.in1.shape[i] == in_channels_times_groups).only_enforce_if(is_channel_dim)

        prod = self.out.size

        for i in range(MAX_DIM):
            is_batch_index = self.model.new_bool_var("is_batch_index")
            is_channel_index = self.model.new_bool_var("is_channel_index")
            self.model.add(i == MAX_DIM - self.params["spatial_dims"] - 2).only_enforce_if(is_batch_index)
            self.model.add(i != MAX_DIM - self.params["spatial_dims"] - 2).only_enforce_if(~is_batch_index)
            self.model.add(i == MAX_DIM - self.params["spatial_dims"] - 1).only_enforce_if(is_channel_index)
            self.model.add(i != MAX_DIM - self.params["spatial_dims"] - 1).only_enforce_if(~is_channel_index)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(is_batch_index)
            self.model.add(self.out.shape[i] == self.params["out_channels"]).only_enforce_if(is_channel_index)
            in_spatial_index = self.model.new_bool_var("in_spatial_index")
            kernel = model.new_int_var(MIN_KERNEL_SIZE, MAX_KERNEL_SIZE, f'kernel_{self.out.id}_{i}')
            self.model.add(i >= MAX_DIM - self.params["spatial_dims"]).only_enforce_if(in_spatial_index)
            self.model.add(i < MAX_DIM - self.params["spatial_dims"]).only_enforce_if(~in_spatial_index)
            
            # Update output shape calculation for transposed convolution
            # d_out = (d_in - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + output_padding + 1
            # Compute (d_in - 1) * stride
            input_minus_one = model.new_int_var(0, MAX_SIZE - 1, f'input_minus_one_{self.out.id}_{i}')
            self.model.add(input_minus_one == self.in1.shape[i] - 1)
            input_minus_one_times_stride = model.new_int_var(0, MAX_SIZE * MAX_KERNEL_SIZE, f'input_minus_one_times_stride_{self.out.id}_{i}')
            self.model.add_multiplication_equality(input_minus_one_times_stride, [input_minus_one, self.params["stride"]])
            
            # Compute dilation * (kernel_size - 1)
            kernel_minus_one = model.new_int_var(0, MAX_KERNEL_SIZE - 1, f'kernel_minus_one_{self.out.id}_{i}')
            self.model.add(kernel_minus_one == kernel - 1)
            dilation_times_kernel_minus_one = model.new_int_var(0, MAX_KERNEL_SIZE * (MAX_KERNEL_SIZE - 1), f'dilation_times_kernel_minus_one_{self.out.id}_{i}')
            self.model.add_multiplication_equality(dilation_times_kernel_minus_one, [self.params["dilation"], kernel_minus_one])
            
            # Compute (d_in - 1) * stride - 2 * padding + dilation * (kernel_size - 1) + output_padding + 1
            output_size = model.new_int_var(1, MAX_SIZE, f'output_size_{self.out.id}_{i}')
            self.model.add(output_size == input_minus_one_times_stride - 2 * self.params["padding"] + dilation_times_kernel_minus_one + self.params["output_padding"] + 1)
            self.model.add(self.out.shape[i] == output_size).only_enforce_if(in_spatial_index)
            
            self.params[f'kernel_{i}'] = kernel
            self.model.add(self.weight.shape[i] == kernel).only_enforce_if(in_spatial_index)
            self.model.add(self.weight.shape[i] == out_channels_per_group).only_enforce_if(is_channel_index)
            self.model.add(self.weight.shape[i] == in_channels_times_groups).only_enforce_if(is_batch_index)

            next_prod = model.new_int_var(1, MAX_SIZE_PRODUCT, f'next_prod_{self.out.id}_{i}')
            new_prod = model.new_int_var(1, MAX_SIZE_PRODUCT, f'new_prod_{self.out.id}_{i}')
            new_prod_channel = model.new_int_var(1, MAX_SIZE_PRODUCT, f'new_prod_channel_{self.out.id}_{i}')
            self.model.add_multiplication_equality(new_prod, [prod, kernel])
            self.model.add_multiplication_equality(new_prod_channel, [prod, in_channels_per_group])
            
            self.model.add(next_prod == new_prod).only_enforce_if(in_spatial_index)
            self.model.add(next_prod == new_prod_channel).only_enforce_if(is_channel_index)
            q = self.model.new_bool_var("q")
            self.model.add_bool_or([in_spatial_index, is_channel_index, q])
            self.model.add(next_prod == prod).only_enforce_if(q)
            prod = next_prod

        self.conv_base = prod

    def render(self, tensor_names: Dict[int, str]) -> str:
        stride_arg = str(self.resolved_params["stride"])
        padding_arg = str(self.resolved_params["padding"])
        output_padding_arg = str(self.resolved_params["output_padding"])
        dilation_arg = str(self.resolved_params["dilation"])
        groups_arg = str(self.resolved_params["groups"])
        bias_arg = tensor_names[self.bias.id] if self.has_bias else None
        return (
            f"    {tensor_names[self.out.id]} = torch.nn.functional.conv_transpose{self.resolved_params['spatial_dims']}d("
            f"{tensor_names[self.in1.id]}, {tensor_names[self.weight.id]}, "
            f"{bias_arg}, "
            f"stride={stride_arg}, padding={padding_arg}, output_padding={output_padding_arg}, "
            f"groups={groups_arg}, dilation={dilation_arg})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 2 * self.conv_base

class ConvTranspose1d(ConvTransposeNd):
    torch_func = "torch.nn.functional.conv_transpose1d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 1)

class ConvTranspose2d(ConvTransposeNd):
    torch_func = "torch.nn.functional.conv_transpose2d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 2)

class ConvTranspose3d(ConvTransposeNd):
    torch_func = "torch.nn.functional.conv_transpose3d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 3)

# Unary operations
class Cos(UnaryOp):
    torch_func = "torch.cos"
    flop_multiplier = 1

class Sin(UnaryOp):
    torch_func = "torch.sin"
    flop_multiplier = 1

class Exp(UnaryOp):
    torch_func = "torch.exp"
    flop_multiplier = 1

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.in1.id]} = torch.clamp({tensor_names[self.in1.id]}, max=80)\n"
            f"    {tensor_names[self.out.id]} = torch.exp({tensor_names[self.in1.id]})"
        )

class LogSigmoid(UnaryOp):
    torch_func = "torch.nn.functional.logsigmoid"
    flop_multiplier = 4

class Abs(UnaryOp):
    torch_func = "torch.abs"
    flop_multiplier = 1

class Maximum(ElementwiseOp):
    torch_func = "torch.maximum"

class Minimum(ElementwiseOp):
    torch_func = "torch.minimum"

class Lerp(BasicOp):
    torch_func = "torch.lerp"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 3, "Lerp requires 3 inputs (start, end, weight)"
        self.in1, self.in2, self.in3 = ins
        # Lerp output shape matches start/end (broadcasted)
        for i in range(MAX_DIM):
            eq1 = self.model.new_bool_var("eq0")
            eq2 = self.model.new_bool_var("eq1")
            eq3 = self.model.new_bool_var("eq2")
            in1_eq_1 = self.model.new_bool_var("in1_eq_1")
            in2_eq_1 = self.model.new_bool_var("in2_eq_1")
            in3_eq_1 = self.model.new_bool_var("in3_eq_1")
            
            self.model.add(self.in1.shape[i] == self.in2.shape[i]).only_enforce_if(eq1)
            self.model.add(self.in1.shape[i] != self.in2.shape[i]).only_enforce_if(~eq1)
            self.model.add(self.in1.shape[i] == self.in3.shape[i]).only_enforce_if(eq2)
            self.model.add(self.in1.shape[i] != self.in3.shape[i]).only_enforce_if(~eq2)
            self.model.add(self.in2.shape[i] == self.in3.shape[i]).only_enforce_if(eq3)
            self.model.add(self.in2.shape[i] != self.in3.shape[i]).only_enforce_if(~eq3)
            self.model.add(self.in1.shape[i] == 1).only_enforce_if(in1_eq_1)
            self.model.add(self.in1.shape[i] != 1).only_enforce_if(~in1_eq_1)
            self.model.add(self.in2.shape[i] == 1).only_enforce_if(in2_eq_1)
            self.model.add(self.in2.shape[i] != 1).only_enforce_if(~in2_eq_1)
            self.model.add(self.in3.shape[i] == 1).only_enforce_if(in3_eq_1)
            self.model.add(self.in3.shape[i] != 1).only_enforce_if(~in3_eq_1)
            # or1 = in1_eq_1 or in2_eq_1 or eq1,
            # or2 = in1_eq_1 or in3_eq_1 or eq2,
            # or3 = in2_eq_1 or in3_eq_1 or eq3,
            or1 = self.model.new_bool_var("or1")
            or2 = self.model.new_bool_var("or2")
            or3 = self.model.new_bool_var("or3")
            self.model.add_bool_or([~or1, in1_eq_1, in2_eq_1, eq1])
            self.model.add(or1 == True).only_enforce_if(eq1)
            self.model.add(or1 == True).only_enforce_if(in1_eq_1)
            self.model.add(or1 == True).only_enforce_if(in2_eq_1)
            self.model.add_bool_or([~or2, in1_eq_1, in3_eq_1, eq2])
            self.model.add(or2 == True).only_enforce_if(eq2)
            self.model.add(or2 == True).only_enforce_if(in1_eq_1)
            self.model.add(or2 == True).only_enforce_if(in3_eq_1)
            self.model.add_bool_or([~or3, in2_eq_1, in3_eq_1, eq3])
            self.model.add(or3 == True).only_enforce_if(eq3)
            self.model.add(or3 == True).only_enforce_if(in2_eq_1)
            self.model.add(or3 == True).only_enforce_if(in3_eq_1)
            self.model.add_bool_and([or1, or2, or3])
            self.model.add_max_equality(self.out.shape[i], [self.in1.shape[i], self.in2.shape[i], self.in3.shape[i]])

        self.model.add_max_equality(self.out.num, [self.in1.num, self.in2.num, self.in3.num])
    
    def render(self, tensor_names: Dict[int, str]) -> str:
        return f"    {tensor_names[self.out.id]} = torch.lerp({tensor_names[self.in1.id]}, {tensor_names[self.in2.id]}, {tensor_names[self.in3.id]})"
    
    def flop(self) -> cp_model.LinearExpr:
        # Lerp: start + weight * (end - start) = 1 sub + 1 mul + 1 add = 3 FLOPs per element
        return 3 * self.out.size


class Var(ReduceOp):
    torch_func = "torch.var"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        
    def flop(self) -> cp_model.LinearExpr:
        # Variance: mean (N ops) + (x-mean)^2 for each element (2N ops: sub + mul) = 3N ops
        return self.in1.size * 3  

class Norm(ReduceOp):
    torch_func = "torch.norm"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        
    def flop(self) -> cp_model.LinearExpr:
        # Norm: square each element (1 op) + sum (1 op) + sqrt (1 op) = 3 ops per element
        return self.in1.size * 3

# Cumulative operations
class CumMax(UnaryOpWithDim):
    torch_func = "torch.cummax"
    flop_multiplier = 1

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]}, _ = torch.cummax("
            f"{tensor_names[self.in1.id]}, dim={self.resolved_params['dim']})"
        )

class CumMin(UnaryOpWithDim):
    torch_func = "torch.cummin"
    flop_multiplier = 1

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]}, _ = torch.cummin("
            f"{tensor_names[self.in1.id]}, dim={self.resolved_params['dim']})"
        )

class CumSum(UnaryOpWithDim):
    torch_func = "torch.cumsum"
    flop_multiplier = 1

# Matrix operations
class Bmm(BasicOp):
    torch_func = "torch.bmm"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 2, "Bmm requires 2 inputs"
        self.in1, self.in2 = ins
        self.model.add(self.in1.num == 3)
        self.model.add(self.in2.num == 3)
        self.model.add(self.out.num == 3)
        self.model.add(self.in1.shape[-3] == self.in2.shape[-3])
        self.model.add(self.in1.shape[-1] == self.in2.shape[-2])
        self.model.add(self.out.shape[-3] == self.in1.shape[-3])
        self.model.add(self.out.shape[-2] == self.in1.shape[-2])
        self.model.add(self.out.shape[-1] == self.in2.shape[-1])
        self.product = self.model.new_int_var(1, MAX_SIZE_PRODUCT, f'product_{self.out.id}')
        self.model.add_multiplication_equality(self.product, [self.out.size, self.in1.shape[-1]])

    def render(self, tensor_names: Dict[int, str]) -> str:
        return f"    {tensor_names[self.out.id]} = torch.bmm({tensor_names[self.in1.id]}, {tensor_names[self.in2.id]})"

    def flop(self) -> cp_model.LinearExpr:
        return 2 * self.product

class Triu(UnaryOp):
    torch_func = "torch.triu"
    flop_multiplier = 0  # Just masking/selection, no computation
    
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        # triu operates on the last two dimensions, so input must be at least 2D
        self.model.add(self.in1.num >= 2)

class Tril(UnaryOp):
    torch_func = "torch.tril"
    flop_multiplier = 0  # Just masking/selection, no computation
    
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        # tril operates on the last two dimensions, so input must be at least 2D
        self.model.add(self.in1.num >= 2)

# Concatenation/Stacking operations
class Cat(BasicOp):
    torch_func = "torch.cat"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) >= 2, "Cat requires at least 2 inputs"
        self.params["dim"] = model.new_int_var(0, MAX_DIM - 1, f'dim_{self.out.id}')
        # All inputs must have same number of dimensions
        for i in range(1, len(ins)):
            self.model.add(ins[0].num == ins[i].num)
        # All dimensions except the concatenation dimension must match
        for d in range(MAX_DIM):
            is_cat_dim = self.model.new_bool_var(f"is_cat_dim_{self.out.id}_{d}")
            self.model.add(self.params["dim"] + MAX_DIM - ins[0].num == d).only_enforce_if(is_cat_dim)
            self.model.add(self.params["dim"] + MAX_DIM - ins[0].num != d).only_enforce_if(~is_cat_dim)
            # For non-cat dimensions, all inputs must have same size
            for i in range(1, len(ins)):
                self.model.add(ins[0].shape[d] == ins[i].shape[d]).only_enforce_if(~is_cat_dim)
            # For cat dimension, output is sum of all input sizes
            
            total_size = 0
            for i in range(len(ins)):
                total_size += ins[i].shape[d]
            self.model.add(self.out.shape[d] == total_size).only_enforce_if(is_cat_dim)
            self.model.add(self.out.shape[d] == ins[0].shape[d]).only_enforce_if(~is_cat_dim)
        self.model.add(self.out.num == ins[0].num)
        self.model.add(self.params["dim"] < ins[0].num)

    def render(self, tensor_names: Dict[int, str]) -> str:
        args = ", ".join(tensor_names[edge.id] for edge in self.ins)
        dim = self.resolved_params["dim"]
        if dim + 1 == self.out.num: 
            dim = -1
        return f"    {tensor_names[self.out.id]} = torch.cat([{args}], dim={dim})"

    def flop(self) -> cp_model.LinearExpr:
        return 0

class Stack(BasicOp):
    torch_func = "torch.stack"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) >= 2, "Stack requires at least 2 inputs"
        self.params["dim"] = model.new_int_var(0, MAX_DIM - 1, f'dim_{self.out.id}')
        for i in range(1, len(ins)):
            self.model.add(ins[0].num == ins[i].num)
            for d in range(MAX_DIM):
                self.model.add(ins[0].shape[d] == ins[i].shape[d])
        
        '''
            out[i] = len(ins), if dim == i
            out[i] = in[i+1], if dim > i
            out[i] = in[i], if dim < i
        '''
        # Other dimensions match input
        for i in range(MAX_DIM):
            eqi = self.model.new_bool_var("eqi")
            gti = self.model.new_bool_var("gti")
            lti = self.model.new_bool_var("lti")
            self.model.add(self.params["dim"] + MAX_DIM - ins[0].num - 1 == i).only_enforce_if(eqi)
            self.model.add(self.params["dim"] + MAX_DIM - ins[0].num - 1 != i).only_enforce_if(~eqi)
            self.model.add(self.params["dim"] + MAX_DIM - ins[0].num - 1 > i).only_enforce_if(gti)
            self.model.add(self.params["dim"] + MAX_DIM - ins[0].num - 1 <= i).only_enforce_if(~gti)
            self.model.add(self.params["dim"] + MAX_DIM - ins[0].num - 1 < i).only_enforce_if(lti)
            self.model.add(self.params["dim"] + MAX_DIM - ins[0].num - 1 >= i).only_enforce_if(~lti)
            self.model.add(self.out.shape[i] == len(ins)).only_enforce_if(eqi)
            if i < MAX_DIM - 1:
                self.model.add(self.out.shape[i] == ins[0].shape[i + 1]).only_enforce_if(gti)
            self.model.add(self.out.shape[i] == ins[0].shape[i]).only_enforce_if(lti)
        
        self.model.add(self.params["dim"] <= ins[0].num)
        self.model.add(self.out.num == ins[0].num + 1)

    def render(self, tensor_names: Dict[int, str]) -> str:
        args = ", ".join(tensor_names[edge.id] for edge in self.ins)
        dim = self.resolved_params["dim"]
        return f"    {tensor_names[self.out.id]} = torch.stack([{args}], dim={dim})"

    def flop(self) -> cp_model.LinearExpr:
        return 0


class NumpyT(BasicOp):
    torch_func = "torch.Tensor.T"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "NumpyT requires a single input"
        self.in1 = ins[0]
        self.model.add(self.in1.num == 2)
        self.model.add(self.out.num == self.in1.num)
        for i in range(MAX_DIM):
            for j in range(MAX_DIM):
                # i and j are mirrors when i + j + num == 2*MAX_DIM - 1
                is_mirror = model.new_bool_var(f'mirror_{self.out.id}_{i}_{j}')
                self.model.add(
                    i + j + self.in1.num == 2 * MAX_DIM - 1
                ).only_enforce_if(is_mirror)
                self.model.add(
                    i + j + self.in1.num != 2 * MAX_DIM - 1
                ).only_enforce_if(~is_mirror)
                self.model.add(
                    self.out.shape[i] == self.in1.shape[j]
                ).only_enforce_if(is_mirror)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = "
            f"{tensor_names[self.in1.id]}.T"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class Linear(BasicOp):
    torch_func = "torch.nn.functional.linear"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) in [2, 3], "Linear must have 2 or 3 inputs"
        self.has_bias = len(ins) == 3
        self.in1 = ins[0]
        self.in2 = ins[1]
        self.model.add(self.in2.num == 2)
        self.numpyT = NumpyT(model, [self.in2])
        self.matmul = Matmul(model, [self.in1, self.numpyT.out])
        self.out = self.matmul.out
        if self.has_bias:
            self.bias = ins[2]
            self.model.add(self.bias.num == 1)
            self.model.add(self.out.shape[-1] == self.bias.shape[-1])
    
    def render(self, tensor_names: Dict[int, str]) -> str:
        args = ", ".join(tensor_names[edge.id] for edge in self.ins)
        return f"    {tensor_names[self.out.id]} = torch.nn.functional.linear({args})"
    
    def flop(self) -> cp_model.LinearExpr:
        return self.matmul.flop()


# ── Shape ops ─────────────────────────────────────────────────────────────────

class Reshape(BasicOp):
    torch_func = "torch.reshape"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Reshape requires a single input"
        self.in1 = ins[0]
        self.model.add(self.out.size == self.in1.size)
        # Register out.shape and out.num as params so they get resolved
        for i in range(MAX_DIM):
            self.params[f'shape_{i}'] = self.out.shape[i]
        self.params['num'] = self.out.num

    def render(self, tensor_names: Dict[int, str]) -> str:
        num = self.resolved_params['num']
        shape = [self.resolved_params[f'shape_{i}'] for i in range(MAX_DIM - num, MAX_DIM)]
        return (
            f"    {tensor_names[self.out.id]} = torch.reshape("
            f"{tensor_names[self.in1.id]}, {shape})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0


class View(Reshape):
    torch_func = "torch.Tensor.view"
    def render(self, tensor_names: Dict[int, str]) -> str:
        num = self.resolved_params['num']
        shape = [self.resolved_params[f'shape_{i}'] for i in range(MAX_DIM - num, MAX_DIM)]
        return (
            f"    {tensor_names[self.out.id]} = "
            f"{tensor_names[self.in1.id]}.view({shape})"
        )

class Flatten(BasicOp):
    torch_func = "torch.flatten"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Flatten requires a single input"
        self.in1 = ins[0]
        self.model.add(self.in1.num >= 1)

        self.params["start_dim"] = model.new_int_var(0, MAX_DIM - 1, f'start_dim_{self.out.id}')
        self.params["end_dim"]   = model.new_int_var(0, MAX_DIM - 1, f'end_dim_{self.out.id}')
        self.model.add(self.params["start_dim"] <= self.params["end_dim"])
        self.model.add(self.params["end_dim"] < self.in1.num)

        span = model.new_int_var(0, MAX_DIM - 1, f'flatten_span_{self.out.id}')
        self.model.add(span == self.params["end_dim"] - self.params["start_dim"])
        self.model.add(self.out.num == self.in1.num - span)

        prod = model.new_constant(1)

        for i in range(MAX_DIM):
            is_before = model.new_bool_var(f'is_before_{self.out.id}_{i}')
            self.model.add(
                self.params["start_dim"] + MAX_DIM - self.in1.num > i
            ).only_enforce_if(is_before)
            self.model.add(
                self.params["start_dim"] + MAX_DIM - self.in1.num <= i
            ).only_enforce_if(~is_before)

            for j in range(MAX_DIM):
                span_eq = model.new_bool_var(f'span_eq_{self.out.id}_{i}_{j}')
                self.model.add(span == j - i).only_enforce_if(span_eq)
                self.model.add(span != j - i).only_enforce_if(~span_eq)
                both = model.new_bool_var(f'after_both_{self.out.id}_{i}_{j}')
                self.model.add_bool_and([is_before, span_eq]).only_enforce_if(both)
                self.model.add_bool_or([~is_before, ~span_eq]).only_enforce_if(~both)
                self.model.add(self.out.shape[j] == self.in1.shape[i]).only_enforce_if(both)

            is_after = model.new_bool_var(f'is_after_{self.out.id}_{i}')
            self.model.add(
                self.params["end_dim"] + MAX_DIM - self.in1.num < i
            ).only_enforce_if(is_after)
            self.model.add(
                self.params["end_dim"] + MAX_DIM - self.in1.num >= i
            ).only_enforce_if(~is_after)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(is_after)

            # at abs_end: out.shape[i] = product of in.shape[abs_start .. abs_end]
            is_flat_out = model.new_bool_var(f'is_flat_out_{self.out.id}_{i}')
            self.model.add(
                self.params["end_dim"] + MAX_DIM - self.in1.num == i
            ).only_enforce_if(is_flat_out)
            self.model.add(
                self.params["end_dim"] + MAX_DIM - self.in1.num != i
            ).only_enforce_if(~is_flat_out)

            
            include = model.new_bool_var(f'include_{self.out.id}_{i}_{j}')
            self.model.add_bool_and([~is_before, ~is_after]).only_enforce_if(include)
            self.model.add_bool_or([is_before, is_after]).only_enforce_if(~include)
            next_prod = model.new_int_var(1, MAX_SIZE_PRODUCT, f'flat_prod_{self.out.id}_{i}')
            new_prod  = model.new_int_var(1, MAX_SIZE_PRODUCT, f'flat_new_{self.out.id}_{i}')
            self.model.add_multiplication_equality(new_prod, [prod, self.in1.shape[i]])
            self.model.add(next_prod == new_prod).only_enforce_if(include)
            self.model.add(next_prod == prod).only_enforce_if(~include)
            prod = next_prod

            self.model.add(self.out.shape[i] == prod).only_enforce_if(is_flat_out)

    def render(self, tensor_names: Dict[int, str]) -> str:
        tensor = tensor_names[self.in1.id]
        start_dim = self.resolved_params['start_dim']
        end_dim = self.resolved_params['end_dim']
        choice = random.randint(0, 2)

        if choice == 0:
            return (
                f"    {tensor_names[self.out.id]} = torch.flatten({tensor})"
            )
        elif choice == 1:
            return (
                f"    {tensor_names[self.out.id]} = torch.flatten({tensor}, {start_dim})"
            )
        else:
            return (
                f"    {tensor_names[self.out.id]} = torch.flatten({tensor}, {start_dim}, {end_dim})"
            )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class Unflatten(BasicOp):
    torch_func = "torch.unflatten"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Unflatten requires a single input"
        self.in1 = ins[0]
        self.model.add(self.in1.num >= 1)
        self.model.add(self.out.num == self.in1.num + 1)
        self.model.add(self.out.size == self.in1.size)

        self.params["dim"] = model.new_int_var(0, MAX_DIM - 1, f'dim_{self.out.id}')
        self.model.add(self.params["dim"] < self.in1.num)

        for i in range(MAX_DIM):
            abs_in = model.new_bool_var(f'abs_in_{self.out.id}_{i}')
            self.model.add(self.params["dim"] + MAX_DIM - self.in1.num == i).only_enforce_if(abs_in)
            self.model.add(self.params["dim"] + MAX_DIM - self.in1.num != i).only_enforce_if(~abs_in)

            before = model.new_bool_var(f'before_{self.out.id}_{i}')
            self.model.add(self.params["dim"] + MAX_DIM - self.in1.num - 1 > i).only_enforce_if(before)
            self.model.add(self.params["dim"] + MAX_DIM - self.in1.num - 1 <= i).only_enforce_if(~before)
            if i < MAX_DIM - 1:
                self.model.add(self.out.shape[i] == self.in1.shape[i + 1]).only_enforce_if(before)

            after = model.new_bool_var(f'after_{self.out.id}_{i}')
            self.model.add(self.params["dim"] + MAX_DIM - self.in1.num < i).only_enforce_if(after)
            self.model.add(self.params["dim"] + MAX_DIM - self.in1.num >= i).only_enforce_if(~after)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(after)

            if i > 0:
                split_prod = model.new_int_var(1, MAX_SIZE_PRODUCT, f'split_prod_{self.out.id}_{i}')
                self.model.add_multiplication_equality(
                    split_prod, [self.out.shape[i], self.out.shape[i - 1]]
                )
                self.model.add(split_prod == self.in1.shape[i]).only_enforce_if(abs_in)

    def render(self, tensor_names: Dict[int, str]) -> str:
        dim = self.resolved_params["dim"]
        n = len(self.in1.shape)
        abs_idx = n - self.in1.num + dim  # resolved: in1.shape is already a list
        a = self.out.shape[abs_idx]
        b = self.out.shape[abs_idx + 1]
        return (
            f"    {tensor_names[self.out.id]} = torch.unflatten("
            f"{tensor_names[self.in1.id]}, {dim}, [{a}, {b}])"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class Squeeze(BasicOp):
    torch_func = "torch.squeeze"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Squeeze requires a single input"
        self.in1 = ins[0]
        self.model.add(self.in1.num >= 1)
        self.model.add(self.out.num == self.in1.num - 1)

        self.params["dim"] = model.new_int_var(0, MAX_DIM - 1, f'dim_{self.out.id}')
        self.model.add(self.params["dim"] < self.in1.num)

        for i in range(MAX_DIM):
            is_sq = model.new_bool_var(f'is_sq_{self.out.id}_{i}')
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num == i
            ).only_enforce_if(is_sq)
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num != i
            ).only_enforce_if(~is_sq)
            self.model.add(self.in1.shape[i] == 1).only_enforce_if(is_sq)

            if i < MAX_DIM - 1:
                before = model.new_bool_var(f'before_sq_{self.out.id}_{i}')
                self.model.add(
                    self.params["dim"] + MAX_DIM - self.in1.num > i
                ).only_enforce_if(before)
                self.model.add(
                    self.params["dim"] + MAX_DIM - self.in1.num <= i
                ).only_enforce_if(~before)
                self.model.add(self.out.shape[i + 1] == self.in1.shape[i]).only_enforce_if(before)

            after = model.new_bool_var(f'after_sq_{self.out.id}_{i}')
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num < i
            ).only_enforce_if(after)
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num >= i
            ).only_enforce_if(~after)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(after)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = torch.squeeze("
            f"{tensor_names[self.in1.id]}, {self.resolved_params['dim']})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0


class Unsqueeze(BasicOp):
    torch_func = "torch.unsqueeze"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Unsqueeze requires a single input"
        self.in1 = ins[0]
        self.model.add(self.in1.num >= 1)
        self.model.add(self.out.num == self.in1.num + 1)

        self.params["dim"] = model.new_int_var(0, MAX_DIM - 1, f'dim_{self.out.id}')
        self.model.add(self.params["dim"] <= self.in1.num)

        for i in range(MAX_DIM):
            is_new = model.new_bool_var(f'is_new_{self.out.id}_{i}')
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num - 1 == i
            ).only_enforce_if(is_new)
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num - 1 != i
            ).only_enforce_if(~is_new)
            self.model.add(self.out.shape[i] == 1).only_enforce_if(is_new)

            before = model.new_bool_var(f'before_us_{self.out.id}_{i}')
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num - 1 > i
            ).only_enforce_if(before)
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num - 1 <= i
            ).only_enforce_if(~before)
            if i < MAX_DIM - 1:
                self.model.add(self.out.shape[i] == self.in1.shape[i + 1]).only_enforce_if(before)


            after = model.new_bool_var(f'after_us_{self.out.id}_{i}')
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num - 1 < i
            ).only_enforce_if(after)
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num - 1 >= i
            ).only_enforce_if(~after)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(after)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = torch.unsqueeze("
            f"{tensor_names[self.in1.id]}, {self.resolved_params['dim']})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class Permute(BasicOp):
    torch_func = "torch.permute"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Permute requires a single input"
        self.in1 = ins[0]
        self.model.add(self.in1.num >= 2)
        self.model.add(self.out.num == self.in1.num)
        self.params['num'] = self.in1.num

        # perm_bools[i][j] = True means live output dim i comes from live input dim j
        # live dim k corresponds to absolute index MAX_DIM - num + k
        # we work in live-dim space k in [0, num) and convert to absolute on the fly
        perm_bools = []
        for i in range(MAX_DIM):
            row = []
            for j in range(MAX_DIM):
                b = model.new_bool_var(f'perm_{self.out.id}_{i}_{j}')
                row.append(b)
            perm_bools.append(row)
        self.perm_bools = perm_bools

        for i in range(MAX_DIM):
            # perm_bools[i][j] can only be True when both i and j are live dims
            # i is live: i >= MAX_DIM - num  <=>  num > MAX_DIM - 1 - i
            i_live = model.new_bool_var(f'i_live_{self.out.id}_{i}')
            self.model.add(self.in1.num > MAX_DIM - 1 - i).only_enforce_if(i_live)
            self.model.add(self.in1.num <= MAX_DIM - 1 - i).only_enforce_if(~i_live)

            for j in range(MAX_DIM):
                j_live = model.new_bool_var(f'j_live_{self.out.id}_{i}_{j}')
                self.model.add(self.in1.num > MAX_DIM - 1 - j).only_enforce_if(j_live)
                self.model.add(self.in1.num <= MAX_DIM - 1 - j).only_enforce_if(~j_live)

                # perm[i][j] can only be True if both i and j are live
                self.model.add(perm_bools[i][j] == 0).only_enforce_if(~i_live)
                self.model.add(perm_bools[i][j] == 0).only_enforce_if(~j_live)

                # if perm[i][j]: out.shape[i] == in.shape[j]
                self.model.add(
                    self.out.shape[i] == self.in1.shape[j]
                ).only_enforce_if(perm_bools[i][j])

            # each live output dim i maps to exactly one input dim
            self.model.add(sum(perm_bools[i]) == 1).only_enforce_if(i_live)
            self.model.add(sum(perm_bools[i]) == 0).only_enforce_if(~i_live)

            # each live input dim j is used by exactly one output dim
            self.model.add(sum(perm_bools[k][i] for k in range(MAX_DIM)) == 1).only_enforce_if(i_live)
            self.model.add(sum(perm_bools[k][i] for k in range(MAX_DIM)) == 0).only_enforce_if(~i_live)

        # store perm as params for render: perm_k = j means live output dim k <- live input dim j
        # we encode this as perm_0 .. perm_{MAX_DIM-1} in live-dim space
        for i in range(MAX_DIM):
            perm_val = model.new_int_var(0, MAX_DIM - 1, f'perm_val_{self.out.id}_{i}')
            for j in range(MAX_DIM):
                self.model.add(perm_val == j).only_enforce_if(perm_bools[i][j])
            self.params[f'perm_{i}'] = perm_val

    def render(self, tensor_names: Dict[int, str]) -> str:
        num = self.resolved_params["num"]
        # perm_i is in absolute index space; convert to live-dim indices for torch.permute
        # live dims are at absolute indices [MAX_DIM - num .. MAX_DIM)
        # torch.permute takes indices in [0, num)
        # absolute index abs_j -> live index abs_j - (MAX_DIM - num)
        offset = MAX_DIM - num
        perm = []
        for i in range(MAX_DIM - num, MAX_DIM):
            abs_j = self.resolved_params[f'perm_{i}']
            perm.append(abs_j - offset)
        return (
            f"    {tensor_names[self.out.id]} = torch.permute("
            f"{tensor_names[self.in1.id]}, {perm})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class TransposeInt(BasicOp):
    torch_func = "torch.transpose"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "TransposeInt requires a single input"
        self.in1 = ins[0]
        self.model.add(self.in1.num >= 2)
        self.model.add(self.out.num == self.in1.num)

        self.params["dim0"] = model.new_int_var(0, MAX_DIM - 1, f'dim0_{self.out.id}')
        self.params["dim1"] = model.new_int_var(0, MAX_DIM - 1, f'dim1_{self.out.id}')
        self.model.add(self.params["dim0"] < self.in1.num)
        self.model.add(self.params["dim1"] < self.in1.num)
        self.model.add(self.params["dim0"] != self.params["dim1"])

        for i in range(MAX_DIM):
            is_d0 = model.new_bool_var(f'is_d0_{self.out.id}_{i}')
            is_d1 = model.new_bool_var(f'is_d1_{self.out.id}_{i}')
            self.model.add(
                self.params["dim0"] + MAX_DIM - self.in1.num == i
            ).only_enforce_if(is_d0)
            self.model.add(
                self.params["dim0"] + MAX_DIM - self.in1.num != i
            ).only_enforce_if(~is_d0)
            self.model.add(
                self.params["dim1"] + MAX_DIM - self.in1.num == i
            ).only_enforce_if(is_d1)
            self.model.add(
                self.params["dim1"] + MAX_DIM - self.in1.num != i
            ).only_enforce_if(~is_d1)

            # At dim0 → take input's dim1 size, and vice-versa
            for j in range(MAX_DIM):
                is_d1_j = model.new_bool_var(f'is_d1j_{self.out.id}_{i}_{j}')
                self.model.add(
                    self.params["dim1"] + MAX_DIM - self.in1.num == j
                ).only_enforce_if(is_d1_j)
                self.model.add(
                    self.params["dim1"] + MAX_DIM - self.in1.num != j
                ).only_enforce_if(~is_d1_j)
                both = model.new_bool_var(f'both_{self.out.id}_{i}_{j}')
                self.model.add_bool_and([is_d0, is_d1_j]).only_enforce_if(both)
                self.model.add_bool_or([~is_d0, ~is_d1_j]).only_enforce_if(~both)
                self.model.add(self.out.shape[i] == self.in1.shape[j]).only_enforce_if(both)

                is_d0_j = model.new_bool_var(f'is_d0j_{self.out.id}_{i}_{j}')
                self.model.add(
                    self.params["dim0"] + MAX_DIM - self.in1.num == j
                ).only_enforce_if(is_d0_j)
                self.model.add(
                    self.params["dim0"] + MAX_DIM - self.in1.num != j
                ).only_enforce_if(~is_d0_j)
                both2 = model.new_bool_var(f'both2_{self.out.id}_{i}_{j}')
                self.model.add_bool_and([is_d1, is_d0_j]).only_enforce_if(both2)
                self.model.add_bool_or([~is_d1, ~is_d0_j]).only_enforce_if(~both2)
                self.model.add(self.out.shape[i] == self.in1.shape[j]).only_enforce_if(both2)

            neither = model.new_bool_var(f'neither_{self.out.id}_{i}')
            self.model.add_bool_and([~is_d0, ~is_d1]).only_enforce_if(neither)
            self.model.add_bool_or([is_d0, is_d1]).only_enforce_if(~neither)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(neither)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = torch.transpose("
            f"{tensor_names[self.in1.id]}, "
            f"{self.resolved_params['dim0']}, "
            f"{self.resolved_params['dim1']})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class Select(BasicOp):
    torch_func = "torch.select"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Select requires a single input"
        self.in1 = ins[0]
        self.model.add(self.in1.num >= 1)
        self.model.add(self.out.num == self.in1.num - 1)

        self.params["dim"]   = model.new_int_var(0, MAX_DIM - 1, f'dim_{self.out.id}')
        self.params["index"] = model.new_int_var(0, MAX_SIZE - 1, f'index_{self.out.id}')
        self.model.add(self.params["dim"] < self.in1.num)

        for i in range(MAX_DIM):
            is_sel = model.new_bool_var(f'is_sel_{self.out.id}_{i}')
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num == i
            ).only_enforce_if(is_sel)
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num != i
            ).only_enforce_if(~is_sel)
            self.model.add(self.params["index"] < self.in1.shape[i]).only_enforce_if(is_sel)

            if i < MAX_DIM - 1 :
                before = model.new_bool_var(f'before_sel_{self.out.id}_{i}')
                self.model.add(
                    self.params["dim"] + MAX_DIM - self.in1.num > i
                ).only_enforce_if(before)
                self.model.add(
                    self.params["dim"] + MAX_DIM - self.in1.num <= i
                ).only_enforce_if(~before)
                self.model.add(self.out.shape[i + 1] == self.in1.shape[i]).only_enforce_if(before)

            after = model.new_bool_var(f'after_sel_{self.out.id}_{i}')
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num < i
            ).only_enforce_if(after)
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num >= i
            ).only_enforce_if(~after)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(after)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = torch.select("
            f"{tensor_names[self.in1.id]}, "
            f"{self.resolved_params['dim']}, "
            f"{self.resolved_params['index']})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class Slice(BasicOp):
    torch_func = "torch.narrow"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Slice requires a single input"
        self.in1 = ins[0]
        self.model.add(self.out.num == self.in1.num)

        self.params["dim"]   = model.new_int_var(0, MAX_DIM - 1, f'dim_{self.out.id}')
        self.params["start"] = model.new_int_var(0, MAX_SIZE - 1, f'start_{self.out.id}')
        self.params["end"]   = model.new_int_var(1, MAX_SIZE,     f'end_{self.out.id}')
        self.model.add(self.params["dim"] < self.in1.num)
        self.model.add(self.params["start"] < self.params["end"])

        for i in range(MAX_DIM):
            is_sl = model.new_bool_var(f'is_sl_{self.out.id}_{i}')
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num == i
            ).only_enforce_if(is_sl)
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num != i
            ).only_enforce_if(~is_sl)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(~is_sl)
            # end <= in.shape[i] and out.shape[i] = end - start
            self.model.add(self.params["end"] <= self.in1.shape[i]).only_enforce_if(is_sl)
            self.model.add(
                self.out.shape[i] == self.params["end"] - self.params["start"]
            ).only_enforce_if(is_sl)

    def render(self, tensor_names: Dict[int, str]) -> str:
        dim   = self.resolved_params["dim"]
        start = self.resolved_params["start"]
        end   = self.resolved_params["end"]
        length = end - start
        return (
            f"    {tensor_names[self.out.id]} = "
            f"torch.narrow({tensor_names[self.in1.id]}, {dim}, {start}, {length})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class Expand(BasicOp):
    torch_func = "torch.Tensor.expand"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Expand requires a single input"
        self.in1 = ins[0]
        self.model.add(self.in1.num <= self.out.num)
        for i in range(MAX_DIM):
            is_one = model.new_bool_var(f'is_one_{self.out.id}_{i}')
            self.model.add(self.in1.shape[i] == 1).only_enforce_if(is_one)
            self.model.add(self.in1.shape[i] != 1).only_enforce_if(~is_one)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(~is_one)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = "
            f"{tensor_names[self.in1.id]}.expand({self.out.shape})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class ExpandAs(BasicOp):
    torch_func = "torch.Tensor.expand_as"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 2, "ExpandAs requires input and other"
        self.in1, self.other = ins

        self.model.add(self.in1.num <= self.other.num)
        self.model.add(self.out.num == self.other.num)
        for i in range(MAX_DIM):
            # out shape matches other exactly
            self.model.add(self.out.shape[i] == self.other.shape[i])
            # input dim must either be 1 (broadcast) or match other
            is_one = model.new_bool_var(f'is_one_{self.out.id}_{i}')
            self.model.add(self.in1.shape[i] == 1).only_enforce_if(is_one)
            self.model.add(self.in1.shape[i] != 1).only_enforce_if(~is_one)
            self.model.add(self.in1.shape[i] == self.other.shape[i]).only_enforce_if(~is_one)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = "
            f"{tensor_names[self.in1.id]}.expand_as({tensor_names[self.other.id]})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0
# ── Dropout ───────────────────────────────────────────────────────────────────

class Dropout(UnaryOp):
    torch_func = "torch.nn.functional.dropout"
    extra_args  = "0.1, False"
    flop_multiplier = 1

class Contiguous(UnaryOp):
    torch_func = "torch.Tensor.contiguous"
    flop_multiplier = 0

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = "
            f"{tensor_names[self.in1.id]}.contiguous()"
        )


class ToDtype(UnaryOp):
    torch_func = "torch.Tensor.to"
    flop_multiplier = 0

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = "
            f"{tensor_names[self.in1.id]}.to(torch.float32)"
        )

class AddMM(BasicOp):
    torch_func = "torch.addmm"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 3, "AddMM requires 3 inputs: input, mat1, mat2"
        self.input, self.mat1, self.mat2 = ins

        for e in [self.mat1, self.mat2]: 
            self.model.add(e.num == 2)
        self.model.add(self.input.num <= 2)
        self.matmul = Matmul(model, [self.mat1, self.mat2])
        self.out = self.matmul.out
        for i in range(MAX_DIM):
            is_one = model.new_bool_var(f'is_one_{self.out.id}_{i}')
            self.model.add(self.input.shape[i] == 1).only_enforce_if(is_one)
            self.model.add(self.input.shape[i] != 1).only_enforce_if(~is_one)
            self.model.add(self.out.shape[i] == self.input.shape[i]).only_enforce_if(~is_one)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = torch.addmm("
            f"{tensor_names[self.input.id]}, "
            f"{tensor_names[self.mat1.id]}, "
            f"{tensor_names[self.mat2.id]})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return self.matmul.flop()


class Pow(UnaryOp):
    torch_func = "torch.pow"
    flop_multiplier = 1

    def render(self, tensor_names: Dict[int, str]) -> str:
        value = random.choice([2, 3])
        return (
            f"    {tensor_names[self.out.id]} = torch.pow("
            f"{tensor_names[self.in1.id]}, {value})"
        )

class Where(BasicOp):
    torch_func = "torch.where"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 3, "Where requires 3 inputs: condition, x, y"
        self.cond, self.x, self.y = ins

        for i in range(MAX_DIM):
            for a, b in [(self.cond, self.x), (self.cond, self.y), (self.x, self.y)]:
                eq  = model.new_bool_var(f'eq_{self.out.id}_{i}_{a.id}_{b.id}')
                a1  = model.new_bool_var(f'a1_{self.out.id}_{i}_{a.id}_{b.id}')
                b1  = model.new_bool_var(f'b1_{self.out.id}_{i}_{a.id}_{b.id}')
                self.model.add(a.shape[i] == b.shape[i]).only_enforce_if(eq)
                self.model.add(a.shape[i] != b.shape[i]).only_enforce_if(~eq)
                self.model.add(a.shape[i] == 1).only_enforce_if(a1)
                self.model.add(a.shape[i] != 1).only_enforce_if(~a1)
                self.model.add(b.shape[i] == 1).only_enforce_if(b1)
                self.model.add(b.shape[i] != 1).only_enforce_if(~b1)
                self.model.add_bool_or([eq, a1, b1])

            self.model.add_max_equality(
                self.out.shape[i],
                [self.cond.shape[i], self.x.shape[i], self.y.shape[i]]
            )

        self.model.add_max_equality(
            self.out.num, [self.cond.num, self.x.num, self.y.num]
        )

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.cond.id]} = {tensor_names[self.cond.id]}.to(torch.bool)\n"
            f"    {tensor_names[self.out.id]} = torch.where("
            f"{tensor_names[self.cond.id]}, "
            f"{tensor_names[self.x.id]}, "
            f"{tensor_names[self.y.id]})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return self.out.size


# ── Split ─────────────────────────────────────────────────────────────────────

class Split(BasicOp):
    torch_func = "torch.split"
    def __init__(self, model, ins: List[Edge], output_num = 2):
        super().__init__(model, ins)
        assert len(ins) == 1, "Split requires a single input"
        self.in1 = ins[0]
        self.model.add(self.out.num == self.in1.num)

        self.params["dim"]        = model.new_int_var(0, MAX_DIM - 1, f'dim_{self.out.id}')
        self.params["split_size"] = model.new_int_var(1, MAX_SIZE,    f'split_size_{self.out.id}')
        self.model.add(self.params["dim"] < self.in1.num)

        self.outs = [Edge(model, infer_dtype(*[_.dtype for _ in self.ins])) for _ in range(output_num - 1)]
        for i in range(MAX_DIM):
            is_split_dim = model.new_bool_var(f'is_split_dim_{self.out.id}_{i}')
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num == i
            ).only_enforce_if(is_split_dim)
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num != i
            ).only_enforce_if(~is_split_dim)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(~is_split_dim)
            self.model.add(
                self.out.shape[i] == self.params["split_size"]
            ).only_enforce_if(is_split_dim)
            # Divisibility: in1.shape[i] = quotient * split_size
            quotient = model.new_int_var(output_num, output_num, f'split_q_{self.out.id}_{i}')
            product  = model.new_int_var(1, MAX_SIZE_PRODUCT, f'split_p_{self.out.id}_{i}')
            self.model.add_multiplication_equality(product, [quotient, self.params["split_size"]])
            self.model.add(self.in1.shape[i] == product).only_enforce_if(is_split_dim)
        
        for _out in self.outs:
            for i in range(MAX_DIM):
                model.add(_out.shape[i] == self.out.shape[i])
            model.add(_out.num == self.out.num)
        
        self.outs = [self.out] + self.outs

    def render(self, tensor_names: Dict[int, str]) -> str:
        q = self.out.shape[self.resolved_params['dim']]  // self.resolved_params['split_size']
        target = ', '.join([tensor_names[_out.id] for _out in self.outs[:(q+1)]])
        return (
            f"    {target} = torch.split("
            f"{tensor_names[self.in1.id]}, "
            f"{self.resolved_params['split_size']}, "
            f"dim={self.resolved_params['dim']})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0


class LinalgVectorNorm(ReduceOp):
    torch_func = "torch.linalg.vector_norm"
    def render(self, tensor_names: Dict[int, str]) -> str:
        args   = tensor_names[self.in1.id]
        kwargs = self.render_kwargs()
        line   = f"    {tensor_names[self.out.id]} = torch.linalg.vector_norm({args}, ord=2"
        if kwargs:
            line += f", {kwargs}"
        line += ")"
        return line

    def flop(self) -> cp_model.LinearExpr:
        # square + sum + sqrt per element
        return 3 * self.in1.size

class LinalgVectorNormAll(ReduceOpAllDim):
    torch_func = "torch.linalg.vector_norm"

    def render(self, tensor_names: Dict[int, str]) -> str:
        return f"    {tensor_names[self.out.id]} = torch.linalg.vector_norm({tensor_names[self.in1.id]})"

    def flop(self) -> cp_model.LinearExpr:
        return 3 * self.in1.size  # square + sum + sqrt per element

# ── Adaptive pooling ──────────────────────────────────────────────────────────

class AdaptiveAvgPoolNd(BasicOp):
    def __init__(self, model, ins: List[Edge], nd: Optional[int] = None):
        super().__init__(model, ins)
        assert len(ins) == 1, "AdaptiveAvgPool requires one input"
        self.in1 = ins[0]
        self.params["spatial_dims"] = model.new_int_var(1, 3, f'spatial_dims_{self.out.id}')
        if nd is not None:
            self.model.add(self.params["spatial_dims"] == nd)
        self.model.add(self.in1.num >= self.params["spatial_dims"] + 1)
        self.model.add(self.in1.num <= self.params["spatial_dims"] + 2)
        self.model.add(self.out.num == self.in1.num)

        for i in range(MAX_DIM):
            is_spatial = model.new_bool_var(f'is_spatial_{self.out.id}_{i}')
            self.model.add(i >= MAX_DIM - self.params["spatial_dims"]).only_enforce_if(is_spatial)
            self.model.add(i < MAX_DIM - self.params["spatial_dims"]).only_enforce_if(~is_spatial)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(~is_spatial)
            self.model.add(self.out.shape[i] <= self.in1.shape[i]).only_enforce_if(is_spatial)
            self.model.add(self.out.shape[i] >= 1).only_enforce_if(is_spatial)

    def render(self, tensor_names: Dict[int, str]) -> str:
        nd = self.resolved_params["spatial_dims"]
        out_spatial = self.out.shape[-nd:]
        out_size_str = (
            str(out_spatial[0]) if nd == 1
            else "(" + ", ".join(str(s) for s in out_spatial) + ")"
        )
        return (
            f"    {tensor_names[self.out.id]} = "
            f"torch.nn.functional.adaptive_avg_pool{nd}d("
            f"{tensor_names[self.in1.id]}, {out_size_str})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return self.out.size

class AdaptiveAvgPool1d(AdaptiveAvgPoolNd):
    torch_func = "torch.nn.functional.adaptive_avg_pool1d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 1)

class AdaptiveAvgPool2d(AdaptiveAvgPoolNd):
    torch_func = "torch.nn.functional.adaptive_avg_pool2d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 2)

class AdaptiveAvgPool3d(AdaptiveAvgPoolNd):
    torch_func = "torch.nn.functional.adaptive_avg_pool3d"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins, 3)


class ZerosLike(UnaryOp):
    torch_func = "torch.zeros_like"
    flop_multiplier = 0

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = "
            f"torch.zeros_like({tensor_names[self.in1.id]})"
        )

class Log(UnaryOp):
    torch_func = "torch.log"
    flop_multiplier = 1

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.in1.id]} = torch.clamp({tensor_names[self.in1.id]}, min=1e-6)\n"
            f"    {tensor_names[self.out.id]} = torch.log("
            f"{tensor_names[self.in1.id]})"
        )

class Sqrt(UnaryOp):
    torch_func = "torch.sqrt"
    flop_multiplier = 1

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.in1.id]} = torch.clamp({tensor_names[self.in1.id]}, min=0)\n"
            f"    {tensor_names[self.out.id]} = torch.sqrt("
            f"{tensor_names[self.in1.id]})"
        )

class ArangeStart(BasicOp):
    torch_func = "torch.arange"
    def __init__(self, model):
        super().__init__(model, [], torch.float32)
        self.model.add(self.out.num == 1)

        self.params["start"] = model.new_int_var(0, MAX_SIZE - 1, f'start_{self.out.id}')
        self.params["end"]   = model.new_int_var(1, MAX_SIZE,     f'end_{self.out.id}')
        self.model.add(self.params["start"] < self.params["end"])
        self.model.add(self.out.shape[-1] == self.params["end"] - self.params["start"])

    def render_input(self, tensor_names: Dict[int, str]) -> str:
        start = self.resolved_params["start"]
        end   = self.resolved_params["end"]
        return (
            f"    {tensor_names[self.out.id]} = "
            f"torch.arange({start}, {end}, dtype=torch.float32)"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class Full(BasicOp):
    torch_func = "torch.full"
    def __init__(self, model):
        super().__init__(model, [], torch.float32)
        self.params["fill_value"] = model.new_int_var(-MAX_SIZE, MAX_SIZE, f'fill_value_{self.out.id}')

    def render_input(self, tensor_names: Dict[int, str]) -> str:
        fill_value = self.resolved_params["fill_value"]
        return (
            f"    {tensor_names[self.out.id]} = "
            f"torch.full({self.out.shape}, {fill_value}, dtype=torch.float32)"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class Arange(BasicOp):
    torch_func = "torch.arange"
    def __init__(self, model):
        super().__init__(model, [], torch.float32)
        self.model.add(self.out.num == 1)

        self.params["end"] = model.new_int_var(1, MAX_SIZE, f'end_{self.out.id}')
        self.model.add(self.out.shape[-1] == self.params["end"])

    def render_input(self, tensor_names: Dict[int, str]) -> str:
        end = self.resolved_params["end"]
        return (
            f"    {tensor_names[self.out.id]} = "
            f"torch.arange({end}, dtype=torch.float32)"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

# ── Roll / Flip ───────────────────────────────────────────────────────────────

class Roll(BasicOp):
    torch_func = "torch.roll"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Roll requires a single input"
        self.in1 = ins[0]
        self.model.add(self.out.num == self.in1.num)
        for i in range(MAX_DIM):
            self.model.add(self.out.shape[i] == self.in1.shape[i])

        self.params["dim"]   = model.new_int_var(0, MAX_DIM - 1, f'dim_{self.out.id}')
        self.params["shift"] = model.new_int_var(1, MAX_SIZE - 1, f'shift_{self.out.id}')
        self.model.add(self.params["dim"] < self.in1.num)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = torch.roll("
            f"{tensor_names[self.in1.id]}, "
            f"{self.resolved_params['shift']}, "
            f"{self.resolved_params['dim']})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0


class Flip(BasicOp):
    torch_func = "torch.flip"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Flip requires a single input"
        self.in1 = ins[0]
        self.model.add(self.out.num == self.in1.num)
        for i in range(MAX_DIM):
            self.model.add(self.out.shape[i] == self.in1.shape[i])

        self.params["dim"] = model.new_int_var(0, MAX_DIM - 1, f'dim_{self.out.id}')
        self.model.add(self.params["dim"] < self.in1.num)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = torch.flip("
            f"{tensor_names[self.in1.id]}, "
            f"[{self.resolved_params['dim']}])"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class LogSumExp(ReduceOp):
    torch_func = "torch.logsumexp"

    def flop(self) -> cp_model.LinearExpr:
        return 3 * self.in1.size  # exp + sum + log per input element

class Mish(UnaryOp):
    torch_func = "torch.nn.functional.mish"
    flop_multiplier = 6   # softplus (~3) + tanh (~3)

class EqScalar(UnaryOp):
    torch_func = "torch.Tensor.eq"
    flop_multiplier = 0

    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        self.params["value"] = model.new_int_var(-MAX_SIZE, MAX_SIZE, f'value_{self.out.id}')

    def render(self, tensor_names: Dict[int, str]) -> str:
        value = self.resolved_params["value"]
        return (
            f"    {tensor_names[self.out.id]} = "
            f"{tensor_names[self.in1.id]}.eq({value})\n"
            f"    {tensor_names[self.out.id]} = {tensor_names[self.out.id]}.to(torch.float32)"
        )

class GT(ElementwiseOp):
    torch_func = "torch.gt"

    def render(self, tensor_names: Dict[int, str]) -> str:
        line = super().render(tensor_names)
        line += '\n'
        line += f"    {tensor_names[self.out.id]} = {tensor_names[self.out.id]}.to(torch.float32)"
        return line

class Einsum(BasicOp):
    """
    torch.einsum(equation, *operands)
    We support a fixed set of common patterns:
      'ij,jk->ik'     — 2D matmul
      'bij,bjk->bik'  — batched matmul
      'ij,j->i'       — matrix-vector product
      'i,i->'         — dot product (scalar, modeled as size-1)
      'bij,bkj->bik'  — batched matmul with transposed second operand
      'bnhd,bkhd->bnk' — attention scores
    """
    PATTERNS = [
        'ij,jk->ik',
        'bij,bjk->bik',
        'ij,j->i',
        'bij,bkj->bik',
        'bnhd,bkhd->bnk',
    ]
    torch_func = "torch.einsum"

    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 2, "Einsum requires exactly 2 operands"
        self.in1, self.in2 = ins

        # pick pattern via CP-SAT integer var
        self.params["pattern"] = model.new_int_var(0, len(self.PATTERNS) - 1, f'pattern_{self.out.id}')

        for p_idx, pattern in enumerate(self.PATTERNS):
            is_pattern = model.new_bool_var(f'is_pattern_{self.out.id}_{p_idx}')
            self.model.add(self.params["pattern"] == p_idx).only_enforce_if(is_pattern)
            self.model.add(self.params["pattern"] != p_idx).only_enforce_if(~is_pattern)
            self._add_pattern_constraints(model, pattern, is_pattern)

        # FLOPs: always proportional to out.size * contraction dim
        self.flop_product = model.new_int_var(1, MAX_SIZE_PRODUCT, f'einsum_flop_{self.out.id}')
        self.model.add_multiplication_equality(
            self.flop_product, [self.out.size, self.in1.shape[-1]]
        )

    def _add_pattern_constraints(self, model, pattern: str, is_pattern):
        """Add shape constraints for a specific einsum pattern."""
        # 'ij,jk->ik'
        if pattern == 'ij,jk->ik':
            self.model.add(self.in1.num == 2).only_enforce_if(is_pattern)
            self.model.add(self.in2.num == 2).only_enforce_if(is_pattern)
            self.model.add(self.out.num == 2).only_enforce_if(is_pattern)
            self.model.add(self.in1.shape[-1] == self.in2.shape[-2]).only_enforce_if(is_pattern)
            self.model.add(self.out.shape[-2] == self.in1.shape[-2]).only_enforce_if(is_pattern)
            self.model.add(self.out.shape[-1] == self.in2.shape[-1]).only_enforce_if(is_pattern)

        # 'bij,bjk->bik'
        elif pattern == 'bij,bjk->bik':
            self.model.add(self.in1.num == 3).only_enforce_if(is_pattern)
            self.model.add(self.in2.num == 3).only_enforce_if(is_pattern)
            self.model.add(self.out.num == 3).only_enforce_if(is_pattern)
            self.model.add(self.in1.shape[-3] == self.in2.shape[-3]).only_enforce_if(is_pattern)  # b
            self.model.add(self.in1.shape[-1] == self.in2.shape[-2]).only_enforce_if(is_pattern)  # j
            self.model.add(self.out.shape[-3] == self.in1.shape[-3]).only_enforce_if(is_pattern)  # b
            self.model.add(self.out.shape[-2] == self.in1.shape[-2]).only_enforce_if(is_pattern)  # i
            self.model.add(self.out.shape[-1] == self.in2.shape[-1]).only_enforce_if(is_pattern)  # k

        # 'ij,j->i'
        elif pattern == 'ij,j->i':
            self.model.add(self.in1.num == 2).only_enforce_if(is_pattern)
            self.model.add(self.in2.num == 1).only_enforce_if(is_pattern)
            self.model.add(self.out.num == 1).only_enforce_if(is_pattern)
            self.model.add(self.in1.shape[-1] == self.in2.shape[-1]).only_enforce_if(is_pattern)  # j
            self.model.add(self.out.shape[-1] == self.in1.shape[-2]).only_enforce_if(is_pattern)  # i

        # 'bij,bkj->bik'
        elif pattern == 'bij,bkj->bik':
            self.model.add(self.in1.num == 3).only_enforce_if(is_pattern)
            self.model.add(self.in2.num == 3).only_enforce_if(is_pattern)
            self.model.add(self.out.num == 3).only_enforce_if(is_pattern)
            self.model.add(self.in1.shape[-3] == self.in2.shape[-3]).only_enforce_if(is_pattern)  # b
            self.model.add(self.in1.shape[-1] == self.in2.shape[-1]).only_enforce_if(is_pattern)  # j
            self.model.add(self.out.shape[-3] == self.in1.shape[-3]).only_enforce_if(is_pattern)  # b
            self.model.add(self.out.shape[-2] == self.in1.shape[-2]).only_enforce_if(is_pattern)  # i
            self.model.add(self.out.shape[-1] == self.in2.shape[-2]).only_enforce_if(is_pattern)  # k

        # 'bnhd,bkhd->bnk'
        elif pattern == 'bnhd,bkhd->bnk':
            self.model.add(self.in1.num == 4).only_enforce_if(is_pattern)
            self.model.add(self.in2.num == 4).only_enforce_if(is_pattern)
            self.model.add(self.out.num == 3).only_enforce_if(is_pattern)
            self.model.add(self.in1.shape[-4] == self.in2.shape[-4]).only_enforce_if(is_pattern)  # b
            self.model.add(self.in1.shape[-2] == self.in2.shape[-2]).only_enforce_if(is_pattern)  # h
            self.model.add(self.in1.shape[-1] == self.in2.shape[-1]).only_enforce_if(is_pattern)  # d
            self.model.add(self.out.shape[-3] == self.in1.shape[-4]).only_enforce_if(is_pattern)  # b
            self.model.add(self.out.shape[-2] == self.in1.shape[-3]).only_enforce_if(is_pattern)  # n
            self.model.add(self.out.shape[-1] == self.in2.shape[-3]).only_enforce_if(is_pattern)  # k

    def render(self, tensor_names: Dict[int, str]) -> str:
        pattern = self.PATTERNS[self.resolved_params["pattern"]]
        t1 = tensor_names[self.in1.id]
        t2 = tensor_names[self.in2.id]

        if random.random() < 0.5:
            return (
                f"    {tensor_names[self.out.id]} = torch.einsum('{pattern}', "
                f"[{t1}, {t2}])"
            )
        else:
            return (
                f"    {tensor_names[self.out.id]} = torch.einsum('{pattern}', "
                f"{t1}, {t2})"
            )

    def flop(self) -> cp_model.LinearExpr:
        return 2 * self.flop_product

# ── Activation ops ────────────────────────────────────────────────────────────

class Hardswish(UnaryOp):
    torch_func = "torch.nn.functional.hardswish"
    flop_multiplier = 3

class ClampMin(UnaryOp):
    torch_func = "torch.clamp_min"
    extra_args = "1e-6"
    flop_multiplier = 1

# ── Scaled Dot-Product Attention ──────────────────────────────────────────────

class ScaledDotProductAttention(BasicOp):
    torch_func = "torch.nn.functional.scaled_dot_product_attention"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 3, "ScaledDotProductAttention requires Q, K, V"
        self.q, self.k, self.v = ins

        self.model.add(self.q.num >= 2)
        self.model.add(self.q.num == self.k.num)
        self.model.add(self.q.num == self.v.num)
        self.model.add(self.out.num == self.q.num)

        # head_dim
        self.model.add(self.q.shape[-1] == self.k.shape[-1])
        self.model.add(self.q.shape[-1] == self.v.shape[-1])
        # seq_k
        self.model.add(self.k.shape[-2] == self.v.shape[-2])
        # output
        self.model.add(self.out.shape[-2] == self.q.shape[-2])
        self.model.add(self.out.shape[-1] == self.q.shape[-1])
        # batch/head dims
        for i in range(MAX_DIM - 2):
            self.model.add(self.out.shape[i] == self.q.shape[i])
            self.model.add(self.q.shape[i] == self.k.shape[i])
            self.model.add(self.q.shape[i] == self.v.shape[i])

        self.flop_product = model.new_int_var(1, MAX_SIZE_PRODUCT, f'sdpa_flop_{self.out.id}')
        self.model.add_multiplication_equality(
            self.flop_product, [self.out.size, self.k.shape[-2]]
        )

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = "
            f"torch.nn.functional.scaled_dot_product_attention("
            f"{tensor_names[self.q.id]}, "
            f"{tensor_names[self.k.id]}, "
            f"{tensor_names[self.v.id]})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 4 * self.flop_product


class CumProd(UnaryOpWithDim):
    torch_func = "torch.cumprod"
    flop_multiplier = 1

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.in1.id]} = torch.clamp({tensor_names[self.in1.id]}, -1.0, 1.0)\n"
            f"    {tensor_names[self.out.id]} = torch.cumprod("
            f"{tensor_names[self.in1.id]}, "
            f"dim={self.resolved_params['dim']})"
        )

class MaskedFill(BasicOp):
    torch_func = "torch.Tensor.masked_fill"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 2, "MaskedFill requires input and mask"
        self.in1, self.mask = ins

        self.model.add(self.out.num == self.in1.num)
        self.model.add(self.mask.num <= self.in1.num)
        for i in range(MAX_DIM):
            mask_eq  = model.new_bool_var(f'mask_eq_{self.out.id}_{i}')
            mask_one = model.new_bool_var(f'mask_one_{self.out.id}_{i}')
            self.model.add(self.mask.shape[i] == self.in1.shape[i]).only_enforce_if(mask_eq)
            self.model.add(self.mask.shape[i] != self.in1.shape[i]).only_enforce_if(~mask_eq)
            self.model.add(self.mask.shape[i] == 1).only_enforce_if(mask_one)
            self.model.add(self.mask.shape[i] != 1).only_enforce_if(~mask_one)
            self.model.add_bool_or([mask_eq, mask_one])
            self.model.add(self.out.shape[i] == self.in1.shape[i])

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.mask.id]} = {tensor_names[self.mask.id]}.to(torch.bool)\n"
            f"    {tensor_names[self.out.id]} = "
            f"{tensor_names[self.in1.id]}.masked_fill("
            f"{tensor_names[self.mask.id]}, 0.0)"
        )

    def flop(self) -> cp_model.LinearExpr:
        return self.out.size


# ── Embedding ─────────────────────────────────────────────────────────────────

class Embedding(BasicOp):
    torch_func = "torch.nn.functional.embedding"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 2, "Embedding requires input (indices) and weight"
        self.in1, self.weight = ins

        self.model.add(self.weight.num == 2)
        self.model.add(self.in1.num >= 1)
        self.model.add(self.out.num == self.in1.num + 1)
        for i in range(MAX_DIM - 1):
            self.model.add(self.out.shape[i] == self.in1.shape[i + 1])
        self.model.add(self.out.shape[-1] == self.weight.shape[-1])

    def render(self, tensor_names: Dict[int, str]) -> str:
        num_emb = self.weight.shape[-2]
        return (
            f"    {tensor_names[self.in1.id]} = {tensor_names[self.in1.id]}.to(torch.int64)\n"
            f"    {tensor_names[self.in1.id]} = torch.clamp({tensor_names[self.in1.id]}, 0, {num_emb - 1})\n"
            f"    {tensor_names[self.out.id]} = torch.nn.functional.embedding("
            f"{tensor_names[self.in1.id]}, {tensor_names[self.weight.id]})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0  # pure table lookup


# ── Pad ───────────────────────────────────────────────────────────────────────

class Pad(BasicOp):
    torch_func = "torch.nn.functional.pad"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Pad requires a single input"
        self.in1 = ins[0]
        self.model.add(self.out.num == self.in1.num)

        self.params["pad_left"]  = model.new_int_var(MIN_KERNEL_SIZE, MAX_KERNEL_SIZE, f'pad_left_{self.out.id}')
        self.params["pad_right"] = model.new_int_var(MIN_KERNEL_SIZE, MAX_KERNEL_SIZE, f'pad_right_{self.out.id}')

        for i in range(MAX_DIM - 1):
            self.model.add(self.out.shape[i] == self.in1.shape[i])
        self.model.add(
            self.out.shape[-1] ==
            self.in1.shape[-1] + self.params["pad_left"] + self.params["pad_right"]
        )

    def render(self, tensor_names: Dict[int, str]) -> str:
        l = self.resolved_params["pad_left"]
        r = self.resolved_params["pad_right"]
        return (
            f"    {tensor_names[self.out.id]} = torch.nn.functional.pad("
            f"{tensor_names[self.in1.id]}, ({l}, {r}))"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class BitwiseNot(UnaryOp):
    torch_func = "torch.bitwise_not"
    flop_multiplier = 1

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.in1.id]} = {tensor_names[self.in1.id]}.to(torch.bool)\n"
            f"    {tensor_names[self.out.id]} = torch.bitwise_not({tensor_names[self.in1.id]})\n"
            f"    {tensor_names[self.out.id]} = {tensor_names[self.out.id]}.to(torch.float32)"
        )

class Clone(UnaryOp):
    torch_func = "torch.Tensor.clone"
    flop_multiplier = 0

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = "
            f"{tensor_names[self.in1.id]}.clone()"
        )

class RSubScalar(UnaryOp):
    torch_func = "torch.sub"
    flop_multiplier = 1

    def render(self, tensor_names: Dict[int, str]) -> str:
        value = random.uniform(-5.0, 5.0)
        return (
            f"    {tensor_names[self.out.id]} = torch.sub({value:.1f}, {tensor_names[self.in1.id]})"
        )

class AllDim(ReduceOp):
    torch_func = "torch.all"

    def flop(self) -> cp_model.LinearExpr:
        return self.in1.size
    
    def render(self, tensor_names: Dict[int, str]) -> str:
        args = tensor_names[self.in1.id]
        kwargs = self.render_kwargs()
        line = f"    {tensor_names[self.out.id]} = torch.all({args}"
        if kwargs:
            line += f", {kwargs}"
        line += ")\n"
        line += f"    {tensor_names[self.out.id]} = {tensor_names[self.out.id]}.to(torch.float32)"
        return line

class Detach(UnaryOp):
    torch_func = "torch.Tensor.detach"
    flop_multiplier = 0

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = "
            f"{tensor_names[self.in1.id]}.detach()"
        )

class Unfold(BasicOp):
    torch_func = "torch.Tensor.unfold"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Unfold requires a single input"
        self.in1 = ins[0]
        self.model.add(self.in1.num >= 1)
        self.model.add(self.out.num == self.in1.num + 1)

        self.params["dim"]  = model.new_int_var(0, MAX_DIM - 1, f'dim_{self.out.id}')
        self.params["size"] = model.new_int_var(MIN_KERNEL_SIZE, MAX_KERNEL_SIZE, f'size_{self.out.id}')
        self.params["step"] = model.new_int_var(1, MAX_KERNEL_SIZE, f'step_{self.out.id}')
        self.model.add(self.params["dim"] < self.in1.num)

        for i in range(1, MAX_DIM):
            is_unfold_dim = model.new_bool_var(f'is_unfold_dim_{self.out.id}_{i}')
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num == i
            ).only_enforce_if(is_unfold_dim)
            self.model.add(
                self.params["dim"] + MAX_DIM - self.in1.num != i
            ).only_enforce_if(~is_unfold_dim)

            # non-unfolded dims copy through (shifted by 0, since new dim is appended at end)
            self.model.add(self.out.shape[i - 1] == self.in1.shape[i]).only_enforce_if(~is_unfold_dim)

            # unfolded dim: out.shape[i] = (in.shape[i] - size) // step + 1
            numerator = model.new_int_var(0, MAX_SIZE, f'unfold_num_{self.out.id}_{i}')
            div       = model.new_int_var(0, MAX_SIZE, f'unfold_div_{self.out.id}_{i}')
            self.model.add(
                numerator == self.in1.shape[i] - self.params["size"]
            ).only_enforce_if(is_unfold_dim)
            self.model.add_division_equality(div, numerator, self.params["step"])
            self.model.add(self.out.shape[i - 1] == div + 1).only_enforce_if(is_unfold_dim)
            # ensure in.shape[dim] >= size
            self.model.add(
                self.in1.shape[i] >= self.params["size"]
            ).only_enforce_if(is_unfold_dim)

        # last dim of output is size
        self.model.add(self.out.shape[-1] == self.params["size"])

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = "
            f"{tensor_names[self.in1.id]}.unfold("
            f"{self.resolved_params['dim']}, "
            f"{self.resolved_params['size']}, "
            f"{self.resolved_params['step']})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0


class IndexTensor(BasicOp):
    torch_func = "torch.index_select"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 2, "IndexTensor requires input and one index tensor"
        self.in1 = ins[0]
        self.index = ins[1]
        self.model.add(self.in1.num >= 1)
        self.model.add(self.index.num <= 1)
        self.model.add(self.out.num == self.index.num + self.in1.num - 1)

        for i in range(MAX_DIM):
            is_input_dim = model.new_bool_var(f'is_input_dim_{self.out.id}_{i}')
            self.model.add(i >= MAX_DIM - self.in1.num + 1).only_enforce_if(is_input_dim)
            self.model.add(i <  MAX_DIM - self.in1.num + 1).only_enforce_if(~is_input_dim)
            self.model.add(self.out.shape[i] == self.in1.shape[i]).only_enforce_if(is_input_dim)

            for j in range(MAX_DIM):
                is_index_dim = model.new_bool_var(f'is_index_dim_{self.out.id}_{i}_{j}')
                self.model.add(i + self.in1.num - 1 == j).only_enforce_if(is_index_dim)
                self.model.add(i + self.in1.num - 1 != j).only_enforce_if(~is_index_dim)
                self.model.add(self.out.shape[i] == self.index.shape[j]).only_enforce_if(is_index_dim)

    def render(self, tensor_names: Dict[int, str]) -> str:
        dim_size = self.in1.shape[0]
        return (
            f"    {tensor_names[self.index.id]} = {tensor_names[self.index.id]}.to(torch.int64)\n"
            f"    {tensor_names[self.index.id]} = torch.clamp({tensor_names[self.index.id]}, 0, {dim_size - 1})\n"
            f"    {tensor_names[self.out.id]} = torch.index_select({tensor_names[self.in1.id]}, 0, {tensor_names[self.index.id]})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class KLDiv(BasicOp):
    torch_func = "torch.nn.functional.kl_div"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 2, "KLDiv requires input and target"
        self.in1, self.target = ins

        self.model.add(self.in1.num == self.target.num)
        for i in range(MAX_DIM):
            self.model.add(self.in1.shape[i] == self.target.shape[i])

        # scalar output
        self.model.add(self.out.num == 0)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.in1.id]} = torch.log_softmax({tensor_names[self.in1.id]}, dim=-1)\n"
            f"    {tensor_names[self.target.id]} = torch.softmax({tensor_names[self.target.id]}, dim=-1)\n"
            f"    {tensor_names[self.out.id]} = torch.nn.functional.kl_div("
            f"{tensor_names[self.in1.id]}, {tensor_names[self.target.id]}, 2)"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 5 * self.in1.size

class BroadcastTensors(BasicOp):
    torch_func = "torch.broadcast_tensors"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) >= 2, "BroadcastTensors requires at least 2 inputs"

        # all inputs must have same num after broadcast
        # broadcast shape: max of all input nums
        broadcast_num = model.new_int_var(1, MAX_DIM, f'broadcast_num_{self.out.id}')
        self.model.add_max_equality(broadcast_num, [e.num for e in ins])

        # broadcast shape for each dim: max of all input shapes at that dim
        # each input dim must be 1 or equal to the broadcast dim
        broadcast_shape = []
        for i in range(MAX_DIM):
            bcast_dim = model.new_int_var(1, MAX_SIZE, f'bcast_dim_{self.out.id}_{i}')
            self.model.add_max_equality(bcast_dim, [e.shape[i] for e in ins])
            broadcast_shape.append(bcast_dim)

            for e in ins:
                is_one = model.new_bool_var(f'is_one_{self.out.id}_{i}_{e.id}')
                self.model.add(e.shape[i] == 1).only_enforce_if(is_one)
                self.model.add(e.shape[i] != 1).only_enforce_if(~is_one)
                self.model.add(e.shape[i] == bcast_dim).only_enforce_if(~is_one)

        # each output edge has the broadcast shape
        out_edges = []
        for k, e in enumerate(ins):
            out_edge = Edge(model, dtype=e.dtype)
            self.model.add(out_edge.num == broadcast_num)
            for i in range(MAX_DIM):
                self.model.add(out_edge.shape[i] == broadcast_shape[i])
            out_edges.append(out_edge)

        self.outs = out_edges
        self.out = self.outs[0]

    def render(self, tensor_names: Dict[int, str]) -> str:
        target = ', '.join([tensor_names[_out.id] for _out in self.outs])
        input_names = ", ".join(tensor_names[e.id] for e in self.ins)
        return (
            f"    {target} = torch.broadcast_tensors({input_names})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class SmoothL1Loss(BasicOp):
    torch_func = "torch.nn.functional.smooth_l1_loss"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 2, "SmoothL1Loss requires input and target"
        self.in1, self.target = ins

        self.model.add(self.in1.num == self.target.num)
        for i in range(MAX_DIM):
            self.model.add(self.in1.shape[i] == self.target.shape[i])

        # scalar output
        self.model.add(self.out.num == 0)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = torch.nn.functional.smooth_l1_loss("
            f"{tensor_names[self.in1.id]}, "
            f"{tensor_names[self.target.id]})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 3 * self.in1.size

class Diag(BasicOp):
    torch_func = "torch.diag"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 1, "Diag requires a single input"
        self.in1 = ins[0]
        self.model.add(self.in1.num == 1)
        self.model.add(self.out.num == 2)
        self.model.add(self.out.shape[-2] == self.in1.shape[-1])
        self.model.add(self.out.shape[-1] == self.in1.shape[-1])

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = torch.diag("
            f"{tensor_names[self.in1.id]})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 0

class TripletMarginLoss(BasicOp):
    torch_func = "torch.nn.functional.triplet_margin_loss"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 3, "TripletMarginLoss requires anchor, positive, and negative"
        self.anchor, self.positive, self.negative = ins

        # all inputs must have same shape
        for e in [self.positive, self.negative]:
            self.model.add(e.num == self.anchor.num)
            for i in range(MAX_DIM):
                self.model.add(e.shape[i] == self.anchor.shape[i])

        # scalar output
        self.model.add(self.out.num == 0)

    def render(self, tensor_names: Dict[int, str]) -> str:
        return (
            f"    {tensor_names[self.out.id]} = torch.nn.functional.triplet_margin_loss("
            f"{tensor_names[self.anchor.id]}, "
            f"{tensor_names[self.positive.id]}, "
            f"{tensor_names[self.negative.id]})"
        )

    def flop(self) -> cp_model.LinearExpr:
        # dist(a,p) + dist(a,n) + margin + clamp = ~5 ops per element
        return 5 * self.anchor.size

class CrossEntropyLoss(BasicOp):
    torch_func = "torch.nn.functional.cross_entropy"
    def __init__(self, model, ins: List[Edge]):
        super().__init__(model, ins)
        assert len(ins) == 2, "CrossEntropyLoss requires input and target"
        self.in1, self.target = ins

        # input must be at least 2D (N, C)
        self.model.add(self.in1.num >= 2)
        # target has one fewer dim than input (no class dim)
        self.model.add(self.target.num == self.in1.num - 1)

        # batch dim must match
        for i in range(MAX_DIM):
            is_batch_in1 = model.new_bool_var(f'is_batch_in1_{self.out.id}_{i}')
            self.model.add(MAX_DIM - self.in1.num == i).only_enforce_if(is_batch_in1)
            self.model.add(MAX_DIM - self.in1.num != i).only_enforce_if(~is_batch_in1)
            if i < MAX_DIM - 1:
                self.model.add(self.in1.shape[i] == self.target.shape[i + 1]).only_enforce_if(is_batch_in1)


        # spatial dims must match (all dims except batch and class)
        for i in range(MAX_DIM):
            is_spatial = model.new_bool_var(f'is_spatial_{self.out.id}_{i}')
            self.model.add(i >= MAX_DIM - self.in1.num + 2).only_enforce_if(is_spatial)
            self.model.add(i < MAX_DIM - self.in1.num + 2).only_enforce_if(~is_spatial)
            self.model.add(self.in1.shape[i] == self.target.shape[i]).only_enforce_if(is_spatial)

        # scalar output
        self.model.add(self.out.num == 0)

    def render(self, tensor_names: Dict[int, str]) -> str:
        # in1.shape and in1.num are resolved integers after determine_shape
        num_classes = self.in1.shape[-(self.in1.num - 1)]
        return (
            f"    {tensor_names[self.target.id]} = {tensor_names[self.target.id]}.to(torch.int64)\n"
            f"    {tensor_names[self.target.id]} = torch.clamp({tensor_names[self.target.id]}, 0, {num_classes - 1})\n"
            f"    {tensor_names[self.out.id]} = torch.nn.functional.cross_entropy("
            f"{tensor_names[self.in1.id]}, {tensor_names[self.target.id]})"
        )

    def flop(self) -> cp_model.LinearExpr:
        return 5 * self.in1.size