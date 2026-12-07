# Compilation, Autograd, and Caveats
English | [简体中文](../zh/compile-and-caveats.md)

This document summarizes key guidelines and common pitfalls when using `simpler-torch` with `torch.compile`, `autograd`, performance trade-offs, and API boundary constraints.


## 1. Guidelines for `torch.compile(fullgraph=True, dynamic=True)`

### Use Native `torch.Tensor` at Compilation Boundaries
Call `storch.bind(raw, ...)` at the entry of a compiled function or `nn.Module.forward`, and call `.tensor(*axes)` at the exit to return a native `torch.Tensor`:

```python
import torch
import simpler_torch as storch


def forward_fn(x_raw: torch.Tensor, w_raw: torch.Tensor) -> torch.Tensor:
    B, L, E, Out = storch.Axes("B L E Out")
    x = storch.bind(x_raw, B, L, E)
    y = storch.contract(x, (w_raw, [E, Out]), over=E)
    return y.tensor(B, L, Out)


compiled = torch.compile(forward_fn, fullgraph=True, dynamic=True)
```

### Local `Axis`, `Axes`, and `ax` Usage Inside Compiled Functions
`Axis` and `AxisPair` are globally interned by name and constant-folded during tracing. Writing `B, L, E = storch.Axes("B L E")` or accessing `ax.B` inside a compiled function neither causes graph breaks nor triggers recompilation.

### Fullgraph Capture vs. Cross-Shape Graph Reuse
Under `torch.compile(..., fullgraph=True, dynamic=True)`, `NamedTensor.__getitem__` implements negative-step slicing (such as `x[L[::-1]]`, `x[L[8:2:-2]]`, `x[L[-1:-5:-2]]`) via branchless symbolic bound conversion and flipping. Distinguish **fullgraph capture (no graph breaks)** from **reusing a single compiled graph across shapes**: regular non-empty dynamic shape changes reuse the same compiled graph, while crossing 0/1 specializations or slice outputs of length 0/1 may still trigger a small number of recompilations under PyTorch's `dynamic=True` guard rules—all while maintaining fullgraph capture. The project's dynamic fullgraph test suite is verified on the `aot_eager` backend.

### Patterns That Cause Graph Breaks or Tracing Failures
- **Avoid tensor-driven Python control flow**: Using a `NamedTensor` directly in `if` / `while` (invoking `bool(x)`) or branching in Python on a scalar extracted via `.item()` breaks fullgraph capture; use `storch.where(cond, a, b)` for conditional selection instead. Whether a standalone `.item()` call can be captured in a fullgraph depends on subsequent usage and compiler settings, so avoid scalar synchronization inside compiled regions whenever possible.
- **Preserve symbolic shape chains**: Dynamic lengths retrieved via `x.shape[L]` can be passed directly into `torch.arange`, slice bounds, or arithmetic expressions; avoid forcing them into plain Python scalars mid-graph and triggering value specialization.


## 2. Autograd, Determinism, and Performance Trade-offs
- **Full PyTorch autograd support**: `bind`, `.tensor(*axes)`, `.detach()`, `.clone()`, `.to(...)`, `[]` (including positive/negative-step slicing and `src: dst` renaming, swapping, axis splitting, merging, and local regrouping), `contract`, `cat`, `stack`, `unbind`, `where`, `apply`, `via`, and operators all map directly to native PyTorch ops, so gradients for differentiable operations flow cleanly back to input tensors and `nn.Module` parameters.
- **Deterministic execution for unordered collections**: Passing unordered containers (`set`, `frozenset`) to `contract(..., over=...)` or `apply(..., on=...)` deterministically orders the underlying `torch.einsum` specification or `dim` list, ensuring consistent computation graphs across runs and tracing.
- **Eager-mode Python dispatch overhead**: Every operation validates axis sets and constructs a new `NamedTensor` wrapper. For models with many small tensors and fine-grained ops, eager mode adds CPU dispatch overhead; when captured with `torch.compile`, axis-name validation and bookkeeping resolve during tracing.
- **Contiguity and implicit memory copies**: Name-based alignment (binary broadcasting alignment, `via` trailing-axis reordering, `.tensor(*axes)` ordered export) may trigger `permute` and subsequent contiguity copies. `.tensor(*axes)` exports the requested axis order; when a downstream custom kernel such as FlashAttention or Triton requires contiguous strides, call `.contiguous()` explicitly at the native boundary.


## 3. API Constraints and Common Pitfalls

### Shared Axis Names Refuse Size-`1` Implicit Broadcasting
In binary operations, `where`, and free-axis alignment in `contract`, shared axis names must have identical lengths: `1` vs `1` is valid, `1` vs `N > 1` raises `ValueError`, and an axis present on only one side broadcasts automatically. To broadcast along a dimension, ensure that only one operand holds that axis (e.g., eliminate it via single-point indexing `A[0]` or reduction, or distinguish the two dimensions with different `Axis` names).

### `Axis` / `Axes` / `ax` Naming and Reserved Names
- Each individual axis name must satisfy `name.isidentifier()`—it cannot contain spaces, hyphens, or leading digits (whitespace inside `Axes(...)` strings acts as the name separator).
- A single `Axes(...)` call cannot contain duplicate names, nor names colliding with `Axes` attributes or `Sequence` methods (such as `_axes`, `count`, `index`).
- `ax.<name>` skips `__xxx__` dunder attributes and requires a valid identifier; `ax` itself is immutable (invalid attribute reads, assignments, or deletions raise `AttributeError`).

### Prohibited Arguments and Constraints in `apply`
- Passing `keepdim`, `dim`, `dims`, or `axis` as keyword arguments to `x.apply(fn, ...)` raises `ValueError`; after a reduction, rely on automatic missing-axis broadcasting to combine with the original tensor.
- `to` is only allowed when `on` is a single `Axis` and `fn` preserves total tensor rank (e.g., `vals, idxs = scores.apply(torch.topk, 3, on=S, to=TopK)`).
- When `on` is omitted, `apply` treats `fn` as an elementwise shape-preserving transform and requires the output shape to match the input shape exactly.

```python
# Reduction drops L; subtracting broadcasts automatically over missing L
centered = x - x.apply(torch.mean, on=L)
```

### Leading Batch Flattening and Shape Contract in `via`
Before calling `fn`, `x.via(fn, *args, by=(), to=None, **kwargs)` flattens all free axes outside `by` into a single leading dimension `N` (`N = 1` when there are no free axes) and passes a tensor of shape `(N, *by_sizes)` to `fn` (1D `(N,)` when `by=()`). On return, the output must have `ndim == 1 + len(to_axes)` and leading size `N` (1D `(N,)` when `to=()`), after which the leading dimension is unflattened back into the original free axes and the trailing dimensions are bound in order to `to_axes` (`to=None` reuses `by`). Outputs violating this contract raise `ValueError`.

### `contract` and `cat` Argument Rules
- `over` is a required keyword argument in `contract(*operands, over=...)`; pass an empty iterable (such as `over=()`) when no axes are contracted. For two-tensor Hadamard or cross-axis outer products, prefer `*`.
- In multi-operand `contract`, a shared axis `over=D` must appear in at least 2 operands (if only one operand holds `D`, `ValueError` is raised; for single-tensor summation, call `contract(x, over=D)` or `x.apply(torch.sum, on=D)`).
- Every `AxisPair` in `contract` must have length strictly equal to the number of operands and contain at least 2 real `Axis` entries; for 3+ operands, non-participating positions must include `& storch.skip`.
- In `cat(*operands, on=..., to=None)`, when `on` is a cross-name `AxisPair` (such as `L_a & L_b`), `to=` is required to name the concatenated axis and `storch.skip` is not allowed.

### `where` Condition Dtype Requirement
`storch.where(cond, x, y)` strictly requires `cond.dtype is torch.bool`. Integer or floating-point masks raise `TypeError`; convert explicitly to boolean or produce the mask via comparison operators.

### Comparison Operators `==`, `!=`, and Unhashability
Comparing a `NamedTensor` with another `NamedTensor`, a `(torch.Tensor, axes)` tuple, or a Python scalar via `==` / `!=` returns an elementwise `torch.bool` `NamedTensor`. For unsupported types, `NamedTensor` returns `NotImplemented`, allowing Python to try the other operand's comparison method first and falling back to standard object identity only when neither handles it (e.g., `x == None` is `False`, `x != None` is `True`). Because `==` is overloaded, `NamedTensor` instances are unhashable and cannot be used as `dict` keys or stored in a `set`.
