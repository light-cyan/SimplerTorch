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
Standard parameter semantics and usage examples are covered in the [Tutorial](tutorial.md); this section highlights runtime boundary constraints and common pitfalls.

### Shared Axis Size-`1` Rejection
Across binary operators, `where`, and `contract` free-axis alignment ([Tutorial §5](tutorial.md#5-operators-and-name-aligned-broadcasting)), a shared axis with length `1` on one operand and `N > 1` on another raises `ValueError` instead of implicitly broadcasting. To broadcast along that dimension, eliminate the axis on one side first (via single-point indexing `A[0]` or reduction) or bind the two dimensions to distinct `Axis` names.

### `Axis` / `Axes` / `ax` Naming and Reserved Names
- Axis names must satisfy `name.isidentifier()` (no spaces, hyphens, or leading digits; whitespace in `Axes(...)` separates names).
- `Axes(...)` rejects duplicate names and names colliding with `Axes` attributes or `Sequence` methods (such as `_axes`, `count`, `index`).
- `ax` is immutable and rejects `__xxx__` dunder names or non-identifiers with `AttributeError`.

### `apply` and `via` Boundary Traps
- **`apply` prohibited keywords and `to=` restriction** ([Tutorial §7](tutorial.md#7-bridging-native-functions-and-nnmodule-apply-and-via)): Passing `keepdim`, `dim`, `dims`, or `axis` raises `ValueError` (rely on missing-axis broadcasting after reductions); `to=` is valid only when `on` is a single `Axis` and `fn` preserves total tensor rank.
- **`via` 1D `(N,)` edge contract** ([Tutorial §7](tutorial.md#7-bridging-native-functions-and-nnmodule-apply-and-via)): `fn` receives `(N, *by_sizes)` and must return `ndim == 1 + len(to_axes)` with leading size `N` (`ValueError` otherwise). In particular, `by=()` passes a 1D `(N,)` tensor and `to=()` requires a 1D `(N,)` output rather than a 0D scalar.

### Multi-Operand `contract`, `cat`, and `where` Pitfalls
- **Shared axis holder count in `contract`** ([Tutorial §6](tutorial.md#6-contraction-concatenation-and-conditional-selection)): When 2+ operands are passed, a shared axis `over=D` must appear in at least 2 operands (`ValueError` if held by only one; sum a single tensor separately via `contract(x, over=D)` or `x.apply(torch.sum, on=D)`).
- **`AxisPair` arity and `skip` rules**: In `contract`, every `AxisPair` must match `len(operands)` with at least 2 real `Axis` entries (pad non-participating positions with `& storch.skip`); in `cat`, `AxisPair` forbids `storch.skip` and requires `to=`.
- **Strict `torch.bool` mask in `where`**: Integer or floating-point `cond` tensors raise `TypeError`; convert masks to `torch.bool` explicitly.

### Comparison Operators `==`, `!=`, and Unhashability
Comparing a `NamedTensor` with another `NamedTensor`, a `(torch.Tensor, axes)` tuple, or a Python scalar via `==` / `!=` returns an elementwise `torch.bool` `NamedTensor`. For unsupported types, `NamedTensor` returns `NotImplemented`, allowing Python to try the other operand's comparison method first and falling back to standard object identity only when neither handles it (e.g., `x == None` is `False`, `x != None` is `True`). Because `==` is overloaded, `NamedTensor` instances are unhashable and cannot be used as `dict` keys or stored in a `set`.
