# simpler-torch Tutorial
English | [简体中文](../zh/tutorial.md)

This tutorial walks through `simpler-torch` from core concepts to an end-to-end example. All examples use `import simpler_torch as storch` (you can also use `from simpler_torch import ...` as preferred).


## 1. Declaring Axes Across Scopes
In `simpler-torch`, every tensor dimension is uniquely identified by an immutable `Axis` object. `Axis` instances are globally interned by name, so the same axis name refers to the exact same object across functions, classes, and modules without passing axis objects around:

```python
import simpler_torch as storch
from simpler_torch import ax

# 1. String-free shorthand: ax.<name> is equivalent to storch.Axis("<name>")
assert ax.B is storch.Axis("B")

# 2. Batch declaration: accepts whitespace-separated strings, multiple arguments, or both
L, S, H, D = storch.Axes("L S", "H", "D")
assert L is storch.Axis("L") is ax.L

# 3. Axes implements Sequence[Axis] and an attribute namespace (indexing, slicing, len(), and attributes)
dims = storch.Axes("B L E")
assert len(dims) == 3 and dims[:2] == (dims.B, dims.L)
```

Axis names must be valid Python identifiers; `ax.<name>` skips `__xxx__` dunder attributes (raising `AttributeError`) and is convenient when writing expressions or default function arguments without unpacking names upfront.


## 2. Boundary Ordering: Binding, Metadata, and Export

### Entry Binding: `bind`, `NamedTensor`, and Lightweight Tuples
Use `storch.bind(tensor, *axes)` or `storch.NamedTensor(tensor, *axes)` at the entry boundary to wrap a native `torch.Tensor` into a `NamedTensor`. Axes can be passed as variadic arguments or as a single ordered sequence (`list`, `tuple`, or `Axes`). A 0-D scalar tensor takes zero axes (`storch.bind(scalar)`). Construction validates that the number of axes matches `tensor.ndim` and that no axis name is duplicated within a single tensor.

In top-level functions (`contract`, `cat`, `stack`, `unbind`, `where`) and binary operators, you can also pass a lightweight `(tensor, axes)` tuple (such as `(w_q, [In, Out])`) directly without an explicit `bind` call:

```python
import torch
import simpler_torch as storch

B, L, E = storch.Axes("B L E")
x_raw = torch.randn(2, 6, 32)
x = storch.bind(x_raw, B, L, E)
y = storch.bind(x_raw, [B, L, E])
s = storch.bind(torch.tensor(3.14))
```

### Metadata Properties and Scalar Interface
`NamedTensor` exposes set- and dict-oriented dimension metadata alongside standard tensor properties:
- `x.axes`: Returns `frozenset[Axis]` representing the set of axes currently held by `x`.
- `x.shape`: Returns `dict[Axis, int]`, allowing length lookup by name via `x.shape[E]`.
- `x.ndim`, `x.dtype`, `x.device`: Match the underlying `torch.Tensor`.
- `x.item()`, `bool(x)`: Delegate to the underlying tensor for extracting a Python scalar or boolean from a single-element tensor.

### Axis-Preserving Lifecycle Methods: `.detach()`, `.clone()`, and `.to()`
`NamedTensor` provides three order-independent, functional lifecycle methods that return a new `NamedTensor` preserving the original axis set and shape:
- `x.detach()`: Detaches from the autograd graph while preserving the axis mapping.
- `x.clone()`: Creates an independent storage copy while preserving the axis mapping and gradient flow.
- `x.to(...)`: Delegates to the underlying `torch.Tensor.to(...)` for device and dtype conversions (supporting `dtype`, `device`, `non_blocking`, `copy`, and target tensors); when the first positional argument or the native `tensor=` keyword argument is a `NamedTensor`, it is automatically unwrapped (e.g., `mask.to(x)` or `mask.to(tensor=x)`).

```python
x_fp32 = x.to(torch.float32)       # Convert dtype while preserving axes
mask_aligned = mask.to(x_fp32)     # Align device and dtype to another NamedTensor
stop_grad = x.detach()             # Cut gradient tracking
copied = x.clone()                 # Independent copy
```

### Exit Ordering: `.tensor(*axes)`
When returning a native `torch.Tensor` or interfacing with multi-input/multi-state black-box modules such as `nn.LSTM`, call `.tensor(*axes)` (or `.tensor([B, L, E])`, or `.tensor()` for 0-D scalars) to specify the target dimension order. The library verifies an exact 1-to-1 axis set match, permutes to the target order, and returns a native `torch.Tensor`:

```python
raw_ble = x.tensor(B, L, E)   # shape: (2, 6, 32)
raw_lbe = x.tensor(L, B, E)   # shape: (6, 2, 32)
```


## 3. Core Mental Model: Four Keyword Arguments
Every axis operation in `simpler-torch` centers on four keyword arguments with distinct responsibilities:

| Keyword | Semantics | Argument Form | Applicable APIs |
| :--- | :--- | :--- | :--- |
| `over=` | Indices summed/contracted and eliminated across operands | Unordered items: `Axis`, operand-position-aligned `AxisPair`, or any `Iterable` | `contract` |
| `on=` | Existing axes on which to transform, reduce, concatenate, or unbind | `apply`: `Axis` or unordered `Iterable[Axis]`; `cat`: `Axis` or operand-position-aligned `AxisPair`; `unbind`: single `Axis` | `apply`, `cat`, `unbind` |
| `by=` | Source axis sequence whose memory ordering matters | Ordered (`Axis` or `Sequence[Axis]`) | `via` |
| `to=` | Target axis names for newly created or rebound outputs | Target axis or ordered sequence | `cat`, `stack`, `apply`, `via` |

One rule of thumb covers everything: **use `over=` / `on=` when order does not matter, `by=` when physical ordering matters, and `to=` to name output axes**. For example, `via(conv, by=(C_in, H, W), to=(C_out, H, W))` does not require knowing where those three axes currently sit in the input tensor—you simply list them in the trailing slot order expected by the target module; meanwhile, single-tensor per-axis indexing and structural transforms (renaming, splitting, merging, and local regrouping) are unified in the subscript syntax `x[...]`.


## 4. Per-Axis Indexing and Transforms `[]`
`NamedTensor.__getitem__` unifies single-tensor local indexing and structural reshaping in a single `[]` expression: unmentioned axes remain untouched, the order of comma-separated entries does not matter, no source axis may be specified more than once in the same call, and the output cannot contain duplicate axis names.

### Per-Axis Indexing: Slicing and Single-Point Elimination
- **Per-axis slice `A[s]`**: Supports arbitrary positive and negative steps (e.g., `x[L[:4]]`, `x[L[6:1:-2]]`) while preserving the axis name.
- **Single-point elimination `A[i]`**: Indexes by a positive or negative integer (e.g., `x[B[0]]`, `x[L[-1]]`) and removes `A` from the resulting axis set.

### Renaming, Splitting, and Merging Axes
In `simpler-torch`, structural transforms—renaming, splitting, merging, and local regrouping—are unified under the `x[src: dst]` mapping syntax (step is not accepted; tensors with size-`0` axes are supported): the left side `src` specifies the source axes (a single `Axis`, a sliced `A[s]`, or a non-empty ordered sequence such as `(H, D)` or `(H[:2], D)`; single-point elimination `A[i]` is not allowed on the left side), and the right side `dst` specifies the target axes (a single `Axis` or a non-empty ordered size mapping `Mapping[Axis, int]` such as `{H: 4, D: -1}`, with at most one `-1` for automatic size inference):

| Transform | Example | Semantics |
| :--- | :--- | :--- |
| Rename / Swap | `x[L: S]`, `attn[L: S, S: L]` | Zero-copy rebinding of source axes to target axes, including symmetric swaps in one call |
| Single-axis split | `x[E: {H: 4, D: -1}]` | Splits a single axis into multiple new axes in dict-key insertion order |
| Multi-axis merge | `x[(H, D): E]` | Flattens multiple axes into a single axis in the order given by `src` |
| Local regroup | `x[(H, D): {G: 2, D_out: -1}]` | Flattens in `src` order, then splits into new axes in `dst` key order |

Because per-axis indexing and `src: dst` mapping are orthogonal, slicing, renaming, splitting, merging, and single-point elimination compose freely within the same `[]`:

```python
B, L, S, E, H, D, G, D_out, L_in, L_tgt = storch.Axes("B L S E H D G D_out L_in L_tgt")
x = storch.bind(torch.randn(2, 8, 32), B, L, E)
attn = storch.bind(torch.randn(2, 6, 10), B, L, S)

# 1. Basic indexing and structural mapping
x_kv = x[L: S]                                              # Rename -> {B: 2, S: 8, E: 32}
attn_t = attn[L: S, S: L]                                   # Symmetric swap -> {B: 2, S: 6, L: 10}
rev = x[L[6:1:-2]]                                          # Negative-step slice -> {B: 2, L: 3, E: 32}
heads = x[E: {H: 4, D: -1}]                                 # Single-axis split -> {B: 2, L: 8, H: 4, D: 8}
merged = heads[(H, D): E]                                   # Multi-axis merge -> {B: 2, L: 8, E: 32}
regrouped = heads[(H, D): {G: 2, D_out: -1}]                # Local regroup -> {B: 2, L: 8, G: 2, D_out: 16}

# 2. Orthogonal composition: single-point elimination, slice-and-rename, and full combination in one []
sub = x[L[:4], B[0]]                                        # Slice + eliminate -> {L: 4, E: 32}
x_in = x[L[:-1]: L_in]                                      # Slice and rename -> {B: 2, L_in: 7, E: 32}
x_tgt = x[L[1:]: L_tgt]                                     # Slice and rename -> {B: 2, L_tgt: 7, E: 32}
full = heads[B[0], L[:4]: S, (H[:2], D): {G: 2, D_out: -1}] # Eliminate + slice-rename + slice-regroup -> {S: 4, G: 2, D_out: 8}
```


## 5. Operators and Name-Aligned Broadcasting
`NamedTensor` supports standard arithmetic operators (`+`, `-`, `*`, `/`, `//`, `%`, `**`, plus unary `-x`, `+x`, `abs(x)`), comparison operators (`<`, `<=`, `>`, `>=`, `==`, `!=`), and bitwise/boolean mask operators (`&`, `|`, `^`, `~`). Operands may be `NamedTensor`, `(torch.Tensor, axes)` tuples, or Python scalars (`int`, `float`, `bool`), with full forward and reflected operator support.

Binary operations between tensors follow two strict rules:
1. **Shared axis names require strict equal lengths**: Any axis present on both sides must have the exact same size—`1` vs `1` is valid, while `1` vs `N > 1` raises `ValueError` instead of implicit broadcasting.
2. **Missing axes broadcast automatically via outer product**: Any axis present on only one side is automatically unsqueezed to size `1` on the other side, and the result's axis set is the union of both sides.

With these two rules, post-reduction centering, Hadamard products, cross-axis outer products, and multidimensional mask combinations read naturally (for two-tensor Hadamard or outer products, prefer `*`):

```python
B, L, S = storch.Axes("B L S")
q_pos = storch.bind(torch.arange(6), L)
k_pos = storch.bind(torch.arange(10), S)
pad_mask = storch.bind(torch.ones(2, 10, dtype=torch.bool), B, S)

# Outer-product comparison produces {L, S} bool matrix, aligned with {B, S} -> {B, L, S}
mask = (q_pos >= k_pos) & pad_mask

# Cross-axis outer product directly with * -> {L: 6, S: 10}
outer = q_pos.apply(lambda t: t.float()) * k_pos.apply(lambda t: t.float())

# Reduction drops S; subtraction automatically broadcasts over missing S
scores = storch.bind(torch.randn(2, 6, 10), B, L, S)
centered = scores - scores.apply(torch.mean, on=S)
```


## 6. Contraction, Concatenation, and Conditional Selection

### `contract`: Shared-Axis and Cross-Name Contraction
`storch.contract(*operands, over=...)` performs tensor sum-product contraction via `torch.einsum`, with `over` as a required keyword argument:
- **Shared axis `over=D`**: Contracts and eliminates `D` across operands that hold `D` (or sums along `D` for a single operand).
- **Cross-name pairing `over=E & In`**: Builds an `AxisPair` with `&` that maps 1-to-1 to the positional `*operands`; for 3+ operands, use `storch.skip` at positions that do not participate in that pairing.
- **Unordered collections `over={...}`**: Accepts any `Iterable` (`set`, `frozenset`, `tuple`, `list`, `Axes`) mixing shared `Axis` and `AxisPair` items, including set expressions (e.g., `over=(a.axes & b.axes) - {B}`); pass an empty iterable `over=()` to retain all free axes.

```python
B, L, S, K_ax, H, D, E, In, Out = storch.Axes("B L S K H D E In Out")
x = storch.bind(torch.randn(2, 6, 32), B, L, E)
w_raw = torch.randn(32, 64)
scale_raw = torch.randn(4)

# Cross-name contraction: contract x's E with w_raw's In, then rename Out to E
proj = storch.contract(x, (w_raw, [In, Out]), over=E & In)[Out: E]

# 3-operand mixed contraction: shared axis H + cross-name pair with skip placeholder
q = storch.bind(torch.randn(2, 4, 6, 8), B, H, L, D)
k = storch.bind(torch.randn(2, 4, 10, 8), B, H, S, D)
v = storch.bind(torch.randn(2, 4, 10, 8), B, H, S, D)
scores = storch.contract(q, k, over=D)
out = storch.contract(scores, v[S: K_ax], (scale_raw, [H]), over={H, S & K_ax & storch.skip})
```

### `cat`, `stack`, and `unbind`
- `storch.cat(*operands, on=..., to=None)`: Concatenates along a shared axis `on=S` (keeping `S` by default, or rebinding via `to=S_all`) or along a cross-name pair `on=L_a & L_b, to=L` (`to` is required for `AxisPair`, and `storch.skip` is not allowed). All other axes are aligned by name and checked for equal length.
- `storch.stack(*operands, to=...)`: Verifies identical named shapes across operands, aligns by name, and stacks along a new axis `to`.
- `storch.unbind(x, on=...)` (or `x.unbind(on=...)`): Unbinds along `on` into `tuple[NamedTensor, ...]`.

```python
B, L, L_a, L_b, D, T = storch.Axes("B L L_a L_b D T")
a = storch.bind(torch.randn(2, 6, 8), B, L, D)
b = storch.bind(torch.randn(2, 8, 6), B, D, L)

stacked = storch.stack(a, b, to=T)                 # {T: 2, B: 2, L: 6, D: 8}
a_back, b_back = storch.unbind(stacked, on=T)

part1 = storch.bind(torch.randn(2, 3, 8), B, L_a, D)
part2 = storch.bind(torch.randn(2, 5, 8), B, L_b, D)
joined = storch.cat(part1, part2, on=L_a & L_b, to=L)   # {B: 2, L: 8, D: 8}
```

### `where`: Name-Aligned Conditional Selection
`storch.where(cond, x, y)` requires `cond` to have dtype `torch.bool`. `cond`, `x`, and `y` may hold different axis subsets (`x` and `y` also accept Python scalars), with automatic equal-length validation and missing-axis broadcasting:

```python
B, L, S = storch.Axes("B L S")
scores = storch.bind(torch.randn(2, 6, 10), B, L, S)
causal = storch.bind(torch.arange(6), L) >= storch.bind(torch.arange(10), S)
masked = storch.where(causal, scores, float("-inf"))
```


## 7. Bridging Native Functions and `nn.Module` (`apply` and `via`)

### `apply`: Elementwise and `dim=`-Based Functions
`x.apply(fn, *args, on=None, to=None, **kwargs)` bridges elementwise transforms, per-axis normalizations, reductions, and selection ops in `torch` and `torch.nn.functional`:
- **Without `on`**: Treats `fn` as elementwise (e.g., `F.gelu`, `torch.exp`, `F.dropout`), verifies identical output shape, and preserves all axes.
- **With `on=S` or `on={H, D}`**: Translates target axes to underlying `dim=` indices for `fn`. Shape-preserving or single-axis-resizing functions keep their axis names; rank-reducing functions automatically drop the `on` axes (rely on missing-axis broadcasting afterward—do not pass `keepdim`).
- **Single-axis `on` with `to`**: Renames the corresponding axis to `to` for rank-preserving functions (such as `torch.topk`).
- **Automatic tuple wrapping**: When `fn` returns `tuple[torch.Tensor, ...]` (e.g., `torch.topk`, `torch.max`, `torch.sort`), each tensor is wrapped into `tuple[NamedTensor, ...]`.

```python
import torch.nn.functional as F

B, L, S, TopK = storch.Axes("B L S TopK")
scores = storch.bind(torch.randn(2, 6, 10), B, L, S)

probs = scores.apply(F.softmax, on=S)
pooled = probs.apply(torch.mean, on=probs.axes - {B})       # {B: 2}
vals, idxs = probs.apply(torch.topk, 3, on=S, to=TopK)      # ({B, L, TopK}, {B, L, TopK})
```

### `via`: Non-Invasive Bridge for `nn.Module` and Trailing-Dimension Ops
Most `torch.nn.Module` layers (`nn.Linear`, `nn.LayerNorm`, `nn.Embedding`, `nn.Conv2d`, `nn.GroupNorm`, etc.) do not accept a `dim=` argument and instead act on trailing dimensions after leading batch dimensions. `x.via(fn, *args, by=(), to=None, **kwargs)` calls native module instances directly, keeping module structure and `state_dict` keys untouched:
- All free axes outside `by` are flattened into a single leading batch dimension `N` (`N = 1` if there are no free axes), and `by` axes are placed at the end as `(N, *by_sizes)` before calling `fn`.
- After `fn` returns, the leading dimension `N` is unflattened back into the original free axes and the trailing dimensions are bound in order to `to` (`to=None` reuses `by`; pass `to=()` if trailing axes are reduced away). Tuple outputs are automatically wrapped into `tuple[NamedTensor, ...]`.

```python
import torch.nn as nn

B, T, L, E, F_ax, C_in, C_out, H, W = storch.Axes("B T L E F C_in C_out H W")

# 1. Trailing-axis append (default by=()) and single-axis layers: Embedding -> LayerNorm -> Linear
emb = nn.Embedding(100, 32)
ln = nn.LayerNorm(32)
fc = nn.Linear(32, 64)
tokens = storch.bind(torch.randint(0, 100, (2, 6)), B, L)
h = tokens.via(emb, to=E).via(ln, by=E).via(fc, by=E, to=F_ax)   # {B: 2, L: 6, F: 64}

# 2. Multi-dim trailing slots: Conv2d expects 4D (N, C, H, W); free axes {B, T} flatten and restore automatically
conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
video = storch.bind(torch.randn(2, 5, 3, 16, 16), B, T, C_in, H, W)
feat = video.via(conv, by=(C_in, H, W), to=(C_out, H, W))       # {B: 2, T: 5, C_out: 16, H: 16, W: 16}
```


## 8. End-to-End Example: 5D GQA with FlashAttention-Style KV Cache
The example below combines `NamedMLP` (native `state_dict`, zero wrapper layers), 5D Grouped-Query Attention (GQA), FlashAttention-style `(B, S_cache, H_kv, D)` KV Cache concatenation, batched position-bias slicing, outer-product causal masking, and ordered exit:

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import simpler_torch as storch


class NamedMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: storch.NamedTensor) -> storch.NamedTensor:
        E, F_ax = storch.Axes("E F")
        h = x.via(self.ln, by=E).via(self.fc1, by=E, to=F_ax).apply(F.gelu).via(self.fc2, by=F_ax, to=E)
        return x + h


def attention_step_gqa(
    x_raw: torch.Tensor,            # (B, L, E)
    w_q: torch.Tensor,              # (E, H_kv * G * D)
    w_k: torch.Tensor,              # (E, H_kv * D)
    w_v: torch.Tensor,              # (E, H_kv * D)
    k_cache_raw: torch.Tensor,      # (B, S_cache, H_kv, D)
    v_cache_raw: torch.Tensor,      # (B, S_cache, H_kv, D)
    bias_raw: torch.Tensor,         # (B, max_L, max_S), full-context preallocated bias indexed by absolute query positions (max_L/max_S >= S_cache + L)
    mlp: NamedMLP,
) -> torch.Tensor:
    B, L, S, H_kv, G, D, E, In, Out = storch.Axes("B L S H_kv G D E In Out")

    x = storch.bind(x_raw, B, L, E)
    x_kv = x[L: S]

    Q = storch.contract(x, (w_q, [In, Out]), over=E & In)[Out: {H_kv: 2, G: 4, D: -1}]
    K_new = storch.contract(x_kv, (w_k, [In, Out]), over=E & In)[Out: {H_kv: 2, D: -1}]
    V_new = storch.contract(x_kv, (w_v, [In, Out]), over=E & In)[Out: {H_kv: 2, D: -1}]

    K = storch.cat((k_cache_raw, [B, S, H_kv, D]), K_new, on=S)
    V = storch.cat((v_cache_raw, [B, S, H_kv, D]), V_new, on=S)

    n_total = K.shape[S]
    q_pos = storch.bind(torch.arange(n_total - x.shape[L], n_total, device=x_raw.device), L)
    k_pos = storch.bind(torch.arange(n_total, device=x_raw.device), S)
    attn_bias = storch.bind(bias_raw, B, L, S)[L[n_total - x.shape[L] : n_total], S[: n_total]]

    raw_scores = storch.contract(Q, K, over=D) / math.sqrt(Q.shape[D]) + attn_bias
    scores = storch.where(q_pos >= k_pos, raw_scores, -math.inf)
    attn = scores.apply(F.softmax, on=S)

    out = storch.contract(attn, V, over=S)[(H_kv, G, D): E]
    return mlp(out).tensor(B, L, E)
```

In this 5D setup, `Q` holds `{B, L, H_kv, G, D}` while `K` and `V` hold `{B, S, H_kv, D}`:
- `contract(Q, K, over=D)` and `contract(attn, V, over=S)` align directly on `H_kv` and retain the group axis `G`, without duplicating the KV Cache via `repeat_interleave`.
- If the KV Cache layout switches from `(B, S, H_kv, D)` to `(B, H_kv, S, D)` or `bias_raw` gains/drops a `B` axis, you only update the axis sequence at that entry boundary—the core attention computation and mask broadcasting remain completely unchanged.


## 9. Public API Quick Reference

### Top-Level Exports (`simpler_torch.__all__`)
| Symbol & Signature | Description |
| :--- | :--- |
| `Axis(name)` | Create or retrieve a globally interned immutable axis descriptor (`name` must be a valid Python identifier) |
| `Axes(*names)` | Batch-declare an axis namespace (whitespace-separated), supporting attribute access and `Sequence[Axis]` operations |
| `ax` | String-free shorthand for `Axis(name)`: `ax.B` is equivalent to `Axis("B")` (skips `__xxx__` dunder attributes) |
| `AxisIndex(axis, index)` | Per-axis subscript descriptor produced by `axis[index]` for `NamedTensor.__getitem__` |
| `AxisPair(*items)` | Cross-operand pairing descriptor built via `&`, aligned positionally with `*operands` |
| `skip` | Placeholder constant in `AxisPair` marking an operand position that does not participate in that contraction pair |
| `NamedTensor(tensor, *axes)` | Tensor wrapper with named axes (accepts variadic `Axis` or a single `Sequence[Axis]`) |
| `bind(tensor, *axes)` | Entry function to construct a `NamedTensor` (equivalent to `NamedTensor(tensor, *axes)`) |
| `contract(*operands, over=...)` | Sum-product contraction over shared axes and/or `AxisPair` items specified in `over=` |
| `cat(*operands, on=..., to=None)` | Concatenate along a shared axis or cross-name `AxisPair`, aligning all remaining axes by name |
| `stack(*operands, to=...)` | Verify identical named shapes, align by name, and stack along a new axis `to` |
| `unbind(x, on=...)` | Unbind along axis `on` into `tuple[NamedTensor, ...]` |
| `where(cond, x, y)` | Name-aligned conditional selection with broadcasting (requires `cond.dtype is torch.bool`) |

### `NamedTensor` Core Properties and Methods
| Property / Method | Description |
| :--- | :--- |
| `.axes` | Returns the axis set `frozenset[Axis]` |
| `.shape` | Returns the axis-to-size mapping `dict[Axis, int]` |
| `.ndim` / `.dtype` / `.device` | Returns the rank, dtype, and device of the underlying `torch.Tensor` |
| `.item()` / `bool(x)` | Extract a Python scalar or boolean from a single-element tensor |
| `.detach()` / `.clone()` | Detach from autograd or create an independent storage copy while preserving axes |
| `.to(...)` | Delegate to `torch.Tensor.to(...)` for device and dtype conversions (auto-unwraps `NamedTensor` passed positionally or via `tensor=`) |
| `.tensor(*axes)` | Verify exact axis set match, reorder to target sequence, and export as a native `torch.Tensor` |
| `x[...]` | Per-axis indexing (slice `A[s]`, eliminate `A[i]`) and unified `src: dst` structural mapping (rename `A: B`, slice-and-rename `A[s]: B`, split `E: {H: 4, D: -1}`, merge `(H, D): E`, local regroup `(H, D): {G: 2, D_out: -1}`) |
| `.unbind(on=...)` | Unbind along axis `on` into `tuple[NamedTensor, ...]` |
| `.apply(fn, *args, on=None, to=None, **kwargs)` | Bridge elementwise or `dim=`-based PyTorch functions (auto-wraps tuple returns) |
| `.via(fn, *args, by=(), to=None, **kwargs)` | Non-invasively bridge trailing-dimension `nn.Module` or positional ops (auto-flattens and restores free axes) |
