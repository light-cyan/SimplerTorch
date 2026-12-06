# simpler-torch
English | [简体中文](README.zh.md)

A named-axis tensor library built on PyTorch, compatible with `autograd` and `torch.compile(..., fullgraph=True, dynamic=True)` (see [Compilation, Autograd, and Caveats](docs/en/compile-and-caveats.md)). Define each tensor's axes once at binding; downstream operations carry those names forward, so every expression refers directly to the axes involved in its calculation. Taking Grouped-Query Attention (GQA) as an example:

$$
\begin{aligned}
Z_{b,h,g,l,s} &= \frac{1}{\sqrt{D}} \sum_d Q_{b,l,h,g,d}\,K_{b,s,h,d} + \beta_{l,s} \\
A_{b,h,g,l,s} &= \operatorname{softmax}_s(Z_{b,h,g,l,s}) \\
O_{b,h,g,l,d} &= \sum_s A_{b,h,g,l,s}\,V_{b,s,h,d}
\end{aligned}
$$

```python
B, L, S, H, G, D = storch.Axes("B L S H G D")
q = storch.bind(q_raw, B, L, H, G, D)  # 5D: includes query group axis G
k = storch.bind(k_raw, B, S, H, D)     # 4D: KV heads shared across groups
v = storch.bind(v_raw, B, S, H, D)
bias = storch.bind(bias_raw, L, S)     # 2D: bind as (B, L, S) for per-example bias

scores = storch.contract(q, k, over=D) / math.sqrt(q.shape[D]) + bias
attn = scores.apply(F.softmax, on=S)
out = storch.contract(attn, v, over=S)
```

These three lines map one-to-one to the equations above: take the query-key dot product over `D` and add `bias`, normalize over key positions `S`, and sum the weighted values over `S`. The 5D `q`, 4D `k`/`v`, and 2D `bias` align and broadcast automatically by axis name; whether `bias` becomes per-example `(B, L, S)` or `q` drops `G` for standard multi-head attention (MHA), these three lines stay identical.


## What It Solves
- **Define once, write the math directly**: Axis definitions travel with each `NamedTensor` from the entry boundary onward, so every operation specifies just the axes involved in its mathematical step (such as `over=D` or `on=S`).
- **Formulas stay invariant as tensor definitions evolve**: Operators align shared axes by name and broadcast missing axes via outer product. Changing a tensor's rank or axis order—such as upgrading a shared `(L, S)` bias to `(B, L, S)` or introducing a group axis `G` or time axis `T`—updates only its binding site while downstream expressions that do not touch those axes stay unchanged.
- **Exact name-based alignment guarantees**: Shared axes require strictly equal lengths, including axes of length `1`, catching accidental shape mismatches immediately at runtime. Distinct `Axis` objects such as `L` and `S` align by their own identities even when equal in length, and explicit positional order appears only at native PyTorch entry/exit boundaries (`bind`, `.via`, `.tensor`).


## Scope and Trade-offs
- **Best suited when multiple expressions reuse the same axes**: Pays off wherever several steps operate on shared named dimensions—attention variants (MHA / GQA / MLA), 3D vision and video, MoE routing, scientific computing, and relational expressions such as 1D `q_pos >= k_pos`. For tensors passed once into a single positional operator, plain PyTorch is lighter.
- **Best paired with `torch.compile`**: Eager execution validates axis metadata and constructs wrapper objects at each step; once captured in a compiled graph, axis-name validation and bookkeeping resolve during tracing.
- **Explicit layout control at custom-kernel boundaries**: Name-based alignment permutes dimensions as needed under the hood. `.tensor(*axes)` returns the requested axis order; when a target kernel such as FlashAttention or Triton requires contiguous strides, call `.contiguous()` explicitly.

For details on compilation, performance, and API constraints, see [Compilation, Autograd, and Caveats](docs/en/compile-and-caveats.md).


## Quickstart
Bind native tensors at entry, bridge standard `nn.Module` layers with `.via`, compute by axis name, and export in an explicit axis order with `.tensor`:

```python
import torch
import torch.nn as nn
import simpler_torch as storch

B, L, S, E = storch.Axes("B L S E")
ln = nn.LayerNorm(16)

# Bind at entry and apply a native nn.Module along E
x = storch.bind(torch.randn(2, 6, 16), B, L, E).via(ln, by=E)

# Pairwise similarity over E -> {B, L, S}; mean on S drops S and subtraction broadcasts it back
scores = storch.contract(x, x[L: S], over=E)
centered = scores - scores.apply(torch.mean, on=S)

# Outer-product causal mask from 1D {L} and {S}, then export as (B, L, S)
causal = storch.bind(torch.arange(6), L) >= storch.bind(torch.arange(6), S)
masked = storch.where(causal, centered, 0.0).tensor(B, L, S)
```

For `split` / `merge` reshaping, cross-name contractions, and a full 5D Grouped-Query Attention + KV Cache example, see the [Tutorial](docs/en/tutorial.md).


## Requirements and Installation
- Python `>=3.12`
- `torch>=2.15`

```bash
pip install simpler-torch
# or
uv add simpler-torch
```


## Documentation
- [Tutorial](docs/en/tutorial.md): Complete guide covering `Axis` / `Axes`, the four-keyword syntax (`over` / `on` / `by` / `to`), `[]` per-axis transforms, aligned broadcasting, contraction and structural ops, `apply` / `via` ecosystem bridges, an end-to-end 5D GQA example, and a public API quick reference.
- [Compilation, Autograd, and Caveats](docs/en/compile-and-caveats.md): Best practices for `torch.compile(fullgraph=True, dynamic=True)`, autograd and performance trade-offs, API constraints, and common pitfalls.
