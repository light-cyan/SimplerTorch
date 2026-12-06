# simpler-torch
English | [简体中文](README.zh.md)

A named-axis tensor library built on PyTorch. It models tensor dimensions internally as a named set and length mapping, confining explicit positional ordering to the entry/exit boundaries with native PyTorch and `nn.Module`, while supporting `autograd` and `torch.compile(..., fullgraph=True, dynamic=True)` (see [Compilation, Autograd, and Caveats](docs/en/compile-and-caveats.md) for compilation conditions).


## What It Solves
`simpler-torch` does not reduce underlying math flops; its core value is eliminating the mental overhead of high-dimensional tensor code and turning silent shape bugs into immediate errors:
- **Eliminate positional gymnastics**: Say goodbye to sprawling `unsqueeze`, `transpose`, `permute`, and hardcoded `dim=-2`. Operators align automatically by axis name, and missing axes broadcast via outer product (for example, 1D `q_pos >= k_pos` directly produces an `{L, S}` mask). When you introduce a new time axis `T` or group axis `G` mid-pipeline, code that does not touch that axis requires zero changes.
- **Turn silent bugs into immediate errors**: Shared axis names enforce strict equal lengths—even a size-`1` axis refuses implicit broadcasting, preventing silent shape inflation from forgotten `squeeze` calls. Separating square-matrix roles at the boundary with distinct `Axis` objects (such as `L` and `S`) eliminates silent transposes under named contraction and raises immediately whenever an operator requires `S` that is missing or misused (if both roles are bound to `L` at entry, the library will not guess your intent).
- **Self-verifying documentation in code**: Replace easily outdated `# shape: [B, H, L, D]` comments with runtime-checked named semantics so code and dimension contracts always stay in sync.


## Scope and Trade-offs
- **Highest payoff in 4D+ workloads**: Best suited for multi-head / GQA / MLA attention, video and 3D vision, MoE routing, scientific computing, and new architecture prototyping. For simple 2D/3D networks, plain PyTorch is often lighter.
- **Best paired with `torch.compile`**: In eager mode, each operation validates axis metadata and allocates a wrapper object; pairing with `torch.compile` compiles away the wrapper overhead.
- **Explicit layout control at custom-kernel boundaries**: Name-based alignment may trigger `permute` and memory-reordering copies under the hood. When interfacing with layout-sensitive custom kernels such as FlashAttention or Triton, export with `.tensor(*axes)` and manage `.contiguous()` explicitly.

For details on compilation, performance, and API constraints, see [Compilation, Autograd, and Caveats](docs/en/compile-and-caveats.md).


## Quickstart

### 5-Line Intro to Named Operations
Reductions drop axes automatically and missing axes broadcast automatically—no `keepdim=True`, `unsqueeze`, or hardcoded `dim=-1`:

```python
import torch
import simpler_torch as storch

B, L, S = storch.Axes("B L S")
scores = storch.bind(torch.randn(2, 6, 10), B, L, S)

# Mean along S leaves {B, L}; subtraction broadcasts automatically over missing S
centered = scores - scores.apply(torch.mean, on=S)

# Comparing {L} and {S} produces an {L, S} causal mask via outer-product broadcast
causal = storch.bind(torch.arange(6), L) >= storch.bind(torch.arange(10), S)
```

### Advanced Example: 5D Grouped-Query Attention (GQA)
The higher the dimensionality, the greater the payoff of name-based alignment. Below is a 5D GQA block (`Q` with `{B, L, H_kv, G, D}`, `K`/`V` with `{B, S, H_kv, D}`) with a batched `(B, L, S)` bias—with zero `repeat_interleave`, `unsqueeze`, or manual `transpose`:

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import simpler_torch as storch

B, L, S, H_kv, G, D, E, In, Out = storch.Axes("B L S H_kv G D E In Out")

x_raw = torch.randn(2, 6, 64)
w_q = torch.randn(64, 64)           # (E, H_kv * G * D)
w_k = torch.randn(64, 16)           # (E, H_kv * D)
w_v = torch.randn(64, 16)           # (E, H_kv * D)
bias_raw = torch.randn(2, 6, 6)     # (B, L, S)
ln = nn.LayerNorm(64)

# 1. Bind at entry, call nn.LayerNorm non-invasively, and rebind the KV sequence axis to S
x = storch.bind(x_raw, B, L, E).via(ln, by=E)
x_kv = x[L: S]

# 2. Cross-name contraction + split Out: Q is 5D {B, L, H_kv, G, D}, K/V are 4D {B, S, H_kv, D}
q = storch.contract(x, (w_q, [In, Out]), over=E & In).split(on=Out, to={H_kv: 2, G: 4, D: -1})
k = storch.contract(x_kv, (w_k, [In, Out]), over=E & In).split(on=Out, to={H_kv: 2, D: -1})
v = storch.contract(x_kv, (w_v, [In, Out]), over=E & In).split(on=Out, to={H_kv: 2, D: -1})

# 3. GQA scoring without repeat_interleave, 3D bias broadcast to 5D, outer-product mask, and ordered exit
bias = storch.bind(bias_raw, B, L, S)
scores = storch.contract(q, k, over=D) / math.sqrt(q.shape[D]) + bias
causal = storch.bind(torch.arange(x.shape[L]), L) >= storch.bind(torch.arange(x_kv.shape[S]), S)
attn = storch.where(causal, scores, -math.inf).apply(F.softmax, on=S)
out = storch.contract(attn, v, over=S).merge(by=(H_kv, G, D), to=E).tensor(B, L, E)
```


## Requirements and Installation
- Python `>=3.12`
- `torch>=2.15`

```bash
pip install simpler-torch
# or
uv add simpler-torch
```


## Documentation
- [Tutorial](docs/en/tutorial.md): Complete guide covering `Axis` / `Axes`, the four-keyword syntax (`over` / `on` / `by` / `to`), `[]` per-axis transforms, aligned broadcasting, contraction and structural ops, `apply` / `via` ecosystem bridges, an end-to-end example, and a public API quick reference.
- [Compilation, Autograd, and Caveats](docs/en/compile-and-caveats.md): Best practices for `torch.compile(fullgraph=True, dynamic=True)`, autograd and performance trade-offs, API constraints, and common pitfalls.
