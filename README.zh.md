# simpler-torch
[English](README.md) | 简体中文

基于 PyTorch 的具名维度张量库。它在内部将张量维度建模为具名集合与长度映射，只在进出原生 PyTorch 与神经网络模块的边界显式定序，并支持 `autograd` 与 `torch.compile(..., fullgraph=True, dynamic=True)`（编译适用条件见 [编译、自动求导与注意事项](docs/zh/compile-and-caveats.md)）。


## 解决什么问题
`simpler-torch` 不会减少底层数学计算量，它的核心价值在于大幅降低高维张量代码的心智负担与静默 Bug 的排查成本：
- **砍掉维度位置体操**：告别满屏的 `unsqueeze`、`transpose`、`permute` 与硬编码 `dim=-2`。算子按维度名称自动对齐，缺失轴自动执行外积广播（例如一维 `q_pos >= k_pos` 直接生成 `{L, S}` 掩码）；在中途新增一个时间维 `T` 或分组维 `G` 时，不涉及该维度的代码一行都不用改。
- **把静默 Bug 变成当场报错**：同名维度强制校验严格等长，即便长度为 `1` 也拒绝隐式广播，从根源拦截漏掉 `squeeze` 导致的静默膨胀；在入口用独立 `Axis`（如 `L` 与 `S`）区分方阵维度后，按名缩并从根源避免静默转置，且在算子显式要求 `S` 而输入缺失 `S` 或混用角色时当场报错（若入口把两个角色都绑定为 `L`，库不会代为猜测用户本意）。
- **代码即自校验文档**：用运行时强校验的具名语义替代极易过期的 `# shape: [B, H, L, D]` 注释，确保代码与维度契约始终一致。


## 适用边界与权衡
- **4D+ 高维场景收益最高**：最适合多头 / GQA / MLA 注意力、视频与 3D 视觉、MoE 路由、科学计算及新架构原型等高维张量变换；常规 2D/3D 简单网络直接使用原生 PyTorch 往往更轻快。
- **建议配合 `torch.compile`**：Eager 模式下每次运算都会执行维度校验并构造包装对象，适合搭配 `torch.compile` 将包装层消除。
- **自定义核函数在边界显式控制布局**：按名对齐在底层可能触发 `permute` 与内存重排拷贝；对接 FlashAttention、Triton 等对物理连续性敏感的核函数时，通过 `.tensor(*axes)` 导出后显式管理 `.contiguous()`。

关于编译、性能与接口约束的详细说明，请参阅 [编译、自动求导与注意事项](docs/zh/compile-and-caveats.md)。


## 快速上手

### 5 行感受按名运算
归约自动消维、缺失轴自动广播，不再需要 `keepdim=True`、`unsqueeze` 或硬编码 `dim=-1`：

```python
import torch
import simpler_torch as storch

B, L, S = storch.Axes("B L S")
scores = storch.bind(torch.randn(2, 6, 10), B, L, S)

# 沿 S 求均值后仅剩 {B, L}，相减时自动沿缺失轴 S 广播
centered = scores - scores.apply(torch.mean, on=S)

# {L} 与 {S} 比较自动外积生成 {L, S} 因果掩码
causal = storch.bind(torch.arange(6), L) >= storch.bind(torch.arange(10), S)
```

### 进阶示例：5D 分组查询注意力（GQA）
维度越多，按名对齐的收益越明显。下面演示 5D GQA（`Q` 含 `{B, L, H_kv, G, D}`，`K`/`V` 含 `{B, S, H_kv, D}`）与带 `B` 维的 `(B, L, S)` 偏置，全程无需 `repeat_interleave`、`unsqueeze` 或手动 `transpose`：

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

# 1. 入口绑定、零侵入调用 nn.LayerNorm，并将键值分支序列维换绑为 S
x = storch.bind(x_raw, B, L, E).via(ln, by=E)
x_kv = x[L: S]

# 2. 异名缩并后直接拆分 Out：Q 为 5D {B, L, H_kv, G, D}，K/V 为 4D {B, S, H_kv, D}
q = storch.contract(x, (w_q, [In, Out]), over=E & In).split(on=Out, to={H_kv: 2, G: 4, D: -1})
k = storch.contract(x_kv, (w_k, [In, Out]), over=E & In).split(on=Out, to={H_kv: 2, D: -1})
v = storch.contract(x_kv, (w_v, [In, Out]), over=E & In).split(on=Out, to={H_kv: 2, D: -1})

# 3. 零 repeat_interleave 的 GQA 打分、3D 偏置自动广播到 5D、外积因果掩码与出口定序
bias = storch.bind(bias_raw, B, L, S)
scores = storch.contract(q, k, over=D) / math.sqrt(q.shape[D]) + bias
causal = storch.bind(torch.arange(x.shape[L]), L) >= storch.bind(torch.arange(x_kv.shape[S]), S)
attn = storch.where(causal, scores, -math.inf).apply(F.softmax, on=S)
out = storch.contract(attn, v, over=S).merge(by=(H_kv, G, D), to=E).tensor(B, L, E)
```


## 环境要求与安装
- Python `>=3.12`
- `torch>=2.15`

```bash
pip install simpler-torch
# 或
uv add simpler-torch
```


## 文档导航
- [使用教程](docs/zh/tutorial.md)：系统介绍 `Axis` / `Axes`、四关键字语法（`over` / `on` / `by` / `to`）、`[]` 按轴变换、对齐广播、缩并与结构算子、`apply` / `via` 生态桥接、端到端实战与公开 API 速查。
- [编译、自动求导与注意事项](docs/zh/compile-and-caveats.md)：`torch.compile(fullgraph=True, dynamic=True)` 实践准则、自动求导与性能权衡、接口约束与常见误区。
