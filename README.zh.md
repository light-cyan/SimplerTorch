# simpler-torch
[English](README.md) | 简体中文

基于 PyTorch 的具名维度张量库，支持 `autograd` 与 `torch.compile(..., fullgraph=True, dynamic=True)`（编译适用条件见 [编译、自动求导与注意事项](docs/zh/compile-and-caveats.md)）。在绑定处定义一次张量的轴，后续运算自动携带这些名称向下传递，让每条表达式直接写出参与当前计算的轴。以分组查询注意力（GQA）为例：

$$
\begin{aligned}
Z_{b,h,g,l,s} &= \frac{1}{\sqrt{D}} \sum_d Q_{b,l,h,g,d}\,K_{b,s,h,d} + \beta_{l,s} \\
A_{b,h,g,l,s} &= \operatorname{softmax}_s(Z_{b,h,g,l,s}) \\
O_{b,h,g,l,d} &= \sum_s A_{b,h,g,l,s}\,V_{b,s,h,d}
\end{aligned}
$$

```python
B, L, S, H, G, D = storch.Axes("B L S H G D")
q = storch.bind(q_raw, B, L, H, G, D)  # 5D：含查询分组轴 G
k = storch.bind(k_raw, B, S, H, D)     # 4D：跨组共享键值头
v = storch.bind(v_raw, B, S, H, D)
bias = storch.bind(bias_raw, L, S)     # 2D：逐样本偏置只需绑定为 (B, L, S)

scores = storch.contract(q, k, over=D) / math.sqrt(q.shape[D]) + bias
attn = scores.apply(F.softmax, on=S)
out = storch.contract(attn, v, over=S)
```

上述三行代码与公式一一对应：沿 `D` 求查询与键的内积并加上 `bias`，沿键位置 `S` 归一化，再沿 `S` 对值加权求和。5D 的 `q`、4D 的 `k`/`v` 与 2D 的 `bias` 按轴名自动对齐与广播；无论是将 `bias` 改为逐样本的 `(B, L, S)`，还是退回不含 `G` 的标准多头注意力（MHA），这三行计算都可以原样复用。


## 解决什么问题
- **轴先定义，直接按数学公式写代码**：轴定义从入口绑定起随 `NamedTensor` 一起流动，每一步运算只指明当前数学操作涉及的轴（如 `over=D`、`on=S`）。
- **张量定义演进时公式保持不变**：算子按名称对齐共有轴，缺失轴按外积自动广播。调整张量的阶数或轴顺序——例如将共享 `(L, S)` 偏置升级为 `(B, L, S)`，或引入分组轴 `G`、时间轴 `T`——只需修改该张量的绑定处，不涉及该轴的下游表达式保持不变。
- **精确的按名对齐保证**：同名轴参与对齐时必须严格等长（含长度为 `1` 的轴），在运行期当场拦截意外的形状失配；`L` 与 `S` 等不同 `Axis` 对象即使长度相同也按各自身份独立对齐，显式位置顺序仅出现在进出原生 PyTorch 的边界（`bind`、`.via`、`.tensor`）。


## 适用边界与权衡
- **适合多条表达式反复使用同一组轴的代码**：只要同一批具名维度在多步计算间反复组合——如注意力变体（MHA / GQA / MLA）、3D 视觉与视频、MoE 路由、科学计算，乃至一维位置关系 `q_pos >= k_pos`——都能显著获益；若张量只是直接传给一次现成的位置算子，直接使用原生 PyTorch 更轻便。
- **建议配合 `torch.compile`**：Eager 模式下每步运算都会校验轴元数据并构造包装对象；在编译图成功捕获后，轴名校验与处理可在追踪期完成。
- **自定义核函数在边界显式控制布局**：按名对齐在底层会按需执行维度置换。`.tensor(*axes)` 按指定维序导出张量；当 FlashAttention、Triton 等底层核函数要求连续 stride 时，再显式调用 `.contiguous()`。

关于编译、性能与接口约束的详细说明，请参阅 [编译、自动求导与注意事项](docs/zh/compile-and-caveats.md)。


## 快速上手
在入口绑定原生张量，用 `.via` 桥接标准 `nn.Module`，按轴名完成计算，最后通过 `.tensor` 按指定顺序导出：

```python
import torch
import torch.nn as nn
import simpler_torch as storch

B, L, S, E = storch.Axes("B L S E")
ln = nn.LayerNorm(16)

# 入口绑定并沿 E 轴调用原生 nn.Module
x = storch.bind(torch.randn(2, 6, 16), B, L, E).via(ln, by=E)

# 沿 E 计算序列间相似度得到 {B, L, S}；沿 S 求均值自动消去 S，相减时自动广播对齐
scores = storch.contract(x, x[L: S], over=E)
centered = scores - scores.apply(torch.mean, on=S)

# 一维 {L} 与 {S} 自动外积生成因果掩码，最后按 (B, L, S) 定序导出
causal = storch.bind(torch.arange(6), L) >= storch.bind(torch.arange(6), S)
masked = storch.where(causal, centered, 0.0).tensor(B, L, S)
```

关于 `split` / `merge` 拆合轴、异名缩并以及完整的 5D 分组查询注意力 + KV Cache 端到端示例，请参阅 [使用教程](docs/zh/tutorial.md)。


## 环境要求与安装
- Python `>=3.12`
- `torch>=2.15`

```bash
pip install simpler-torch
# 或
uv add simpler-torch
```


## 文档导航
- [使用教程](docs/zh/tutorial.md)：系统介绍 `Axis` / `Axes`、四关键字语法（`over` / `on` / `by` / `to`）、`[]` 按轴变换、对齐广播、缩并与结构算子、`apply` / `via` 生态桥接、5D GQA 端到端实战与公开 API 速查。
- [编译、自动求导与注意事项](docs/zh/compile-and-caveats.md)：`torch.compile(fullgraph=True, dynamic=True)` 实践准则、自动求导与性能权衡、接口约束与常见误区。
