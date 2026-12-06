# simpler-torch 使用教程
[English](../en/tutorial.md) | 简体中文

本教程按从核心概念到综合实战的顺序介绍 `simpler-torch` 的完整用法。文中示例统一使用 `import simpler_torch as storch`（也可按需 `from simpler_torch import ...`）。


## 1. 维度声明与跨作用域互通
在 `simpler-torch` 中，张量的每个维度由一个不可变的 `Axis` 对象唯一标识。`Axis` 按名称全局驻留，因此在任意函数、类或模块中各自声明的同名维度天然等价，无需在模块间传来传去：

```python
import simpler_torch as storch

# 单个声明（要求名称为合法 Python 标识符）
B = storch.Axis("B")

# 批量声明：支持空白字符分隔字符串、多参数或混合写法
L, S, H, D, E = storch.Axes("L S H D E")
assert storch.Axis("B") is B
```

`Axes` 同时实现 `Sequence[Axis]` 与属性命名空间，既支持解包、索引、切片与 `len()`，也可直接通过属性读取：

```python
ax = storch.Axes("B L", "E")
assert ax.B is storch.Axis("B")
assert len(ax) == 3 and ax[:2] == (ax.B, ax.L)
```


## 2. 边界定序：入口绑定、元数据与出口导出

### 入口绑定：`bind`、`NamedTensor` 与轻量元组
使用 `storch.bind(tensor, *axes)` 或 `storch.NamedTensor(tensor, *axes)` 在入口处把原生 `torch.Tensor` 绑定为 `NamedTensor`；维度既可按变长参数传入，也可传入单个有序序列（如 `list`、`tuple` 或 `Axes`）。0 维标量张量对应 0 个维度（`storch.bind(scalar)`）。构造时会校验维度数与 `tensor.ndim` 一致，且单个张量内部不存在重复维度名。

在顶层函数（`contract`、`cat`、`stack`、`unbind`、`where`）以及二元运算符中，还可以直接传入 `(tensor, axes)` 轻量二元组（如 `(w_q, [In, Out])`），省去临时调用 `bind`：

```python
import torch
import simpler_torch as storch

B, L, E = storch.Axes("B L E")
x_raw = torch.randn(2, 6, 32)
x = storch.bind(x_raw, B, L, E)
y = storch.bind(x_raw, [B, L, E])
s = storch.bind(torch.tensor(3.14))
```

### 元数据属性与标量接口
`NamedTensor` 提供集合与字典视角的维度元数据，以及与底层张量一致的基础属性：
- `x.axes`：返回 `frozenset[Axis]`，表示当前持有的维度集合。
- `x.shape`：返回 `dict[Axis, int]`，可直接通过 `x.shape[E]` 按名读取维度长度。
- `x.ndim`、`x.dtype`、`x.device`：与底层 `torch.Tensor` 一致。
- `x.item()`、`bool(x)`：委托给底层张量，适用于单元素张量提取 Python 标量或布尔值。

### 出口定序：`.tensor(*axes)`
当需要返回原生 `torch.Tensor`，或对接 `nn.LSTM` 等多输入多状态的外部黑盒模块时，调用 `.tensor(*axes)`（或 `.tensor([B, L, E])`，0 维标量调用 `.tensor()`）显式指定目标维度顺序。系统校验维度集合严格一一对应后，按目标顺序重排并返回原生 `torch.Tensor`：

```python
raw_ble = x.tensor(B, L, E)   # shape: (2, 6, 32)
raw_lbe = x.tensor(L, B, E)   # shape: (6, 2, 32)
```


## 3. 核心心智模型：四个关键字参数
`simpler-torch` 的所有轴操作围绕四个语义分工明确的关键字参数展开：

| 关键字 | 语义 | 参数形态 | 适用接口 |
| :--- | :--- | :--- | :--- |
| `over=` | 跨操作数求和缩并并消去的指标集 | 无序集合项：`Axis`、按操作数位置对应的 `AxisPair` 或任意 `Iterable` | `contract` |
| `on=` | 在现有轴上执行变换、归约、拼接、拆解或单轴拆分 | `apply`：`Axis` 或无序 `Iterable[Axis]`；`cat`：`Axis` 或按操作数位置对应的 `AxisPair`；`unbind`/`split`：单个 `Axis` | `apply`、`cat`、`unbind`、`split` |
| `by=` | 依赖内存排列先后次序的源维度序列 | 有序（`Axis` 或 `Sequence[Axis]`） | `merge`、`via` |
| `to=` | 绑定新生成、拆分、合并或换绑后的输出维度 | 目标轴名、有序序列或长度映射 | `cat`、`stack`、`merge`、`split`、`apply`、`via` |

记住一条原则即可快速上手：**不依赖排列顺序的操作用 `over=` / `on=`，依赖物理先后顺序的操作用 `by=`，决定结果轴名的操作用 `to=`**。例如，`merge(by=(H, D), to=E)` 与 `merge(by=(D, H), to=E)` 都不需要知道 `H`、`D` 在输入张量里的当前维序，但两者定义了不同的展平次序。


## 4. 按轴下标变换 `[]`
`NamedTensor.__getitem__` 将维度改名、对称互换、按轴切片、单点消维与切片同步改名统一在一次 `[]` 表达式中完成。未提及的维度原样保留，括号内各项书写顺序完全等价：
1. **维度改名 `old: new`**：零拷贝换绑维度名，支持单次同时改名多个维度或直接对称互换（如 `attn[L: S, S: L]`）。
2. **按轴切片 `ax[s]`**：支持任意正步长与负步长切片，变换后保留原轴名。
3. **单点消维 `ax[i]`**：按正负整数下标取值，并从结果维度集合中消去 `ax`。
4. **切片同步改名 `ax[s]: new`**：对 `ax` 切片的同时将结果轴重命名为 `new`（仅适用于切片；单点整数索引消维后无轴可改名，不可配 `:new`）。

```python
B, L, S, E, L_in, L_tgt = storch.Axes("B L S E L_in L_tgt")
x = storch.bind(torch.randn(2, 8, 32), B, L, E)
attn = storch.bind(torch.randn(2, 6, 10), B, L, S)

x_kv = x[L: S]                   # 改名 -> {B: 2, S: 8, E: 32}
attn_t = attn[L: S, S: L]        # 对称互换 -> {B: 2, S: 6, L: 10}
sub = x[L[:4], B[0]]             # 切片 + 单点消维 -> {L: 4, E: 32}
rev = x[L[6:1:-2]]               # 负步长切片 -> {B: 2, L: 3, E: 32}
x_in = x[L[:-1]: L_in]           # 自回归移位切片并改名 -> {B: 2, L_in: 7, E: 32}
x_tgt = x[L[1:]: L_tgt]          # 自回归目标切片并改名 -> {B: 2, L_tgt: 7, E: 32}
```


## 5. 运算符与按名对齐广播
`NamedTensor` 支持标准算术运算符（`+`、`-`、`*`、`/`、`//`、`%`、`**` 以及单目 `-x`、`+x`、`abs(x)`）、比较运算符（`<`、`<=`、`>`、`>=`、`==`、`!=`）与位/布尔掩码运算符（`&`、`|`、`^`、`~`）。操作数可以是 `NamedTensor`、`(torch.Tensor, axes)` 元组或 Python 标量（`int`、`float`、`bool`），全部支持正反向调用。

张量间的二元运算遵循两条明确规则：
1. **共有同名维度严格等长**：两侧都持有的同名轴必须长度完全相等——同名轴 `1` 对 `1` 合法，`1` 对 `N > 1` 直接抛出 `ValueError`，不做隐式广播。
2. **缺失维度自动外积广播**：仅单侧持有的维度会在另一侧自动补 `1` 广播，结果维度集合为两侧维度的并集。

借助这两条规则，消维归约后的按轴中心化、哈达玛积、跨异名轴外积与多维掩码组合都可以直接用运算符自然写出（两张量的哈达玛积与外积建议直接使用 `*`）：

```python
B, L, S = storch.Axes("B L S")
q_pos = storch.bind(torch.arange(6), L)
k_pos = storch.bind(torch.arange(10), S)
pad_mask = storch.bind(torch.ones(2, 10, dtype=torch.bool), B, S)

# 外积比较生成 {L, S} 布尔矩阵，再与 {B, S} 掩码自动对齐为 {B, L, S}
mask = (q_pos >= k_pos) & pad_mask

# 跨异名轴外积直接使用 * -> {L: 6, S: 10}
outer = q_pos.apply(lambda t: t.float()) * k_pos.apply(lambda t: t.float())

# 归约消去 S 维后直接相减，自动沿缺失轴 S 广播完成中心化
scores = storch.bind(torch.randn(2, 6, 10), B, L, S)
centered = scores - scores.apply(torch.mean, on=S)
```


## 6. 缩并、结构变换与条件选择

### `contract`：同名缩并与异名配对缩并
`storch.contract(*operands, over=...)` 基于 `torch.einsum` 执行张量乘积求和，`over` 为必填关键字参数：
- **共享同名轴 `over=D`**：在持有 `D` 的操作数之间缩并并消去 `D`（单操作数调用时沿 `D` 求和）。
- **异名配对 `over=E & In`**：使用 `&` 构造 `AxisPair`，按操作数位置一对一指定参与配对的维度；三操作数及以上时，不参与该组配对的操作数位置用 `storch.skip` 占位。
- **多组无序集合 `over={...}`**：接受任意 `Iterable`（`set`、`frozenset`、`tuple`、`list`、`Axes`），可混放共享 `Axis` 与配对 `AxisPair`，也支持集合表达式（如 `over=(a.axes & b.axes) - {B}`）；显式传入空可迭代对象 `over=()` 时保留全部自由维度。

```python
B, L, S, K_ax, H, D, E, In, Out = storch.Axes("B L S K H D E In Out")
x = storch.bind(torch.randn(2, 6, 32), B, L, E)
w_raw = torch.randn(32, 64)
scale_raw = torch.randn(4)

# 异名配对缩并：x 的 E 与 w_raw 的 In 缩并，随后将 Out 改名为 E
proj = storch.contract(x, (w_raw, [In, Out]), over=E & In)[Out: E]

# 三操作数混合缩并：同时收缩同名轴 H 与带 skip 占位的异名配对 S & K_ax & storch.skip
q = storch.bind(torch.randn(2, 4, 6, 8), B, H, L, D)
k = storch.bind(torch.randn(2, 4, 10, 8), B, H, S, D)
v = storch.bind(torch.randn(2, 4, 10, 8), B, H, S, D)
scores = storch.contract(q, k, over=D)
out = storch.contract(scores, v[S: K_ax], (scale_raw, [H]), over={H, S & K_ax & storch.skip})
```

### `cat`、`stack` 与 `unbind`
- `storch.cat(*operands, on=..., to=None)`：沿同名轴 `on=S` 拼接（默认沿用轴名 `S`，也可传 `to=S_all` 换绑），或沿异名配对 `on=L_a & L_b, to=L` 拼接（异名配对时 `to` 必填且不可含 `storch.skip`）。其余维度按名自动对齐并校验等长。
- `storch.stack(*operands, to=...)`：校验所有操作数具有相同具名形状，按名对齐后堆叠为新维度 `to`。
- `storch.unbind(x, on=...)`（或 `x.unbind(on=...)`）：沿维度 `on` 拆解为 `tuple[NamedTensor, ...]`。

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

### `merge` 与 `split`
- `x.merge(by=..., to=...)`：严格按照 `by` 指定的有序维度序列将多个轴聚拢并展平为单个维度 `to`。
- `x.split(on=..., to=...)`：严格按照有序映射 `to={H: 4, D: -1}` 将单个维度 `on` 拆分为多个新维度，至多允许一项传 `-1` 自动推导长度。

```python
B, L, E, H, D = storch.Axes("B L E H D")
x = storch.bind(torch.randn(2, 6, 32), B, L, E)
multi_head = x.split(on=E, to={H: 4, D: -1})       # {B: 2, L: 6, H: 4, D: 8}
merged = multi_head.merge(by=(H, D), to=E)         # {B: 2, L: 6, E: 32}
```

### `where`：按名对齐条件选择
`storch.where(cond, x, y)` 要求 `cond` 为 `torch.bool` 类型；`cond`、`x`、`y` 可拥有不同维度子集（`x` 与 `y` 也支持 Python 标量），自动执行同名等长校验与缺轴广播：

```python
B, L, S = storch.Axes("B L S")
scores = storch.bind(torch.randn(2, 6, 10), B, L, S)
causal = storch.bind(torch.arange(6), L) >= storch.bind(torch.arange(10), S)
masked = storch.where(causal, scores, float("-inf"))
```


## 7. 原生函数与 `nn.Module` 桥接（`apply` 与 `via`）

### `apply`：逐元素与按 `dim=` 选轴的函数
`x.apply(fn, *args, on=None, to=None, **kwargs)` 用于调用 `torch` 与 `torch.nn.functional` 中的逐元素变换、按轴归一化、归约及选优算子：
- **不传 `on`**：视为逐元素函数（如 `F.gelu`、`torch.exp`、`F.dropout`），校验输出形状与输入一致并保留原维度。
- **传 `on=S` 或 `on={H, D}`**：自动将目标轴转换为底层 `dim=` 传给 `fn`。保维或单轴变长函数保留维度名；消维归约函数自动移除 `on` 轴（归约后直接靠缺轴广播参与后续运算，不传 `keepdim`）。
- **单轴 `on` 配合 `to`**：将不改变维度总数的函数结果（如 `torch.topk`）对应轴重命名为 `to`。
- **多返回值自动包装**：当 `fn` 返回 `tuple[torch.Tensor, ...]`（如 `torch.topk`、`torch.max`、`torch.sort`）时，自动逐一包装为 `tuple[NamedTensor, ...]`。

```python
import torch.nn.functional as F

B, L, S, TopK = storch.Axes("B L S TopK")
scores = storch.bind(torch.randn(2, 6, 10), B, L, S)

probs = scores.apply(F.softmax, on=S)
pooled = probs.apply(torch.mean, on=probs.axes - {B})       # {B: 2}
vals, idxs = probs.apply(torch.topk, 3, on=S, to=TopK)      # ({B, L, TopK}, {B, L, TopK})
```

### `via`：零侵入桥接 `nn.Module` 与末尾维算子
绝大多数 `torch.nn.Module`（`nn.Linear`、`nn.LayerNorm`、`nn.Embedding`、`nn.Conv2d`、`nn.GroupNorm` 等）不接收 `dim=` 参数，而是默认作用于前导批次维之后的末尾若干维。`x.via(fn, *args, by=(), to=None, **kwargs)` 直接调用原生模块实例，保持模块结构与 `state_dict` 键名完全不变：
- 系统将除 `by` 以外的全部自由维度按序展平为单一前导批次维 `N`（无自由维时 `N = 1`），把 `by` 按序排在末尾，以 `(N, *by_sizes)` 传入 `fn`。
- 调用完成后自动把首维 `N` 还原为原自由维度，并将末尾维度按序绑定为 `to`（`to=None` 时默认沿用 `by`；末尾维被归约消去时传 `to=()`）。若 `fn` 返回张量元组，同样自动逐一包装为 `tuple[NamedTensor, ...]`。

```python
import torch.nn as nn

B, T, L, E, F_ax, C_in, C_out, H, W = storch.Axes("B T L E F C_in C_out H W")

# 1. 追加末尾维（by=() 默认为空）与单维变换：Embedding -> LayerNorm -> Linear
emb = nn.Embedding(100, 32)
ln = nn.LayerNorm(32)
fc = nn.Linear(32, 64)
tokens = storch.bind(torch.randint(0, 100, (2, 6)), B, L)
h = tokens.via(emb, to=E).via(ln, by=E).via(fc, by=E, to=F_ax)   # {B: 2, L: 6, F: 64}

# 2. 多维末尾槽位对齐：Conv2d 仅接受 4D (N, C, H, W)，任意前置自由维 {B, T} 自动展平并还原
conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
video = storch.bind(torch.randn(2, 5, 3, 16, 16), B, T, C_in, H, W)
feat = video.via(conv, by=(C_in, H, W), to=(C_out, H, W))       # {B: 2, T: 5, C_out: 16, H: 16, W: 16}
```


## 8. 综合实战：5D GQA 注意力与 FlashAttention 风格 KV Cache
以下示例完整串联 `NamedMLP`（原生 `state_dict` 零侵入）、5D 分组查询注意力（GQA）、FlashAttention 风格的 `(B, S_cache, H_kv, D)` KV Cache 同名拼接、带 `B` 维的位置偏置解码切片、外积因果掩码与出口定序：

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
    bias_raw: torch.Tensor,         # (B, max_L, max_S)，覆盖完整上下文的预分配偏置（按绝对查询位置取行，max_L/max_S >= S_cache + L）
    mlp: NamedMLP,
) -> torch.Tensor:
    B, L, S, H_kv, G, D, E, In, Out = storch.Axes("B L S H_kv G D E In Out")

    x = storch.bind(x_raw, B, L, E)
    x_kv = x[L: S]

    Q = storch.contract(x, (w_q, [In, Out]), over=E & In).split(on=Out, to={H_kv: 2, G: 4, D: -1})
    K_new = storch.contract(x_kv, (w_k, [In, Out]), over=E & In).split(on=Out, to={H_kv: 2, D: -1})
    V_new = storch.contract(x_kv, (w_v, [In, Out]), over=E & In).split(on=Out, to={H_kv: 2, D: -1})

    K = storch.cat((k_cache_raw, [B, S, H_kv, D]), K_new, on=S)
    V = storch.cat((v_cache_raw, [B, S, H_kv, D]), V_new, on=S)

    n_total = K.shape[S]
    q_pos = storch.bind(torch.arange(n_total - x.shape[L], n_total, device=x_raw.device), L)
    k_pos = storch.bind(torch.arange(n_total, device=x_raw.device), S)
    attn_bias = storch.bind(bias_raw, B, L, S)[L[n_total - x.shape[L] : n_total], S[: n_total]]

    raw_scores = storch.contract(Q, K, over=D) / math.sqrt(Q.shape[D]) + attn_bias
    scores = storch.where(q_pos >= k_pos, raw_scores, -math.inf)
    attn = scores.apply(F.softmax, on=S)

    out = storch.contract(attn, V, over=S).merge(by=(H_kv, G, D), to=E)
    return mlp(out).tensor(B, L, E)
```

在这个 5D 场景中，`Q` 持有 `{B, L, H_kv, G, D}`，`K` 与 `V` 持有 `{B, S, H_kv, D}`：
- `contract(Q, K, over=D)` 与 `contract(attn, V, over=S)` 直接按 `H_kv` 对齐并保留分组维 `G`，无需 `repeat_interleave` 复制 KV Cache。
- 当 KV Cache 的物理排布从 `(B, S, H_kv, D)` 切换为 `(B, H_kv, S, D)` 或 `bias_raw` 增减 `B` 维时，只需同步修改对应入口处的维度序列声明，核心注意力计算与掩码广播代码保持完全不变。


## 9. 公开 API 速查表

### 顶层导出符号（`simpler_torch.__all__`）
| 符号与签名 | 作用 |
| :--- | :--- |
| `Axis(name)` | 创建或获取全局驻留的不可变维度对象（`name` 需为合法 Python 标识符） |
| `Axes(*names)` | 批量声明维度命名空间（空白分隔），同时支持属性访问与 `Sequence[Axis]` 操作 |
| `AxisIndex(axis, index)` | `ax[index]` 生成的按轴下标描述符，供 `NamedTensor.__getitem__` 使用 |
| `AxisPair(*items)` | 由 `&` 链式构造的跨操作数配对描述符，按操作数位置对应各参与维度 |
| `skip` | `AxisPair` 中的跳过占位常量，标识对应位置操作数不参与该组收缩配对 |
| `NamedTensor(tensor, *axes)` | 带具名维度的张量包装类（支持变长 `Axis` 或单个 `Sequence[Axis]`） |
| `bind(tensor, *axes)` | 构造 `NamedTensor` 的入口函数（等价于 `NamedTensor(tensor, *axes)`） |
| `contract(*operands, over=...)` | 按 `over=` 指定的共享轴或 `AxisPair` 集合执行张量乘积求和缩并 |
| `cat(*operands, on=..., to=None)` | 沿同名轴或异名 `AxisPair` 拼接张量，其余维度自动按名对齐 |
| `stack(*operands, to=...)` | 校验具名形状一致后按名对齐，沿新维度 `to` 堆叠 |
| `unbind(x, on=...)` | 沿维度 `on` 拆解为 `tuple[NamedTensor, ...]` |
| `where(cond, x, y)` | 按名对齐并广播的三目条件选择（要求 `cond.dtype is torch.bool`） |

### `NamedTensor` 核心属性与方法
| 属性 / 方法 | 作用 |
| :--- | :--- |
| `.axes` | 返回维度集合 `frozenset[Axis]` |
| `.shape` | 返回维度长度映射 `dict[Axis, int]` |
| `.ndim` / `.dtype` / `.device` | 返回底层 `torch.Tensor` 的阶数、数据类型与设备 |
| `.item()` / `bool(x)` | 单元素张量提取 Python 标量或布尔值 |
| `.tensor(*axes)` | 校验维度集合一一对应后，按目标顺序导出为原生 `torch.Tensor` |
| `x[...]` | 按轴局部变换：改名 `A: B`、切片 `A[s]`、单点消维 `A[i]`、切片同步改名 `A[s]: B` |
| `.merge(by=..., to=...)` | 按有序序列 `by` 聚拢并展平为单个新维度 `to` |
| `.split(on=..., to=...)` | 按有序映射 `to={H: 4, D: -1}` 将单轴 `on` 拆分为多个维度 |
| `.unbind(on=...)` | 沿维度 `on` 拆解为 `tuple[NamedTensor, ...]` |
| `.apply(fn, *args, on=None, to=None, **kwargs)` | 桥接逐元素或按 `dim=` 选轴的 PyTorch 函数（支持多返回值元组自动包装） |
| `.via(fn, *args, by=(), to=None, **kwargs)` | 零侵入桥接末尾维 `nn.Module` 或位置算子（自动展平并还原前置自由维） |
