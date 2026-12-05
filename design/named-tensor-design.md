# simpler-torch 命名维度张量设计规范

## 核心思想
`simpler-torch` 以运行时维度对象（`Axis`）作为张量维度的唯一标识，将多维张量运算建立在具名维度集合与键值映射的关系代数之上，并把线性内存的位置顺序收拢至进出原生 `torch.Tensor` 的边界：
- **内部集合映射，边界显式定序**：在 `simpler-torch` 体系内部，张量的维度形态由维度集合 `frozenset[Axis]` 与长度字典 `dict[Axis, int]` 表征，所有算子均通过 `Axis` 身份直接定位目标维度；位置顺序仅在入口构造（`TensorWithAxes(tensor, [B, L, E])` 或 `(tensor, [B, L, E])`）与出口导出（`x.tensor(B, L, E)`）两处边界显式指定。
- **维度角色与瞬时长度解耦，同算子对齐严格等长**：`Axis` 标识特定张量上某一维度的语义角色，单轴切片、同名拼接与变长算子均可沿用原维度名承载更新后的长度；而在同一次多张量运算中，各操作数共有的同名维度或显式配对维度长度必须严格相等（即便长度为 `1` 也严格校验），跨维度广播完全通过对缺失维度自动扩展外积完成。
- **显式 `on=` 与 `to=` 维度流转**：所有作用于或消耗既有维度的收缩、拼接、拆解、合并、拆分与按轴函数桥接统一使用 `on=` 指定源维度；所有产生新维度、拆分维度或融合异名维度的操作统一通过 `to=` 绑定目标维度名（单轴变长或同名拼接支持按需传入 `to=` 换绑新名）。
- **宽进严出与薄层原生桥接**：多张量函数与二元运算符直接接受 `TensorWithAxes` 实例或 `(tensor, axes)` 原生二元组并统一返回 `TensorWithAxes`，底层直接映射为原生 `torch.einsum`、切片翻转、视图变形与算术内核，天然支持 `autograd` 自动求导与 `torch.compile` 整图捕获。


## 维度对象与命名空间

### Axis 对象与跨作用域互通
每个维度由 `Axis(name: str)` 实例表示。同名 `Axis` 在创建时按名称驻留为同一实例，使不同函数或不同模块各自声明的同名维度（如局部声明的 `B`、`L`、`E`）在跨函数传参与运算时天然等价互通，且等价关系仅在 `Axis` 实例之间成立。

`Axis` 实例支持下标语法 `ax[index]`，生成绑定了目标维度的下标描述符 `AxisIndex(axis=ax, index=index)`，用于在张量的 `[]` 操作中定位待变换的维度：
- **切片下标**：支持任意正步长与负步长切片（如 `L[:10]`、`L[:-1]`、`S[::-1]`、`S[8:2:-2]`），变换后保留该维度。
- **单点整数下标**：支持正负整数索引（如 `B[0]`、`L[-1]`，整数判定仅接受 `int` 且排除 `bool`），取值后消去该维度。

### Axes 维度命名空间
`Axes(*names: str)` 一行构造维度命名空间对象，每个名称绑定为同名属性 `Axis(name)`，同时支持通过属性读取或按声明顺序直接解包赋值（单次调用内校验名称唯一性，传入重复名称时抛出 `ValueError`）：

```python
Ax = Axes("B", "L", "S", "H", "D", "E")
B, L, S, H, D, E = Ax
# 或直接一行解包声明局部维度变量：
B, L, E = Axes("B", "L", "E")
```


## 带轴张量与进出边界

### 入口构造与一致性校验
`TensorWithAxes(tensor, axes)` 在入口边界将位置有序的 `torch.Tensor` 与有序维度序列 `axes`（仅接受 `list`、`tuple` 或 `Axes` 实例，且元素均为 `Axis`）按位置逐维绑定。构造时执行两项校验，违反时抛出包含张量形状与维度名的 `ValueError`（传入非有序容器或非 `Axis` 元素时抛出 `TypeError`）：
1. 张量阶数与维度数量相等（`tensor.ndim == len(axes)`，0 维标量张量对应空序列 `[]`）。
2. 单个张量内部各维度互异（`len(set(axes)) == len(axes)`）。

### 元数据属性与标量接口
`TensorWithAxes` 对外暴露基于维度名的元数据与标量转换接口：
- `.axes`：返回 `frozenset[Axis]`，表示张量当前持有的维度集合。
- `.shape`：返回 `dict[Axis, int]`（如 `{B: 8, L: 16, E: 256}`），支持通过 `x.shape[D]` 直接按名读取对应维度的当前长度，且两个张量间的 `.shape ==` 比较仅取决于维度与长度映射关系。
- `.ndim`、`.dtype`、`.device`：只读属性，直接返回底层张量的阶数、数据类型与所在设备。
- `.item()` 与 `__bool__()`：分别委托给底层张量的 `.item()` 与 `bool(tensor)`，支持单元素张量提取 Python 标量或直接用于 `if` 条件判断（多元素张量求布尔值时与原生 `torch.Tensor` 一致抛出 `RuntimeError`）。
- `__repr__()`：展示维度长度字典与 `dtype`，如 `TensorWithAxes({B: 8, L: 16, E: 256}, dtype=torch.float32)`（0 维标量展示标量值与 `dtype`）。

### 出口定序导出：.tensor(*axes)
`x.tensor(*axes) -> torch.Tensor`（同时支持传入单个有序序列 `list`、`tuple` 或 `Axes` 实例，如 `x.tensor([B, L, E])`；0 维标量张量调用 `x.tensor()`）是将 `TensorWithAxes` 导出为原生 `torch.Tensor` 的定序出口：
- 调用时校验目标维度序列与 `x.axes` 构成严格一一对应（数量等于 `x.ndim` 且维度集合与 `x.axes` 完全一致，违反时抛出指明差异维度的 `ValueError`），将底层张量排列为指定维度顺序后返回。
- 对接依赖固定维度顺序的外部原生接口（如默认作用于末尾维度的 `F.layer_norm`、`nn.Linear` 或模型输出返回值）时，通过 `x.tensor(*axes)` 显式声明物理顺序导出，并在需要继续参与具名运算时重新封装为 `TensorWithAxes`。

```python
B, L, E = Axes("B", "L", "E")
x = TensorWithAxes(torch.randn(8, 16, 256), [B, L, E])

embed_dim = x.shape[E]                                         # 256
normed = TensorWithAxes(F.layer_norm(x.tensor(B, L, E), (embed_dim,)), [B, L, E])
raw_b_e_l = normed.tensor(B, E, L)                             # shape=(8, 256, 16)
```


## 按轴下标变换 `[]`

### 四类局部维度操作
下标操作 `x[...]`（支持传入单项或逗号分隔的多项）专职对括号内指定的维度执行按名局部变换，其余维度自动原样保留。括号内每一项对应一个待操作的源维度，各项书写先后顺序完全等价（单次 `[]` 中重复指定同一源维度时抛出 `ValueError`）：
1. **维度改名 `old_ax: new_ax`**（如 `x[L: S]`）：零拷贝将维度 `old_ax` 换绑为 `new_ax`。支持单次同时改名多个维度，包括直接对称互换两个维度名（如 `attn[L: S, S: L]`）。
2. **按轴切片 `ax[s]`**（如 `x[L[:10]]`、`x[S[::-1]]`）：对维度 `ax` 施加正步长或负步长切片，结果维度保留原名 `ax`。
3. **单点消维索引 `ax[i]`**（如 `x[B[0]]`、`x[L[-1]]`）：在维度 `ax` 上按整数下标 `i` 取值，并从结果维度集合中消去 `ax`。
4. **切片同时改名 `ax[s]: new_ax`**（如 `logits[L[:-1]: L_pred]`）：对维度 `ax` 执行切片 `s` 的同时将结果维度绑定为 `new_ax`（仅适用于切片下标；若冒号左侧为单点整数索引则抛出 `ValueError`）。

若改名后的维度与张量保留的其他维度重名，由构造校验抛出 `ValueError`。

```python
B, L, S, H, D, In, Out, L_pred = Axes("B", "L", "S", "H", "D", "In", "Out", "L_pred")
x = TensorWithAxes(torch.randn(8, 16, 4, 64), [B, L, H, D])
w = TensorWithAxes(torch.randn(256, 512), [In, Out])
attn = TensorWithAxes(torch.randn(8, 4, 16, 16), [B, H, L, S])

x_kv = x[L: S]                                 # {B: 8, S: 16, H: 4, D: 64}
w_named = w[In: D, Out: H]                     # {D: 256, H: 512}
attn_t = attn[L: S, S: L]                      # 对称互换 L 与 S 角色
sub = x[L[:10], B[0]]                          # 与 x[B[0], L[:10]] 等价 -> {L: 10, H: 4, D: 64}
rev = x[L[::-1]]                               # 负步长翻转 L 维 -> {B: 8, L: 16, H: 4, D: 64}
shifted = x[L[:-1]: L_pred]                    # 错位切片并绑定新轴名 -> {B: 8, L_pred: 15, H: 4, D: 64}
```


## 维度收缩、结构变换与条件选择算子

### contract：同名收缩、异名配对收缩与外积
`contract(*operands, on=()) -> TensorWithAxes` 对一个或多个输入操作数（`TensorWithAxes` 或 `(tensor, axes)`）在 `on` 指定的维度上执行乘积求和收缩，结果持有全部剩余自由维度的集合。

`on` 通过区分单个 `Axis`、元组 `tuple` 与列表 `list` 表达不同收缩关系（至少传入 1 个操作数，空调用抛出 `ValueError`）：
- **单个共享维度 `on=D`**：在含有维度 `D` 的操作数之间对齐收缩并消去 `D`，要求持有 `D` 的操作数个数不少于 `min(2, len(operands))`，否则抛出 `ValueError`。
- **跨操作数配对元组 `on=(ax_0, ax_1, ...)`**：`tuple` 专用于将不同操作数的异名维度配对收缩，元组长度等于操作数个数且至少包含 2 个有效 `Axis` 项，第 `i` 项指定第 `i` 个操作数参与该组收缩的维度（3 个及以上操作数时，其余操作数位置填 `None`）。例如 `contract(x, W, on=(E, In))` 直接将 `x` 的 `E` 与 `W` 的 `In` 缩并消去；又如 `attn` 持有 `{B, H, L, S}`、`V` 持有 `{B, L, H, D}` 时，`contract(attn, V, on=(S, L))` 先将 `attn` 的 `S` 与 `V` 的 `L` 配对消费，保留 `attn` 的查询维 `L`，结果维度集合为 `{B, H, L, D}`。
- **多维收缩列表 `on=[item_1, item_2, ...]`**：`list` 专用于同时执行多组收缩，列表中每一项均可为单个共享 `Axis` 或配对 `tuple`（如 `on=[D, S]` 或 `on=[H, (S, L)]`）。同一操作数的同一维度在单次调用中仅可被消费一次；列表中同时包含配对元组与共享单轴时，先消费全部配对元组再在剩余维度中匹配共享单轴，列表中各项书写顺序等价。
- **外积与逐元素相乘 `on=()`**：保留全部输入维度，共有同名维度对齐相乘，各自独有维度张成外积。

同一收缩组内的配对维度之间，以及剩余自由维度中跨操作数共有的同名维度之间，长度必须严格相等，违反时抛出指明维度名、操作数位置与具体长度的 `ValueError`。

```python
B, L, S, H, D, D_v, E, In, Out = Axes("B", "L", "S", "H", "D", "D_v", "E", "In", "Out")
Q = TensorWithAxes(torch.randn(8, 16, 4, 64), [B, L, H, D])
K = TensorWithAxes(torch.randn(8, 4, 20, 64), [B, H, S, D])
V = TensorWithAxes(torch.randn(8, 4, 20, 32), [B, H, S, D_v])
W = (torch.randn(256, 512), [In, Out])
x = TensorWithAxes(torch.randn(8, 16, 256), [B, L, E])

scores = contract(Q, K, on=D)                    # 共享轴 D 收缩 -> {B: 8, L: 16, H: 4, S: 20}
chained = contract(Q, K, V, on=[D, S])           # 多操作数连乘收缩 -> {B: 8, L: 16, H: 4, D_v: 32}
proj = contract(x, W, on=(E, In))                # 异名轴配对收缩 -> {B: 8, L: 16, Out: 512}
outer = contract(Q[B[0], H[0], D[0]], K[B[0], H[0], D[0]])  # on=() 外积 -> {L: 16, S: 20}
```

### cat：同名或异名维度拼接
`cat(*operands, on, to=None) -> TensorWithAxes` 沿 `on` 指定的维度拼接一个或多个张量（空调用抛出 `ValueError`，单操作数调用自然退化为保留或换绑目标维度）：
- **同名维度拼接**：`on` 为单个共享 `Axis`（如 `cat(k_cache, k_new, on=S)`），每个操作数均含有 `S`。`to` 默认为 `None` 时结果沿用维度名 `S`（长度为各输入 `S` 维长度之和）；传入 `to=S_all` 时将拼接结果维绑定为 `S_all`。
- **异名维度配对拼接**：`on` 为与操作数等长的维度元组（如 `cat(a, b, on=(L_a, L_b), to=L)`），依次指定各操作数参与拼接的维度，此时 `to` 为必填参数。
- 除拼接维外的其余维度集合在所有操作数间必须一致且同名维度长度严格相等。

### stack 与 unbind：新增维度堆叠与按轴拆解
- **`stack(*operands, to) -> TensorWithAxes`**：`to` 为必填的新维度名（至少传入 1 个操作数，空调用抛出 `ValueError`）。所有操作数必须具有相同的维度集合与各轴长度，结果维度集合为原维度集合并上 `{to}`（`to` 的长度等于操作数个数）。
- **`unbind(x, on) -> tuple[TensorWithAxes, ...]`**（同时提供实例方法 `x.unbind(on)`）：沿维度 `on` 拆解张量，返回消去了 `on` 维度的 `TensorWithAxes` 元组。

### merge 与 split：多维合并与单维拆分
- **`x.merge(on, to) -> TensorWithAxes`**：`on` 为待合并的非空有序维度序列（`list`、`tuple` 或 `Axes` 实例，如 `on=[H, D]`，空序列抛出 `ValueError`，单轴序列自然退化为该轴换绑），`to` 为必填的合并后维度名。严格按照 `on` 声明的维度先后次序聚拢并展平为单一维度 `to`，并支持含 `0` 长度维度的张量。
- **`x.split(on, to) -> TensorWithAxes`**：`on` 为待拆分的单个维度，`to` 为必填的非空 `{新维度: 长度}` 有序字典（如 `to={H: 4, D: -1}`，空字典抛出 `ValueError`，支持其中一项填 `-1` 自动推导长度），严格按照字典键声明的先后次序将 `on` 拆分为对应的新维度。

### where：按名对齐的三目条件选择
`where(cond, x, y) -> TensorWithAxes` 根据布尔条件 `cond` 在 `x` 与 `y` 之间逐元素选择：
- `cond` 为布尔类型的 `TensorWithAxes` 或 `(bool_tensor, axes)`，`x` 与 `y` 均可为 `TensorWithAxes`、`(tensor, axes)` 或 Python 标量（`int`、`float`、`bool`）。
- 所有参与的非标量操作数校验共有同名维度长度严格相等，对缺失维度自动扩展长度为 `1` 的轴完成广播，结果维度集合为各非标量操作数维度集合的并集。


## 通用算子桥接（apply）
`x.apply(fn, *args, on=None, to=None, **kwargs)` 用于桥接 `torch` 与 `torch.nn.functional` 中的逐元素变换、归一化、归约与选优算子：
- **逐元素保形变换（`on=None, to=None`）**：适用于与维度排列无关的逐元素算子（如 `F.gelu`、`torch.exp`、`F.dropout`），直接调用 `fn` 作用于底层张量并校验输出 `shape` 与输入一致，结果保留原维度映射。
- **按轴变换与归约（指定 `on`）**：`on` 可为单个 `Axis` 或多轴列表 `list[Axis]`，自动转换为对应的底层整数下标或下标列表作为 `dim=` 传入 `fn`：
  - **显式绑定新轴名（传入单轴 `on` 与 `to`）**：校验输出阶数及除 `on` 外的各轴长度保持一致，无论 `on` 维长度是否变化，一律将输出该维度绑定为 `to`；
  - **保维或单轴变长（`to=None` 且输出阶数等于原阶数）**：校验除 `on` 外的其余各轴长度保持一致（覆盖保长算子如 `F.softmax`、`torch.cumsum` 以及单轴变长算子如 `torch.topk`），结果保留原维度名；
  - **消维归约（`to=None` 且输出阶数等于消去 `on` 后的阶数）**：校验剩余各轴长度与原对应轴一致（如 `torch.sum`、`torch.mean`），结果维度集合移除 `on` 中的维度；
  - 其余输出形状抛出 `ValueError`。
- **多返回值自动封装**：当 `fn` 返回元组（如 `torch.max`、`torch.sort`、`torch.topk` 返回的 `(values, indices)`）时，对元组中的每个张量按相同规则封装为 `TensorWithAxes` 并返回元组：

```python
vals, idxs = scores.apply(torch.topk, 5, on=S)                 # 保留轴名 S，长度变为 5
vals_k, idxs_k = scores.apply(torch.topk, 5, on=S, to=S_top)   # 显式换绑为新轴名 S_top
```


## 运算符与对齐广播

### 对齐与外积广播规则
- **与标量运算**：另一侧为 `int`、`float`、`bool` 时直接与底层张量逐元素运算，支持正向（`x * 0.5`）与反向（`1.0 - x`）调用，维度集合保持原样。
- **张量间运算**：两侧均为带轴张量（或一侧为 `(tensor, axes)` 二元组）时，校验两侧共有同名维度的长度严格相等（违反时抛出包含维度名与两侧长度的 `ValueError`），对各自缺失的维度自动补 `1` 执行外积广播，结果维度集合为两侧维度集合的并集。

消维归约与缺失轴广播可直接组合完成按轴中心化或归一化：

```python
s_max, _ = scores.apply(torch.max, on=S)
centered = scores - s_max                      # s_max 自动在缺失的 S 维扩展广播
```

### 支持的运算符集合
- **算术运算符**：`+`、`-`、`*`、`/`、`//`、`%`、`**`（全部支持标量与张量的正反向运算），以及单目 `-x`、`+x`、`abs(x)`。
- **比较运算符**：`<`、`<=`、`>`、`>=`、`==`、`!=`，遵循相同的共有轴等长校验与缺失轴外积广播规则，返回 `dtype=torch.bool` 的 `TensorWithAxes`（例如一维查询位置 `{L}` 与键值位置 `{S}` 比较 `q_pos >= k_pos` 直接外积生成 `{L, S}` 二维布尔掩码）。
- **布尔与按位掩码运算符**：`&`、`|`、`^`（含正反向运算）以及单目取反 `~x`，可直接组合不同维度子集的布尔掩码（如 `(q_pos >= k_pos) & pad_mask` 自动对齐生成 `{B, L, S}` 掩码）。


## 综合使用示例
以下示例完整串联维度声明、同源分流改名、异名权重投影、多头拆分、KV Cache 同名轴拼接、外积因果掩码、位置偏置窗口切片、`where` 掩码选择、`.shape` 按名缩放、多头合并及 `.tensor(*axes)` 边界定序导出：

```python
import math
import torch
import torch.nn.functional as F
from simpler_torch import Axes, TensorWithAxes, cat, contract, where

B, L, S, H, D, E, In, Out = Axes("B", "L", "S", "H", "D", "E", "In", "Out")

# 1. 入口绑定：输入序列与线性层权重
x = TensorWithAxes(torch.randn(8, 6, 256), [B, L, E])
w_q = (torch.randn(256, 256), [In, Out])
w_k = (torch.randn(256, 256), [In, Out])
w_v = (torch.randn(256, 256), [In, Out])

# 2. 同源分流（将键值分支序列维换绑为 S）并投影拆分为多头
x_kv = x[L: S]
Q = contract(x, w_q, on=(E, In))[Out: E].split(on=E, to={H: 4, D: -1})
K_new = contract(x_kv, w_k, on=(E, In))[Out: E].split(on=E, to={H: 4, D: -1})
V_new = contract(x_kv, w_v, on=(E, In))[Out: E].split(on=E, to={H: 4, D: -1})

# 3. 沿同名轴 S 拼接历史 KV Cache（长度由 10 + 6 更新为 16）
k_cache = (torch.randn(8, 4, 10, 64), [B, H, S, D])
v_cache = (torch.randn(8, 4, 10, 64), [B, H, S, D])
K = cat(k_cache, K_new, on=S)
V = cat(v_cache, V_new, on=S)

# 4. 外积比较生成因果掩码 + 预分配位置偏置按轴切片
q_pos = TensorWithAxes(torch.arange(10, 16), [L])
k_pos = TensorWithAxes(torch.arange(16), [S])
causal_mask = q_pos >= k_pos                               # {L: 6, S: 16}, bool

bias_cache = TensorWithAxes(torch.zeros(2048, 2048), [L, S])
attn_bias = bias_cache[L[:6], S[:16]]                      # {L: 6, S: 16}, float

# 5. 注意力打分、where 掩码选择、Softmax、多头合并与出口定序导出
raw_scores = contract(Q, K, on=D) / math.sqrt(Q.shape[D]) + attn_bias
scores = where(causal_mask, raw_scores, -math.inf)
attn = scores.apply(F.softmax, on=S)
out = contract(attn, V, on=S).merge(on=[H, D], to=E)
out_tensor = out.tensor(B, L, E)                           # 导出 torch.Tensor, shape=(8, 6, 256)
```
