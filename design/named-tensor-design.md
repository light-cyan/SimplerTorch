# simpler-torch 命名维度张量设计规范

## 核心思想
`simpler-torch` 以运行时维度对象（`Axis`）作为张量维度的唯一标识，将多维张量运算建立在具名维度集合与键值映射的关系代数之上，并把线性内存的位置顺序收拢至进出原生 `torch.Tensor` 的边界：
- **内部集合映射，边界显式定序**：在 `simpler-torch` 体系内部，张量的维度形态由维度集合 `frozenset[Axis]` 与长度字典 `dict[Axis, int]` 表征，所有算子均通过 `Axis` 身份直接定位目标维度；位置顺序仅在入口绑定（`bind(tensor, B, L, E)`、`NamedTensor(tensor, B, L, E)` 或 `(tensor, [B, L, E])`）、末尾维模块桥接（`x.via(...)`）与出口导出（`x.tensor(B, L, E)`）边界显式指定。
- **维度角色与瞬时长度解耦，同算子对齐严格等长**：`Axis` 标识特定张量上某一维度的语义角色，单轴切片、同名拼接与变长算子均可沿用原维度名承载更新后的长度；而在同一次多张量运算中，各操作数共有的同名维度或显式配对维度长度必须严格相等（即便长度为 `1` 也严格校验），跨维度广播完全通过对缺失维度自动扩展外积完成。
- **显式 `over=`、`on=`、`by=` 与 `to=` 维度流转**：跨操作数求和缩并消去的无序指标集通过 `over=` 指定（`contract`）；在现有轴上执行归约、拼接与拆解的无序目标维度通过 `on=` 指定（`apply`、`cat`、`unbind`；跨操作数异名配对均通过 `&` 构造 `AxisPair`，多轴场景统一接受任意 `Iterable`，天然支持集合运算）；依赖物理排布次序的源维度序列通过 `by=` 指定有序 `Sequence`（`via`）；生成或换绑结果维度的操作统一通过 `to=` 绑定目标维度。
- **宽进严出与零侵入生态桥接**：多张量函数与二元运算符直接接受 `NamedTensor` 实例或 `(tensor, axes)` 原生二元组并统一返回 `NamedTensor`；通过 `apply` 与 `via` 无侵入桥接 `torch.nn.functional` 函数与原生 `torch.nn.Module` 模块，底层直接映射为原生 PyTorch 算子内核，天然支持 `autograd` 自动求导与 `torch.compile` 整图捕获。


## 维度对象与命名空间

### Axis 对象与跨作用域互通
每个维度由 `Axis(name: str)` 实例表示（要求 `name` 为合法 Python 标识符，否则抛出 `ValueError`）。同名 `Axis` 在创建时按名称驻留为同一实例，使不同函数或不同模块各自声明的同名维度（如局部声明的 `B`、`L`、`E`）在跨函数传参与运算时天然等价互通，且等价关系仅在 `Axis` 实例之间成立。

`Axis` 实例支持下标语法 `ax[index]`，生成绑定了目标维度的下标描述符 `AxisIndex(axis=ax, index=index)`，用于在张量的 `[]` 操作中定位待变换的维度：
- **切片下标**：支持任意正步长与负步长切片（如 `L[:10]`、`L[:-1]`、`S[::-1]`、`S[8:2:-2]`），变换后保留该维度。
- **单点整数下标**：支持正负整数索引（如 `B[0]`、`L[-1]`，整数判定仅接受 `int` 且排除 `bool`），取值后消去该维度。

### 跨操作数配对描述符：AxisPair 与 skip
`Axis` 实例与占位符常量 `skip` 支持通过 `&` 运算符链式组合为配对描述符 `AxisPair`（如 `E & In`、`S & L`、`skip & skip & S & L`）。`AxisPair` 按元素序列驻留为同一可哈希实例，按操作数位置一对一记录各操作数参与配对的维度，`skip` 标识对应位置的操作数跳过该组收缩配对，并可直接放入 `set` 或 `frozenset` 集合中。

### Axes 维度命名空间
`Axes(*names: str)` 实现 `collections.abc.Sequence[Axis]`，接收一个或多个以空白字符分隔维度名的字符串参数，按顺序切分并合并（校验合并结果非空、各项均为合法 Python 标识符、互异且不与 `Axes` 自身属性或方法重名，违反时抛出 `ValueError`），一行构造有序维度命名空间对象并将每个名称绑定为同名属性 `Axis(name)`，同时支持属性读取、下标访问、长度查询与按声明顺序解包赋值：

```python
Ax = Axes("B L S", "H D E")
B, L, S, H, D, E = Ax
# 或直接一行解包声明局部维度变量：
B, L, E = Axes("B L E")
```

### 免字符串声明：`ax` 单例与 `@with_axes` 装饰器
除 `Axis("...")` 与 `Axes("...")` 外，库提供全局单例 `ax` 与函数装饰器 `@with_axes`，支持免字符串声明并复用驻留维度对象：
- **动态取轴与哨兵占位（`ax`）**：读取 `ax` 的任意合法 Python 标识符属性（如 `ax.E`、`ax.C_in`、`ax.L_pred`）均直接返回全局驻留的 `Axis(name)` 实例，跳过 `__xxx__` 魔术属性（抛出 `AttributeError`）；同时 `ax` 作为 `@with_axes` 的占位默认值使用，运行期本身不是 `Axis` 实例，漏加 `@with_axes` 而误将 `ax` 传入算子时会立即报错，静态类型检查下兼容 `Axis` 注解且属性访问推导为 `Axis`。
- **定义期原地绑定（`@with_axes`）**：用于修饰函数与方法（含 `staticmethod` 与 `classmethod`），在定义期一次性扫描目标函数的仅关键字默认参数（`__kwdefaults__`），将默认值为 `ax`（按对象身份 `is ax` 判定，不干扰其他普通 `Axis` 默认参数）的项原地替换为同名驻留实例 `Axis(name)`，并直接返回原函数或原描述符本身；若位置参数默认值（`__defaults__`）中出现 `ax`，则在定义期抛出 `ValueError`，强制要求轴占位参数位于 `*` 之后。函数运行期与普通带常量默认值的函数完全一致，零额外包装开销且天然兼容 `torch.compile(..., fullgraph=True)`。

```python
from simpler_torch import Axis, NamedTensor, ax, bind, with_axes

# 1. 临时按属性免字符串取轴（与 Axis / Axes 同名驻留等价）
x = bind(torch.randn(8, 16, 256), ax.B, ax.L, ax.E)

# 2. 在高频用轴函数签名中用 @with_axes + ax 按行分组声明局部轴变量
@with_axes
def split_heads(
    x: NamedTensor,
    n_heads: int,
    *,
    E: Axis = ax,
    H: Axis = ax, D: Axis = ax,
) -> NamedTensor:
    return x[E: {H: n_heads, D: -1}]
```


## 带轴张量与进出边界

### 入口绑定与一致性校验
`bind(tensor, *axes) -> NamedTensor` 与 `NamedTensor(tensor, *axes)` 在入口边界将位置有序的 `torch.Tensor` 与有序维度序列按位置逐维绑定，既支持直接传入变长 `Axis` 参数（如 `bind(tensor, B, L, E)`、1 维 `bind(tensor, L)`、0 维标量 `bind(tensor)`），也支持传入单个有序序列 `Sequence[Axis]`（如 `list`、`tuple` 或 `Axes` 实例 `bind(tensor, [B, L, E])`）。构造时执行两项形状一致性校验（违反时抛出包含张量形状与维度名的 `ValueError`）：
1. 张量阶数与维度数量相等（`tensor.ndim == len(axes)`，0 维标量张量对应 0 个维度）。
2. 单个张量内部各维度互异（`len(set(axes)) == len(axes)`）。

### 元数据属性与标量接口
`NamedTensor` 对外暴露基于维度名的元数据与标量转换接口：
- `.axes`：返回 `frozenset[Axis]`，表示张量当前持有的维度集合。
- `.shape`：返回 `dict[Axis, int]`（如 `{B: 8, L: 16, E: 256}`），支持通过 `x.shape[D]` 直接按名读取对应维度的当前长度，且两个张量间的 `.shape ==` 比较仅取决于维度与长度映射关系。
- `.ndim`、`.dtype`、`.device`：只读属性，直接返回底层张量的阶数、数据类型与所在设备。
- `.item()` 与 `__bool__()`：分别委托给底层张量的 `.item()` 与 `bool(tensor)`，支持单元素张量提取 Python 标量或直接用于 `if` 条件判断（多元素张量求布尔值时与原生 `torch.Tensor` 一致抛出 `RuntimeError`）。
- `__repr__()`：展示维度长度字典与 `dtype`，如 `NamedTensor({B: 8, L: 16, E: 256}, dtype=torch.float32)`（0 维标量展示标量值与 `dtype`）。

### 出口定序导出：.tensor(*axes)
`x.tensor(*axes) -> torch.Tensor`（同时支持传入单个有序序列 `Sequence[Axis]`，如 `x.tensor([B, L, E])`；0 维标量张量调用 `x.tensor()`）是将 `NamedTensor` 导出为原生 `torch.Tensor` 的定序出口：
- 调用时校验目标维度序列与 `x.axes` 构成严格一一对应（数量等于 `x.ndim` 且维度集合与 `x.axes` 完全一致，违反时抛出指明差异维度的 `ValueError`），将底层张量排列为指定维度顺序后返回。
- 对接模型最终输出返回值，或多输入、多状态等具备复杂位置约定的外部黑盒模块（如 `nn.LSTM`、第三方整块算子）时，通过 `x.tensor(*axes)` 显式声明物理顺序导出，并在需要继续参与具名运算时通过 `bind` 重新绑定为 `NamedTensor`。

```python
B, L, E = Axes("B L E")
x = bind(torch.randn(8, 16, 256), B, L, E)

embed_dim = x.shape[E]                                         # 256
raw_b_l_e = x.tensor(B, L, E)                                  # shape=(8, 16, 256)
raw_b_e_l = x.tensor(B, E, L)                                  # shape=(8, 256, 16)
```


## 按轴下标变换 `[]`

### 局部索引与结构映射
下标操作 `x[...]`（支持传入单项或逗号分隔的多项）专职对括号内指定的维度执行按名局部索引与结构变换，其余维度自动原样保留。各项书写先后顺序完全等价，单次 `[]` 中重复指定同一源维度或输出产生重名维度时均抛出 `ValueError`：
1. **原地切片 `ax[s]`**（如 `x[L[:10]]`、`x[S[::-1]]`）：对维度 `ax` 施加正步长或负步长切片，结果维度保留原名 `ax`。
2. **单点消维索引 `ax[i]`**（如 `x[B[0]]`、`x[L[-1]]`）：在维度 `ax` 上按整数下标 `i` 取值，并从结果维度集合中消去 `ax`。
3. **局部结构映射 `src: dst`**（不接受步长位）：冒号左侧 `src` 为单个源维度（`Axis` 或带切片的 `AxisIndex`）或非空有序源维度序列（`Sequence[Axis | AxisIndex]`，如 `(H, D)`、`[H, D]` 或 `(H[:2], D)`，禁止空序列或无序容器，且单点整数索引不可出现在 `:` 左侧）；冒号右侧 `dst` 为单个目标维度 `Axis` 或非空有序长度映射 `Mapping[Axis, int]`（如 `{H: 4, D: -1}`，支持其中一项填 `-1` 自动推导长度；空映射、多个 `-1`、非 `-1` 负整数、布尔值或长度乘积与源维度总长不匹配时抛出 `ValueError` 或 `TypeError`）。同一映射语法统一承载以下变换，并兼容含 `0` 长度维度的张量：
   - **维度改名 `old_ax: new_ax`**（如 `x[L: S]`、`attn[L: S, S: L]`）：零拷贝将源维度换绑为目标维度，支持同时改名多个维度或对称互换。
   - **切片改名 `ax[s]: new_ax`**（如 `logits[L[:-1]: L_pred]`）：对 `ax` 执行切片 `s` 的同时将结果绑定为 `new_ax`。
   - **单维拆分 `ax: {H: 4, D: -1}`**（如 `x[E: {H: 4, D: -1}]`、`x[E[:128]: {H: 4, D: -1}]`）：严格按映射键插入先后次序将源维度拆分为多个新维度。
   - **多维合并 `(H, D): E`**（如 `x[(H, D): E]`、`x[(H[:2], D): E]`）：严格按 `src` 声明的先后次序聚拢并展平为单一维度 `E`（单元素序列 `(H,): E` 退化为改名）。
   - **局部合拆 `(H, D): {G: 2, D_out: -1}`**：按 `src` 顺序聚拢展平后，再按 `dst` 映射键顺序拆分为目标维度。

```python
B, L, S, H, D, E, G, D_out, In, Out, L_pred = Axes("B L S H D E G D_out In Out L_pred")
x = bind(torch.randn(8, 16, 4, 64), B, L, H, D)
w = bind(torch.randn(256, 512), In, Out)
attn = bind(torch.randn(8, 4, 16, 16), B, H, L, S)

x_kv = x[L: S]                                 # {B: 8, S: 16, H: 4, D: 64}
w_named = w[In: D, Out: H]                     # {D: 256, H: 512}
attn_t = attn[L: S, S: L]                      # 对称互换 L 与 S 角色
sub = x[L[:10], B[0]]                          # 与 x[B[0], L[:10]] 等价 -> {L: 10, H: 4, D: 64}
rev = x[L[::-1]]                               # 负步长翻转 L 维 -> {B: 8, L: 16, H: 4, D: 64}
shifted = x[L[:-1]: L_pred]                    # 错位切片并绑定新轴名 -> {B: 8, L_pred: 15, H: 4, D: 64}
merged = x[(H, D): E]                          # 按 (H, D) 顺序合并 -> {B: 8, L: 16, E: 256}
heads = merged[E: {H: 4, D: -1}]               # 按字典键顺序拆分 -> {B: 8, L: 16, H: 4, D: 64}
grouped = x[(H, D): {G: 2, D_out: -1}]         # 局部合拆一步完成 -> {B: 8, L: 16, G: 2, D_out: 128}
```


## 维度收缩、结构变换与条件选择算子

### contract：同名收缩与异名配对收缩
`contract(*operands, over) -> NamedTensor` 对一个或多个输入操作数（`NamedTensor` 或 `(tensor, axes)`）在 `over` 指定的维度上执行乘积求和收缩，结果持有全部剩余自由维度的集合。

`over` 为必填关键字参数，类型为 `Axis | AxisPair | Iterable[Axis | AxisPair]`，无序接受单个收缩项或任意可迭代收缩项集合（同时支持 `set`、`frozenset`、`list`、`tuple`、`Axes` 等可迭代容器；至少传入 1 个操作数，空操作数调用抛出 `ValueError`）：
- **单个共享维度 `over=D`**：在含有维度 `D` 的操作数之间对齐收缩并消去 `D`，要求持有 `D` 的操作数个数不少于 `min(2, len(operands))`，否则抛出 `ValueError`。
- **跨操作数异名配对 `over=E & In`**：`AxisPair` 将不同操作数的指定维度配对收缩，配对链长度等于操作数个数且至少包含 2 个有效 `Axis` 项，第 `i` 项指定第 `i` 个操作数参与该组收缩的维度（3 个及以上操作数时，其余操作数位置填 `skip`，如 `over=skip & S & L`）。例如 `contract(x, W, over=E & In)` 直接将 `x` 的 `E` 与 `W` 的 `In` 缩并消去；又如 `attn` 持有 `{B, H, L, S}`、`V` 持有 `{B, L, H, D}` 时，`contract(attn, V, over=S & L)` 先将 `attn` 的 `S` 与 `V` 的 `L` 配对消费，保留 `attn` 的查询维 `L`，结果维度集合为 `{B, H, L, D}`。
- **多组无序收缩集合 `over={item_1, item_2, ...}` 或 `over=(item_1, item_2, ...)`**：任意 `Iterable` 容器用于同时执行多组收缩，其中每一项均可为单个共享 `Axis` 或配对 `AxisPair`（如 `over={D, S}`、`over=(D, S)`、`over=[H, S & L]`，或直接通过集合运算传入 `over=(A.axes & B.axes) - {B}`；显式传入空可迭代对象如 `over=()` 或空集合运算结果时自然退化为保留全部维度的乘积）。同一操作数的同一维度在单次调用中仅可被消费一次；同时包含 `AxisPair` 与共享 `Axis` 时，先消费全部 `AxisPair` 再在剩余维度中匹配共享 `Axis`，结果与容器元素顺序无关。

同一收缩组内的配对维度之间，以及剩余自由维度中跨操作数共有的同名维度之间，长度必须严格相等，违反时抛出指明维度名、操作数位置与具体长度的 `ValueError`。

```python
B, L, S, H, D, D_v, E, In, Out = Axes("B L S H D D_v E In Out")
Q = bind(torch.randn(8, 16, 4, 64), B, L, H, D)
K = bind(torch.randn(8, 4, 20, 64), B, H, S, D)
V = bind(torch.randn(8, 4, 20, 32), B, H, S, D_v)
W = (torch.randn(256, 512), [In, Out])
x = bind(torch.randn(8, 16, 256), B, L, E)

scores = contract(Q, K, over=D)                  # 共享轴 D 收缩 -> {B: 8, L: 16, H: 4, S: 20}
chained = contract(Q, K, V, over={D, S})         # 多组无序收缩（set / tuple / list 等价） -> {B: 8, L: 16, H: 4, D_v: 32}
proj = contract(x, W, over=E & In)               # 异名轴配对收缩 -> {B: 8, L: 16, Out: 512}
```

### cat：同名或异名维度拼接
`cat(*operands, on, to=None) -> NamedTensor` 沿 `on` 指定的维度拼接一个或多个张量（空调用抛出 `ValueError`，单操作数调用自然退化为保留或换绑目标维度）：
- **同名维度拼接**：`on` 为单个共享 `Axis`（如 `cat(k_cache, k_new, on=S)`），每个操作数均含有 `S`。`to` 默认为 `None` 时结果沿用维度名 `S`（长度为各输入 `S` 维长度之和）；传入 `to=S_all` 时将拼接结果维绑定为 `S_all`。
- **异名维度配对拼接**：`on` 为与操作数等长且各项均为 `Axis` 的 `AxisPair`（如 `cat(a, b, on=L_a & L_b, to=L)`），依次指定各操作数参与拼接的维度，此时 `to` 为必填参数（长度不匹配、含 `skip` 或未传 `to` 时抛出 `ValueError`）。
- 除拼接维外的其余维度集合在所有操作数间必须一致且同名维度长度严格相等。

### stack 与 unbind：新增维度堆叠与按轴拆解
- **`stack(*operands, to) -> NamedTensor`**：`to` 为必填的新维度名（至少传入 1 个操作数，空调用抛出 `ValueError`）。所有操作数必须具有相同的维度集合与各轴长度，结果维度集合为原维度集合并上 `{to}`（`to` 的长度等于操作数个数）。
- **`unbind(x, on) -> tuple[NamedTensor, ...]`**（同时提供实例方法 `x.unbind(on)`）：沿维度 `on` 拆解张量，返回消去了 `on` 维度的 `NamedTensor` 元组。

### where：按名对齐的三目条件选择
`where(cond, x, y) -> NamedTensor` 根据布尔条件 `cond` 在 `x` 与 `y` 之间逐元素选择：
- `cond` 为布尔类型的 `NamedTensor` 或 `(bool_tensor, axes)`，`x` 与 `y` 均可为 `NamedTensor`、`(tensor, axes)` 或 Python 标量（`int`、`float`、`bool`）。
- 所有参与的非标量操作数校验共有同名维度长度严格相等，对缺失维度自动扩展长度为 `1` 的轴完成广播，结果维度集合为各非标量操作数维度集合的并集。


## 原生函数与神经网络模块桥接（apply 与 via）
`simpler-torch` 提供两类互补的实例方法，分别无侵入桥接按 `dim=` 选轴的函数算子与按末尾位置槽位约定运行的 `torch.nn.Module` 模块。

### apply：逐元素与按轴函数桥接
`x.apply(fn, *args, on=None, to=None, **kwargs)` 用于桥接 `torch` 与 `torch.nn.functional` 中的逐元素变换、按轴归一化、归约与选优算子（禁止在 `**kwargs` 中传入 `keepdim`、`dim`、`dims` 或 `axis`，传入时抛出 `ValueError`；按轴目标统一通过 `on=` 指定，归约消维后统一通过缺失轴按名广播参与后续运算）：
- **逐元素保形变换（`on=None, to=None`）**：适用于与维度排列无关的逐元素算子（如 `F.gelu`、`torch.exp`、`F.dropout`），直接调用 `fn` 作用于底层张量并校验输出 `shape` 与输入一致，结果保留原维度映射。
- **按轴变换与归约（指定无序目标 `on`）**：`on` 的类型为 `Axis | Iterable[Axis] | None`，支持单个 `Axis` 或任意非空互异可迭代维度集合（包括 `set`、`frozenset`、`list`、`tuple`、`Axes`，如 `on=S` 或 `on=x.axes - {B}`；空集合或重复轴抛出 `ValueError`），自动转换为对应的底层整数下标或下标列表作为 `dim=` 传入 `fn`：
  - **显式绑定新轴名（传入单轴 `on` 与 `to`）**：校验输出阶数及除 `on` 外的各轴长度保持一致，无论 `on` 维长度是否变化，一律将输出该维度绑定为 `to`；
  - **保维或单轴变长（`to=None` 且输出阶数等于原阶数）**：校验除 `on` 外的其余各轴长度保持一致（覆盖保长算子如 `F.softmax`、`torch.cumsum` 以及单轴变长算子如 `torch.topk`），结果保留原维度名；
  - **消维归约（`to=None` 且输出阶数等于消去 `on` 后的阶数）**：校验剩余各轴长度与原对应轴一致（如 `torch.sum`、`torch.mean`），结果维度集合移除 `on` 中的维度；
  - 其余输出形状抛出 `ValueError`。
- **多返回值自动封装**：当 `fn` 返回元组（如 `torch.max`、`torch.sort`、`torch.topk` 返回的 `(values, indices)`）时，对元组中的每个张量按相同规则封装为 `NamedTensor` 并返回元组：

```python
pooled = x.apply(torch.mean, on=x.axes - {B})                  # 对除 B 外的全部维度求均值 -> {B}
vals, idxs = scores.apply(torch.topk, 5, on=S)                 # 保留轴名 S，长度变为 5
vals_k, idxs_k = scores.apply(torch.topk, 5, on=S, to=S_top)   # 显式换绑为新轴名 S_top
```

### via：末尾维模块与位置算子桥接
`x.via(fn, *args, by=(), to=None, **kwargs)` 用于桥接原生 `torch.nn.Module`（如 `nn.Linear`、`nn.LayerNorm`、`nn.RMSNorm`、`nn.Embedding`、`nn.Conv2d`、`nn.GroupNorm`）及默认作用于批次后末尾维度的位置算子（如 `F.layer_norm`、`F.linear`），保持模块原始定义、`state_dict` 键名与参数属性完全零侵入：
- **有序槽位参数 `by` 与 `to`**：`by` 的类型为 `Axis | Sequence[Axis]`（默认为 `()`），按模块要求的位置先后次序指定移至末尾的源维度序列；`to` 的类型为 `Axis | Sequence[Axis] | None`（默认为 `None`，即沿用 `by` 的维度序列；传入 `to=()` 表示末尾维度被归约消去），按位置先后次序绑定模块输出的末尾维度（`by` 中存在重复轴时抛出 `ValueError`）。
- **批次规整与维度映射 `(*free, *by) -> (*free, *to)`**：设 `x` 中除 `by` 外的其余前置自由维度为 `free`，调用时将 `by` 排列至末尾并将全部 `free` 维度（含 0 个、1 个或多个自由维，兼容 `0` 长度维度）规整为单一前导批次维 `N`（当 `free` 为空时 `N = 1`），以形状 `(N, *by_sizes)` 调用 `fn(raw, *args, **kwargs)`；校验输出阶数等于 `1 + len(to_axes)` 且首维长度为 `N`（违反时抛出 `ValueError`），随后将首维 `N` 还原为 `free` 各维长度，并将末尾维度按序绑定为 `to_axes`（若 `fn` 返回张量元组，则对每项按相同规则封装并返回元组）：

```python
class MLP(torch.nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.ln = torch.nn.LayerNorm(d_model)
        self.fc1 = torch.nn.Linear(d_model, d_ff)
        self.fc2 = torch.nn.Linear(d_ff, d_model)

    def forward(self, x: NamedTensor) -> NamedTensor:
        E, F_ax = Axes("E F")
        return x + x.via(self.ln, by=E).via(self.fc1, by=E, to=F_ax).apply(F.gelu).via(self.fc2, by=F_ax, to=E)

# 零消耗追加末尾维（Embedding）与多维槽位对齐（Conv2d）：
emb = tokens.via(embed_layer, to=E)                            # {B, L} -> {B, L, E}
feat = video.via(conv2d_layer, by=(C_in, H, W), to=(C_out, H, W))  # {B, T, C_in, H, W} -> {B, T, C_out, H, W}
```


## 运算符与对齐广播

### 对齐与外积广播规则
- **与标量运算**：另一侧为 `int`、`float`、`bool` 时直接与底层张量逐元素运算，支持正向（`x * 0.5`）与反向（`1.0 - x`）调用，维度集合保持原样。
- **张量间运算**：两侧均为带轴张量（或一侧为 `(tensor, axes)` 二元组）时，校验两侧共有同名维度的长度严格相等（违反时抛出包含维度名与两侧长度的 `ValueError`），对各自缺失的维度自动补 `1` 执行外积广播，结果维度集合为两侧维度集合的并集。

消维归约与缺失轴广播可直接组合完成按轴中心化或归一化，两张量的逐元素哈达玛积与跨异名轴外积建议直接使用 `*` 完成：

```python
s_max, _ = scores.apply(torch.max, on=S)
centered = scores - s_max                      # s_max 自动在缺失的 S 维扩展广播
outer = q_vec * k_vec                          # {L} * {S} -> {L, S} 外积
```

### 支持的运算符集合
- **算术运算符**：`+`、`-`、`*`、`/`、`//`、`%`、`**`（全部支持标量与张量的正反向运算），以及单目 `-x`、`+x`、`abs(x)`。
- **比较运算符**：`<`、`<=`、`>`、`>=`、`==`、`!=`，遵循相同的共有轴等长校验与缺失轴外积广播规则，返回 `dtype=torch.bool` 的 `NamedTensor`（例如一维查询位置 `{L}` 与键值位置 `{S}` 比较 `q_pos >= k_pos` 直接外积生成 `{L, S}` 二维布尔掩码）。
- **布尔与按位掩码运算符**：`&`、`|`、`^`（含正反向运算）以及单目取反 `~x`，可直接组合不同维度子集的布尔掩码（如 `(q_pos >= k_pos) & pad_mask` 自动对齐生成 `{B, L, S}` 掩码）。


## 综合使用示例
以下示例完整串联维度声明、同源分流改名、异名权重投影、多头拆分、KV Cache 同名轴拼接、外积因果掩码、位置偏置窗口切片、`where` 掩码选择、`.shape` 按名缩放、多头合并及 `.tensor(*axes)` 边界定序导出：

```python
import math
import torch
import torch.nn.functional as F
from simpler_torch import Axes, bind, cat, contract, where

B, L, S, H, D, E, In, Out = Axes("B L S H D E In Out")

# 1. 入口绑定：输入序列与线性层权重
x = bind(torch.randn(8, 6, 256), B, L, E)
w_q = (torch.randn(256, 256), [In, Out])
w_k = (torch.randn(256, 256), [In, Out])
w_v = (torch.randn(256, 256), [In, Out])

# 2. 同源分流（将键值分支序列维换绑为 S）并投影拆分为多头
x_kv = x[L: S]
Q = contract(x, w_q, over=E & In)[Out: {H: 4, D: -1}]
K_new = contract(x_kv, w_k, over=E & In)[Out: {H: 4, D: -1}]
V_new = contract(x_kv, w_v, over=E & In)[Out: {H: 4, D: -1}]

# 3. 沿同名轴 S 拼接历史 KV Cache（长度由 10 + 6 更新为 16）
k_cache = (torch.randn(8, 4, 10, 64), [B, H, S, D])
v_cache = (torch.randn(8, 4, 10, 64), [B, H, S, D])
K = cat(k_cache, K_new, on=S)
V = cat(v_cache, V_new, on=S)

# 4. 外积比较生成因果掩码 + 预分配位置偏置按轴切片
q_pos = bind(torch.arange(10, 16), L)
k_pos = bind(torch.arange(16), S)
causal_mask = q_pos >= k_pos                               # {L: 6, S: 16}, bool

bias_cache = bind(torch.zeros(2048, 2048), L, S)
attn_bias = bias_cache[L[:6], S[:16]]                      # {L: 6, S: 16}, float

# 5. 注意力打分、where 掩码选择、Softmax、多头合并与出口定序导出
raw_scores = contract(Q, K, over=D) / math.sqrt(Q.shape[D]) + attn_bias
scores = where(causal_mask, raw_scores, -math.inf)
attn = scores.apply(F.softmax, on=S)
out = contract(attn, V, over=S)[(H, D): E]
out_tensor = out.tensor(B, L, E)                           # 导出 torch.Tensor, shape=(8, 6, 256)
```
