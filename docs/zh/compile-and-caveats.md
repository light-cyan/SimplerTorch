# 编译、自动求导与注意事项
[English](../en/compile-and-caveats.md) | 简体中文

本文档汇总 `simpler-torch` 在 `torch.compile`、`autograd`、性能权衡以及各算子边界约束中的关键准则与常见误区。


## 1. `torch.compile(fullgraph=True, dynamic=True)` 使用准则

### 以原生 `torch.Tensor` 作为编译图边界
推荐在被 `torch.compile` 包装的函数或 `nn.Module.forward` 入口处调用 `storch.bind(raw, ...)`，在出口处调用 `.tensor(*axes)` 返回原生 `torch.Tensor`：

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

### 可在被编译函数内部局部使用 `Axis`、`Axes` 与 `ax`
`Axis` 与 `AxisPair` 按名称全局驻留并在追踪期完成常量折叠。在被编译函数内部直接编写 `B, L, E = storch.Axes("B L E")` 或通过 `ax.B` 读取维度对象，不会引起图断裂，也不会导致重复编译。

### 动态形状下的整图捕获与跨尺寸复用
在 `torch.compile(..., fullgraph=True, dynamic=True)` 模式下，`NamedTensor.__getitem__` 对负步长切片（如 `x[L[::-1]]`、`x[L[8:2:-2]]`、`x[L[-1:-5:-2]]`）采用无分支符号换算与翻转实现。需区分**整图捕获（无图断裂）**与**跨尺寸复用同一张图**：在常规非空动态尺寸变化下可复用同一编译图；当输入尺寸跨越 0/1 特化或切片结果长度变为 0/1 等边界时，PyTorch `dynamic=True` 仍可能按自身守卫规则触发少量重编译，但所有尺寸均保持整图捕获。项目当前的动态整图测试基于 `aot_eager` 后端验证。

### 会导致图断裂或追踪失败的写法
- **不要用张量值驱动 Python 控制流**：将 `NamedTensor` 直接用于 `if` / `while` 条件（触发 `bool(x)`），或将 `.item()` 提取出的标量用于 Python 分支判断，都会破坏整图捕获；条件选择请改用 `storch.where(cond, a, b)`。单独调用 `.item()` 能否被整图捕获取决于后续用法与编译配置，在编译区内应尽量避免依赖标量同步。
- **保持动态尺寸的符号计算链条**：通过 `x.shape[L]` 获取动态长度后，可直接传入 `torch.arange`、切片边界或算术表达式，避免中途强制转换为普通 Python 标量触发数值特化。


## 2. 自动求导、确定性与性能权衡
- **完整支持 PyTorch 自动求导**：`bind`、`.tensor(*axes)`、`.detach()`、`.clone()`、`.to(...)`、`[]`（含正负步长切片与 `src: dst` 改名、互换、拆轴、合轴及局部合拆）、`contract`、`cat`、`stack`、`unbind`、`where`、`apply`、`via` 以及运算符底层均直接映射为原生 PyTorch 算子，可微运算的梯度会完整反向传播至输入张量与 `nn.Module` 参数。
- **无序集合参数的确定性执行**：向 `contract(..., over=...)` 或 `apply(..., on=...)` 传入 `set` / `frozenset` 等无序容器时，库内部会以确定性顺序生成底层 `torch.einsum` 参数或 `dim` 列表，保证多次执行与编译追踪得到一致的计算图结构。
- **Eager 模式的 Python 调度开销**：每次运算都需要执行维度集合校验并构造新的 `NamedTensor` 包装对象。对于包含大量小张量、碎算子的模型，Eager 模式下会引入一定的 CPU 调度开销；使用 `torch.compile` 成功捕获后，轴名校验与处理可在追踪期完成。
- **物理连续性与隐式内存拷贝**：按名对齐（如二元广播对齐、`via` 末尾维重排、`.tensor(*axes)` 定序导出）在底层可能触发 `permute` 及后续的连续性重排拷贝。`.tensor(*axes)` 导出指定维序后，当 FlashAttention、Triton 等自定义核函数要求连续 stride 时，再在原生层显式调用 `.contiguous()`。


## 3. 接口约束与常见误区

### 同名维度拒绝长度为 `1` 的隐式广播
在二元运算、`where` 以及 `contract` 的自由维度对齐中，共有同名轴必须长度完全相等：同名轴 `1` 对 `1` 合法，`1` 对 `N > 1` 抛出 `ValueError`，仅单侧持有的轴自动广播。若需要沿某一维度广播，应确保只在一个操作数上保留该轴（例如通过单点索引 `A[0]` 或归约算子消去该轴，或用不同 `Axis` 区分两个维度）。

### `Axis` / `Axes` / `ax` 命名与保留字限制
- 单个维度名称必须满足 `name.isidentifier()`，不能包含空格、连字符或以数字开头（`Axes(...)` 字符串参数中的空白字符用作名称分隔符）。
- 同一次 `Axes(...)` 调用中不能出现重复名称，也不能与 `Axes` 自身属性或 `Sequence` 方法（如 `_axes`、`count`、`index`）重名。
- `ax.<name>` 跳过 `__xxx__` 魔术属性并要求合法标识符，且对象本身不可修改（非法访问、赋值或删除均抛出 `AttributeError`）。

### `apply` 的禁止参数与使用边界
- 调用 `x.apply(fn, ...)` 时禁止在关键字参数中传入 `keepdim`、`dim`、`dims` 或 `axis`（传入会直接抛出 `ValueError`）；归约后若需与原张量继续运算，直接利用缺失轴自动广播即可。
- `to` 参数仅允许在 `on` 为单个 `Axis` 且 `fn` 不改变张量总维数时使用（例如 `vals, idxs = scores.apply(torch.topk, 3, on=S, to=TopK)`）。
- 不传 `on` 时，`apply` 视为逐元素保形变换，要求输出形状与输入完全一致。

```python
# 归约移除 L 轴后直接相减，自动按缺失轴广播
centered = x - x.apply(torch.mean, on=L)
```

### `via` 的前导批次展平与输入输出形状约定
`x.via(fn, *args, by=(), to=None, **kwargs)` 在调用 `fn` 前，会将除 `by` 之外的全部自由维度展平为单一前导维 `N`（无自由维度时 `N = 1`），以形状 `(N, *by_sizes)` 传入 `fn`（当 `by=()` 时输入为 1D 形状 `(N,)`）。调用返回后，要求输出形状满足维度数等于 `1 + len(to_axes)` 且首维长度为 `N`（当 `to=()` 时输出为 1D 形状 `(N,)`），随后将首维还原为原自由维度并按序绑定末尾维度为 `to_axes`（`to=None` 时默认沿用 `by`）。不符合该形状约定的输出会抛出 `ValueError`。

### `contract` 与 `cat` 参数规范
- `contract(*operands, over=...)` 的 `over` 为必填关键字参数；无缩并维度时需显式传入空可迭代对象（如 `over=()`）。两张量的哈达玛积或跨异名轴外积建议直接使用 `*`。
- 多操作数调用 `contract` 时，共享轴 `over=D` 要求至少 2 个操作数持有 `D`（若其中仅有一个操作数持有 `D` 会抛出 `ValueError`；单张量沿轴求和请单独调用 `contract(x, over=D)` 或 `x.apply(torch.sum, on=D)`）。
- `contract` 中的配对 `AxisPair` 长度必须严格等于操作数个数且至少包含 2 个有效 `Axis`，三操作数及以上时未参与配对的位置不能省略 `& storch.skip`。
- `cat(*operands, on=..., to=None)` 在 `on` 为异名配对 `AxisPair`（如 `L_a & L_b`）时，必须传入 `to=` 指定拼接后的目标维度名，且配对链中不允许包含 `storch.skip`。

### `where` 条件类型限制
`storch.where(cond, x, y)` 严格要求 `cond.dtype is torch.bool`。传入整型或浮点掩码会抛出 `TypeError`，需先显式转换为布尔类型或通过比较运算符生成。

### 比较运算符 `==`、`!=` 与不可哈希性
`NamedTensor` 与 `NamedTensor`、`(torch.Tensor, axes)` 元组或 Python 标量执行 `==` / `!=` 时，返回 `torch.bool` 类型的逐元素比较 `NamedTensor`；对其他不支持的类型返回 `NotImplemented`，Python 随后会尝试调用对方的比较方法，仅在双方均未处理时才回退为标准对象身份比较（如 `x == None` 为 `False`，`x != None` 为 `True`）。由于重载了 `==`，`NamedTensor` 实例不可哈希，不能作为 `dict` 键或放入 `set`。
