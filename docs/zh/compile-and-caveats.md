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
各算子的常规参数语义与用法见 [使用教程](tutorial.md)，本节聚焦运行期边界约束与易错陷阱。

### 同名维度长度为 `1` 拒绝隐式广播
在二元运算、`where` 以及 `contract` 自由维度对齐中（见 [使用教程 §5](tutorial.md#5-运算符与按名对齐广播)），共有同名轴出现 `1` 对 `N > 1` 时直接抛出 `ValueError` 而非隐式广播。若需沿该维度广播，应先在单侧通过单点索引 `A[0]` 或归约消去该轴，或用不同 `Axis` 名称区分两个维度。

### `Axis` / `Axes` / `ax` 命名与保留字限制
- 维度名须满足 `name.isidentifier()`（不含空格、连字符或前导数字；`Axes(...)` 中的空白字符用作分隔符）。
- `Axes(...)` 拒绝重复名称及与 `Axes` 属性或 `Sequence` 方法（如 `_axes`、`count`、`index`）冲突的名称。
- `ax` 不可修改，访问 `__xxx__` 魔术属性或非法标识符以及赋值、删除属性均抛出 `AttributeError`。

### `apply` 与 `via` 桥接边界陷阱
- **`apply` 禁止关键字与 `to=` 阶数限制**（见 [使用教程 §7](tutorial.md#7-原生函数与-nnmodule-桥接apply-与-via)）：传入 `keepdim`、`dim`、`dims` 或 `axis` 会抛出 `ValueError`（归约后直接利用缺轴广播参与后续运算）；`to=` 仅允许在 `on` 为单个 `Axis` 且 `fn` 不改变张量总阶数时使用。
- **`via` 在空轴序列下的 1D `(N,)` 形状契约**（见 [使用教程 §7](tutorial.md#7-原生函数与-nnmodule-桥接apply-与-via)）：`fn` 接收 `(N, *by_sizes)` 并须返回阶数等于 `1 + len(to_axes)` 且首维长度为 `N` 的张量（违反时抛出 `ValueError`）；尤其当 `by=()` 时输入为 1D `(N,)`，当 `to=()` 时返回值也须保留首维 `N` 为 1D `(N,)` 而非 0D 标量。

### 多操作数 `contract`、`cat` 与 `where` 常见误区
- **`contract` 共享轴的最小持有数**（见 [使用教程 §6](tutorial.md#6-缩并拼接与条件选择)）：传入 2 个及以上操作数时，共享轴 `over=D` 至少需出现在 2 个操作数中（仅单操作数持有会抛出 `ValueError`；单张量求和请单独调用 `contract(x, over=D)` 或 `x.apply(torch.sum, on=D)`）。
- **`AxisPair` 长度对齐与 `skip` 限制**：`contract` 中每个 `AxisPair` 长度须严格等于操作数个数且至少含 2 个有效 `Axis`（未参与位置不可省略 `& storch.skip`）；`cat` 中的 `AxisPair` 禁止包含 `storch.skip` 且必须指定 `to=`。
- **`where` 严格要求 `torch.bool` 掩码**：传入整型或浮点 `cond` 会抛出 `TypeError`，需先显式转为布尔张量。

### 比较运算符 `==`、`!=` 与不可哈希性
`NamedTensor` 与 `NamedTensor`、`(torch.Tensor, axes)` 元组或 Python 标量执行 `==` / `!=` 时，返回 `torch.bool` 类型的逐元素比较 `NamedTensor`；对其他不支持的类型返回 `NotImplemented`，Python 随后会尝试调用对方的比较方法，仅在双方均未处理时才回退为标准对象身份比较（如 `x == None` 为 `False`，`x != None` 为 `True`）。由于重载了 `==`，`NamedTensor` 实例不可哈希，不能作为 `dict` 键或放入 `set`。
