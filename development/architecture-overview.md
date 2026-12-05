# simpler-torch 项目结构与开发概览

## 核心架构思想
`simpler-torch` 在公开语义层将张量维度建模为集合映射，在实现层通过私有字段 `_tensor: torch.Tensor` 与 `_axes: list[Axis]` 维护底层线性存储与具名维度的对应关系：
- **内部顺序封装与边界定序**：内部算子通过按名查找 `_axes` 动态完成维度对齐、收缩与重塑，所有位置顺序转换集中在入口 `TensorWithAxes(tensor, axes)` 与出口 `x.tensor(*axes)` 两端处理。
- **零追踪阻抗与整图编译透明**：维度元数据采用按名实例驻留与轻量普通对象表示，全部张量运算直接落到底层 `torch.einsum`、`permute`、`reshape`、`flip`、切片、`cat`、`stack`、`unbind` 与 `where` 原生算子，确保 `autograd` 反向传播与 `torch.compile(..., fullgraph=True)` 整图无断裂捕获。


## 目录与模块划分
包发布名为 `simpler-torch`，Python 导入包名为 `simpler_torch`，工程目录与模块职责划分如下：
- `pyproject.toml`：包元数据、构建系统与 `torch` 运行依赖配置。
- `simpler_torch/axis.py`：实现基于 `__new__` 按名驻留实例的 `Axis`、`AxisIndex` 下标描述符，以及支持属性读取、顺序解包与单次声明查重的 `Axes` 维度命名空间类。
- `simpler_torch/tensor.py`：实现 `TensorWithAxes` 核心封装（私有 `_tensor` 与 `_axes`、公开 `.axes` `frozenset` 与 `.shape` `dict`、定序导出 `.tensor(*axes)`、`.item()`、`__bool__`）、宽进转换辅助函数 `as_tensor_with_axes`、按轴局部下标 `__getitem__`、`merge`、`split`、`unbind`、`apply` 以及算术、比较与布尔掩码运算符。
- `simpler_torch/ops.py`：实现多张量顶层函数 `contract`、`cat`、`stack`、`unbind` 与 `where`。
- `simpler_torch/__init__.py`：统一导出公开符号 `Axis`、`Axes`、`AxisIndex`、`TensorWithAxes`、`contract`、`cat`、`stack`、`unbind`、`where`。
- `tests/`：按维度与下标变换、结构算子与代数广播、自动求导与整图编译组织的自动化测试目录。


## 核心实现机制

### 实例驻留与编译期追踪兼容
`Axis.__new__(cls, name)` 调用带 `@torch.compiler.assume_constant_result` 装饰器的模块级驻留函数 `_intern_axis(name)`，在模块级字典 `_AXIS_POOL: dict[str, Axis]` 中按维度名驻留唯一实例，且仅在首次创建时于 `__new__` 内绑定 `name` 属性（省略 `__init__`），直接继承 Python 原生 `object.__hash__` 与 `object.__eq__`。该机制在保证跨作用域同名 `Axis` 等价的同时，使 `{H: 4, D: -1}` 等字典字面量与编译函数内首次声明的新维度名均可直接通过 TorchDynamo 常量折叠；`Axes(*names)` 作为普通轻量类实例构造并绑定属性，可在 `@torch.compile(fullgraph=True)` 作用域内直接声明与解包。

### 局部整数动态映射与收缩绑定
`contract` 在每次调用时分两步构造 `torch.einsum` 的子列表参数：
1. 先解析 `on` 中的所有配对元组（校验至少 2 个有效 `Axis` 项、各轴等长且同一操作数同一维度仅消费一次），按操作数位置消费参与收缩的轴并分配紧凑整数下标；再在各操作数剩余未消费维度中匹配全部共享单轴项（校验持有该轴的操作数个数 `>= min(2, len(operands))` 及等长）并分配整数下标。
2. 再遍历各操作数剩余的自由轴，校验跨操作数同名自由轴长度相等并为每个唯一自由轴分配后续整数下标，一次性调用 `torch.einsum(t0, ids0, t1, ids1, ..., out_ids)`。

### 按轴局部索引、负步长翻转与同步改名
`TensorWithAxes.__getitem__` 将括号内各项映射至 `self._axes` 中互异的源维度位置后分三步执行：
1. **负步长换算与批量翻转**：若存在 `step < 0` 的切片 `s`，通过 `r = range(*s.indices(N))` 计算有效下标范围；当 `len(r) == 0` 时直接转换为空切片 `0:0:1`，当 `len(r) > 0` 时记录该维待翻转，并将切片换算为翻转后的等价正步长切片 `slice((N - 1) - r[0], (N - 1) - r[-1] + 1, -step)`，对所有待翻转维度合并执行一次 `torch.flip(t, dims=flip_dims)`。
2. **单通原生索引**：按各维位置组装由 `slice` 与 `int` 构成的原生索引元组，对张量一次性取值并消去单点整数索引对应的维度。
3. **同步改名封装**：在存活维度列表上将所有带 `: new_ax` 的维度同步替换为目标 `Axis`（天然支持 `attn[L: S, S: L]` 对称互换），构造新的 `TensorWithAxes` 完成重名校验。

### 对齐广播、结构重塑与边界校验
- **对齐广播**：内部方法 `_align_to(target_axes)` 将已有维度 `permute` 至目标相对顺序，并通过 `reshape` 在缺失轴位置补 `1`，供二元运算符与 `where` 统一复用。
- **结构算子与定序出口**：`cat` 与 `stack` 将各操作数的共有维度对齐至首个操作数的存储顺序后调用 `torch.cat` 或 `torch.stack(..., dim=0)`；`merge` 按 `on` 序列顺序将目标维度聚拢至最早出现位置后，通过 `math.prod` 显式计算合并维度长度并 `reshape` 展平（兼容含 `0` 长度维度的张量）；`split` 在目标轴原位按 `to` 字典键序 `reshape` 拆分；`x.tensor(*axes)` 校验维度集合双射后按目标序列 `permute` 返回底层 `torch.Tensor`。
- **轻量化校验边界**：封装层负责有序维度参数容器类型校验（入口 `axes`、出口 `x.tensor(seq)` 与 `merge(on=...)` 仅接受 `list`、`tuple` 或 `Axes` 且元素为 `Axis`）、空输入校验、维度数量匹配、单张量维度唯一性、共有与配对维度等长、基准维度集合一致及出口维度双射检查；切片边界、`reshape` 整除推导与梯度图构建全部直接交由底层 PyTorch C++ 内核处理。


## 测试与验证规划
测试套件划分为三个模块覆盖功能语义与编译兼容性：
- `tests/topics/axes_and_getitem/test_axes_and_getitem.py`：验证跨作用域同名 `Axis` 驻留互通、`Axes` 解包查重、`.axes` / `.shape` / `.tensor(*axes)` 边界校验，以及 `[]` 的改名、对称互换、正负步长切片、单点消维（排除 `bool`）与切片赋名组合。
- `tests/topics/ops_and_algebra/test_ops_and_algebra.py`：验证 `contract`（同名、异名配对、3+ 操作数收缩与外积）、`cat`（同名默认沿用与异名必填 `to`）、`stack`、`unbind`、`merge`、`split`、`where`、`apply`、全套运算符以及维度冲突报错文本。
- `tests/topics/autograd_and_compile/test_autograd_and_compile.py`：对照原生 PyTorch 多头注意力实现验证前向数值与反向梯度一致，并使用 `torch.compile(..., fullgraph=True)` 验证包含局部 `Axes` 声明、字典 `split`、负步长切片、`where` 与 `contract` 的整图无断裂捕获。
