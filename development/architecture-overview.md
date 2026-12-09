# simpler-torch 项目结构与开发概览

## 核心架构思想
`simpler-torch` 在公开语义层将张量维度建模为集合映射，在实现层通过私有字段 `_tensor: torch.Tensor` 与 `_axes: list[Axis]` 维护底层线性存储与具名维度的对应关系：
- **内部集合映射与显式局部定序**：纯具名算子通过无序参数 `over`（`contract` 缩并指标集）与 `on`（`apply`、`cat`、`unbind` 目标轴，多轴集合统一基于 `collections.abc.Iterable`）按名定位维度；涉及物理内存排布或原生模块槽位约定的操作通过下标结构映射 `x[src: dst]`（基于有序 `Sequence` 与保序 `Mapping`）、模块桥接参数 `by` / `to` 及进出边界 `bind(tensor, *axes)`、`x.tensor(*axes)`、`x.via(...)`（基于 `collections.abc.Sequence`）显式声明维度顺序。
- **完整静态类型体系与边界运行期校验**：全库采用 Python 3.12 严格静态类型注解（含 `TypeVarTuple` 与回调 `Protocol` 重载）统一约束公开接口与内部函数，并在构造器、位置定序边界、运算符分派（对非 `Operand` 返回 `NotImplemented`）与算子入口执行运行期参数类型及维度长度、唯一性等代数语义校验（Python 类型判别在 `torch.compile` 追踪期静态消解）。
- **零追踪阻抗与整图编译透明**：维度与配对元数据采用实例驻留与轻量普通对象表示，全部张量运算直接落到底层 `torch.einsum`、`permute`、`reshape`、`flip`、切片、`cat`、`stack`、`unbind`、`where` 与原生 `nn.Module` 调用，确保 `autograd` 反向传播与 `torch.compile(..., fullgraph=True)`（含 `dynamic=True` 动态形状）整图无断裂捕获。


## 目录与模块划分
包发布名为 `simpler-torch`，Python 导入包名为 `simpler_torch`，工程目录与模块职责划分如下：
- `pyproject.toml`：包元数据、构建系统与 `torch` 运行依赖配置。
- `src/simpler_torch/axis.py`：实现按名驻留的 `Axis`、`AxisIndex` 下标描述符、按元素元组驻留的 `AxisPair` 与占位符常量 `skip`（重载 `&` 运算符）、继承 `collections.abc.Sequence[Axis]` 的 `Axes` 维度命名空间类，以及无状态动态取轴单例 `ax`。
- `src/simpler_torch/tensor.py`：实现 `NamedTensor` 核心封装（私有 `_tensor` 与 `_axes`、公开 `.axes` `frozenset[Axis]` 与 `.shape` `dict[Axis, int]`、定序导出 `.tensor(*axes)`、保轴生命周期方法 `.detach()` / `.clone()` / `.to(...)`、`.item()`、`__bool__`）、入口工厂函数 `bind`、内部宽进转换函数 `_as_named_tensor`、按轴局部索引与结构映射 `__getitem__`、`unbind(on)`、`apply(..., on, to)`、`via(..., by, to)` 以及算术、比较与布尔掩码运算符。
- `src/simpler_torch/ops.py`：实现多张量顶层函数 `contract`、`cat`、`stack`、`unbind` 与 `where`。
- `src/simpler_torch/__init__.py`：统一导出公开符号 `Axis`、`Axes`、`AxisIndex`、`AxisPair`、`ax`、`skip`、`NamedTensor`、`bind`、`contract`、`cat`、`stack`、`unbind`、`where`。
- `tests/`：按专题验证（`tests/topics/`）与验收场景（`tests/acceptance/`）组织的自动化测试套件。


## 核心实现机制

### 实例驻留、配对描述符与静态类型体系
- **`Axis` 与 `AxisPair` 双重驻留**：`Axis.__new__(cls, name)`（校验 `name.isidentifier()`）与 `AxisPair` 分别通过带 `@torch.compiler.assume_constant_result` 装饰器的模块级驻留函数 `_intern_axis` 与 `_intern_pair` 以 `dict.setdefault` 原子写入全局池驻留唯一实例，实例设为不可变并实现 `__reduce__` 支持 `pickle` / `copy.deepcopy` / `torch.save` 往返，直接继承 `object.__hash__` 与 `object.__eq__`。同名 `Axis` 与同序列 `AxisPair` 天然具备值相等性与可哈希性，可直接存入 `set` / `frozenset` 并在 `@torch.compile(fullgraph=True)` 内完成常量折叠；`Axes(*names: str)` 对各参数按空白字符切分合并并校验非空、合法标识符、唯一性且不命中 `_AXES_RESERVED`（`Axes` 实例字段与 MRO 类属性集合）后构造有序命名空间。
- **`Sequence`、`Mapping` 与 `Iterable` 类型分层**：`Axes` 实现 `Sequence[Axis]`（提供 `__getitem__` 与 `__len__`），使 `Axes`、`list[Axis]`、`tuple[Axis, ...]` 统一归入 `Sequence[Axis]`；无序参数 `over`（`contract` 必填参数）与 `on`（`apply`）分别注解为 `Axis | AxisPair | Iterable[Axis | AxisPair]` 与 `Axis | Iterable[Axis] | None`，有序参数 `by`、`to`（`via`）、进出边界与下标多维源序列（`Sequence[Axis | AxisIndex]`）统一基于 `Sequence`，下标拆分目标长度表采用保序 `Mapping[Axis, int]`。
- **无状态动态取轴单例（`_Ax` 与 `ax`）**：`_Ax` 实现为无状态不可变单例（`__slots__ = ()`，`__setattr__` / `__delattr__` 抛出 `AttributeError`，`__repr__` 返回 `"ax"`，`__reduce__` 还原模块级单例 `ax`），其 `__getattr__(self, name: str) -> Axis` 跳过 `__xxx__` 魔术属性（抛出 `AttributeError`）并在校验 `name.isidentifier()` 后直接委派给带 `@torch.compiler.assume_constant_result` 的 `_intern_axis(name)`，静态类型直接通过 `__getattr__ -> Axis` 推导所有属性访问，在 `torch.compile(..., fullgraph=True)` 内读取 `ax.E` 无状态副作用且可常量折叠。

### 局部整数动态映射与收缩绑定
`contract(*operands, over)` 将必填参数 `over` 规整为收缩项列表后分两步构造 `torch.einsum` 的确定性子列表参数：
1. 先解析全部 `AxisPair` 项（校验长度等于操作数个数、至少含 2 个有效 `Axis` 项且各轴等长，`skip` 位置跳过对应操作数），按操作数位置消费参与收缩的维度并分配紧凑整数下标；再对全部共享 `Axis` 项按操作数顺序匹配剩余未消费维度（校验持有数 `>= min(2, len(operands))` 及等长）并分配整数下标。
2. 再按操作数顺序遍历各操作数 `_axes` 中剩余的自由维度，校验跨操作数同名自由轴长度相等并分配后续整数下标，使 `over` 传入无序 `set` / `frozenset` 或显式空可迭代对象时依然生成完全确定性的 `torch.einsum(t0, ids0, ..., out_ids)` 调用。

### 按轴局部索引、负步长翻转与局部结构映射
`NamedTensor.__getitem__` 将除单点消维索引 `ax[i]` 外的全部存活维度（含 `slice(src, dst, None)` 结构映射项、归并为 `ax[s]: ax` 的原地切片项以及补入恒等映射 `a: a` 的未提及保留轴）统一表示为对存活维度的互斥完备划分 `blocks`，定位全部互异源维度后分三步执行：
1. **下标解析、索引校验与步长归一化**：结构映射项校验 `step is None`，将 `src` 规整为有序源项列表（单个 `Axis | AxisIndex` 或非空非字符串 `Sequence[Axis | AxisIndex]`，要求 `AxisIndex` 仅携带 `slice`）并校验 `dst` 为单个 `Axis` 或非空 `Mapping[Axis, int]`（尺寸值排除 `bool` 且至多含一个 `-1`）；独立单点索引校验为 `int`（排除 `bool`，保留编译期 `torch.SymInt`），所有切片的非空边界经 `operator.index` 转换（保留 `int` 与 `torch.SymInt` 不触发特化）；遇到 `step > 1` 的正向切片 `s` 时将步长符号夹紧至 `torch.sym_min(s.step, torch.sym_max(N, 1))`，遇到 `step < 0` 的切片 `s` 时将有效步长符号夹紧至 `k = torch.sym_min(-s.step, torch.sym_max(N, 1))`，无边界 `step == -1` 映射为 `slice(None)`、无边界 `step < -1` 映射为 `slice((N - 1) % k, None, k)`，其余带边界负步长切片通过无分支的 `torch.sym_min` / `torch.sym_max` 符号夹紧与整除换算为上界收紧至 `s + 1` 且满足 `0 <= lo <= hi <= N` 的正向切片 `slice(lo, hi, k)` 并记录待翻转维度，避免动态轴长分支重编译与底层 C++ 切片的 64 位整数溢出。
2. **先切后翻**：先按 `self._axes` 位置组装由 `slice` 与 `int` 构成的原生索引元组一次性取值（消去单点整数索引维度，并将独立切片与参与结构映射的带切片源维度一并裁剪至目标窗口视图），再将待翻转维度映射至切片后的存活维度下标，合并执行一次 `torch.flip(t, dims=flip_dims)`，避免翻转或重塑整块原始张量存储。
3. **统一块划分定序、独立尺寸推导与按需重塑**：将 `blocks` 中各块的源轴映射至存活维下标并按 `min(src_dims)` 排序（保证括号内多项书写顺序完全等价），单次遍历全部映射块：依次按 `src` 声明次序收集排列下标 `perm`，计算源块总长（单源轴直接取 `t.shape[src_dims[0]]`，多源轴取 `math.prod`）并统一经 `_resolve_dst` 完成目标维度与尺寸解析（含空 `Mapping`、单轴与多轴 `Mapping` 长度严格校验及 `-1` 整除推导，兼容该块或其他自由轴含 `0` 长度维度的场景），最后仅在排列非恒等时执行一次 `permute`、仅在块源轴数或目标轴数不为 `1` 时执行一次 `reshape`（纯改名、对称互换与纯切片保持零拷贝），构造 `NamedTensor` 完成全局输出轴唯一性校验。

### 对齐广播、结构算子与模块桥接
- **对齐广播**：内部方法 `_align_to(target_axes)` 对 0 维张量（保持 PyTorch 原生标量类型提升语义）及轴序已与目标一致的张量直接原样返回，其余张量将已有维度 `permute` 至目标相对顺序并通过 `reshape` 在缺失轴位置补 `1`，供二元运算符与 `where`（入口校验条件为 `torch.bool`）统一复用。
- **结构算子与定序进出**：`bind(tensor, *axes)` 与 `x.tensor(*axes)` 对称解析变长参数或单个 `Sequence[Axis]`；`cat`（支持单 `Axis` 或无 `skip` 的 `AxisPair`）与 `stack` 前置校验目标轴不重名并对齐共有维度后调用 `torch.cat` / `torch.stack`；`unbind` 定位目标轴调用底层 `unbind` 并封装消去该轴的 `NamedTensor` 元组。
- **`apply` 与 `via` 双通道桥接**：`apply` 校验禁止传入 `keepdim`、`dim`、`dims`、`axis` 关键字参数并在单轴 `to` 场景前置校验目标轴不重名，将 `on` 中指定的维度按其在 `self._axes` 中的出现顺序转换为确定性的 `dim=` 整数或列表传入目标函数，对保阶输出按单轴 `on`（校验其余轴等长）与多轴 `on`（校验全部轴等长）校验形状，对消维归约输出校验剩余轴等长；`via(fn, *args, by=(), to=None, **kwargs)` 在调用 `fn` 之前校验输出轴唯一性，将除 `by` 外的自由维度 `free` 排在前面、`by` 排在末尾，并将全部 `free` 维度通过 `math.prod` 规整为单一前导批次维 `N`（无自由维时 `N = 1`），以 `(N, *by_sizes)` 调用 `fn` 后将首维 `N` 还原为 `free` 形状并将末尾维度绑定为 `to`（`to=None` 默认沿用 `by`）。

### 保轴生命周期方法实现
- **`detach()` 与 `clone()`**：`NamedTensor.detach(self) -> NamedTensor` 与无参 `NamedTensor.clone(self) -> NamedTensor` 分别直接委派给 `self._tensor.detach()` 与 `self._tensor.clone()`，并沿用 `self._axes` 构造返回新的 `NamedTensor`。
- **`to(*args, **kwargs)` 与 `NamedTensor` 参数解包**：通过 `@overload` 为常用 `dtype`、`device`、仅限位置的目标张量 `other: torch.Tensor | NamedTensor, /`、原生关键字 `tensor: torch.Tensor | NamedTensor` 以及 `non_blocking` / `copy` 形式提供静态类型注解；运行期在透传调用 `self._tensor.to(*args, **kwargs)` 之前，若首位置参数 `args[0]` 为 `NamedTensor` 则解包替换为 `args[0]._tensor`，若关键字参数 `"tensor"` 为 `NamedTensor` 则在副本字典中替换为 `kwargs["tensor"]._tensor`，随后沿用 `self._axes` 封装返回新的 `NamedTensor`。


## 测试与验证结构
测试套件分为开发者专题测试（`tests/topics/`）与独立验收测试（`tests/acceptance/`）两层：
- `tests/topics/axes_and_getitem/test_axes_and_getitem.py`：验证跨作用域 `Axis` 与 `AxisPair` 驻留相等性、`skip` 链式配对、`Axes` 的 `Sequence[Axis]` 行为、`ax` 动态取轴（与 `Axis` / `Axes` 驻留等价、魔术属性拒绝、不可变性与 `pickle` / `deepcopy` 往返）、`bind` / `.tensor(*axes)` 进出边界校验、保轴生命周期方法 `.detach()` / `.clone()` / `.to(...)`（含 `NamedTensor` 位置参数与 `tensor=` 解包），以及 `[]` 的原地正负步长切片、单点消维索引与 `src: dst` 局部结构映射（改名、对称互换、切片改名、单维拆分、多维合并、局部合拆、多项顺序等价性及 `0` 长度维度场景）。
- `tests/topics/ops_and_algebra/test_ops_and_algebra.py`：验证 `contract`（必填 `over`、同名、异名 `&` 配对、`skip` 占位、`set` / `frozenset` 集合与显式空 `over=()`）、`cat`（单轴与 `&` 配对）、`stack`、`unbind`、`where`、`apply`（含集合 `on=x.axes - {B}` 与 `keepdim` 拒绝校验）、`via`（覆盖 `nn.Embedding`、`nn.Linear`、`nn.LayerNorm`、`nn.Conv2d`、`nn.GroupNorm` 及 `0` 长度批次）以及全套运算符（含 `*` 的哈达玛积与外积）。
- `tests/topics/autograd_and_compile/test_autograd_and_compile.py`：对照原生 PyTorch 多头注意力与 `nn.Module` 模块验证前向数值与反向梯度一致，验证 `.detach()` 梯度截断及 `.clone()` / `.to(...)` 的梯度传播，并使用 `torch.compile(..., fullgraph=True)` 与 `dynamic=True` 验证包含局部 `Axes`、`ax.E` 动态取轴、`[]` 局部合拆、`{H, S & L}` 集合收缩、负步长翻转、`via`、`where` 及 `.detach()` / `.clone()` / `.to(...)` 的整图零断裂捕获。
- `tests/acceptance/`：按验收主题划分为 `axes_and_boundaries/`、`indexing/`、`ops_and_structure/`、`operators_and_broadcast/` 与 `integration_and_compile/` 五个子目录，对照 `design/named-tensor-design.md` 独立验证公开符号、维度边界、下标变换、多张量算子与桥接、对齐广播运算符以及端到端自动求导和动态整图编译。
