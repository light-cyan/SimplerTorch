from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import math
import operator
from typing import Any, TypeGuard, cast, overload

import torch

from .axis import Axis, AxisIndex

type Scalar = int | float | bool
type TensorLike = NamedTensor | tuple[torch.Tensor, Sequence[Axis]]
type Operand = TensorLike | Scalar
type SubscriptItem = AxisIndex | slice

_SCALAR = (int, float, bool)


def _parse_axes(axes: tuple[Axis | Sequence[Axis], ...]) -> list[Axis]:
    if len(axes) == 1 and not isinstance(axes[0], Axis):
        return list(axes[0])
    return list(cast(tuple[Axis, ...], axes))


def _as_axis_list(axes: Axis | Sequence[Axis]) -> list[Axis]:
    return [axes] if isinstance(axes, Axis) else list(axes)


@overload
def bind(tensor: torch.Tensor, axes: Sequence[Axis], /) -> NamedTensor: ...
@overload
def bind(tensor: torch.Tensor, *axes: Axis) -> NamedTensor: ...
def bind(tensor: torch.Tensor, *axes: Axis | Sequence[Axis]) -> NamedTensor:
    return NamedTensor(tensor, _parse_axes(axes))


def as_named_tensor(x: TensorLike) -> NamedTensor:
    if isinstance(x, NamedTensor):
        return x
    tensor, axes = x
    return NamedTensor(tensor, axes)


def _union_axes(operands: Sequence[NamedTensor]) -> list[Axis]:
    sizes: dict[Axis, tuple[int, int]] = {}
    for i, x in enumerate(operands):
        for axis, n in zip(x._axes, x._tensor.shape):
            if axis in sizes:
                j, m = sizes[axis]
                if m != n:
                    raise ValueError(f"axis {axis} length mismatch: operand {j} has {m}, operand {i} has {n}")
            else:
                sizes[axis] = (i, n)
    return list(sizes)


def _is_operand(other: object) -> TypeGuard[Operand]:
    return isinstance(other, (*_SCALAR, NamedTensor)) or (
        isinstance(other, tuple) and len(other) == 2 and isinstance(other[0], torch.Tensor)
    )


def _as_index(value: Any) -> int:
    return value if isinstance(value, (int, torch.SymInt)) else operator.index(value)


def _reverse_slice_to_forward(start: int | None, stop: int | None, step: int, n: int) -> slice:
    k = torch.sym_min(-step, torch.sym_max(n, 1))
    if start is None and stop is None:
        if step == -1:
            return slice(None)
        return slice((n - 1) % k, None, k)
    if start is None:
        s = n - 1
    elif start < 0:
        s = torch.sym_max(start + n, -1)
    else:
        s = torch.sym_min(start, n - 1)
    if stop is None:
        e = -1
    elif stop < 0:
        e = torch.sym_max(stop + n, -1)
    else:
        e = torch.sym_min(stop, n - 1)
    span = torch.sym_max(s - e, 0)
    count = (span + k - 1) // k
    lo = torch.sym_min(torch.sym_max(s - torch.sym_max(count - 1, 0) * k, 0), n)
    hi = torch.sym_min(lo + count * k, torch.sym_max(s + 1, 0))
    return slice(lo, hi, k)


class NamedTensor:
    _tensor: torch.Tensor
    _axes: list[Axis]

    @overload
    def __init__(self, tensor: torch.Tensor, axes: Sequence[Axis], /) -> None: ...
    @overload
    def __init__(self, tensor: torch.Tensor, *axes: Axis) -> None: ...
    def __init__(self, tensor: torch.Tensor, *axes: Axis | Sequence[Axis]) -> None:
        resolved = _parse_axes(axes)
        if tensor.ndim != len(resolved):
            raise ValueError(
                f"tensor of shape {tuple(tensor.shape)} has {tensor.ndim} dims but got {len(resolved)} axes {resolved}"
            )
        if len(set(resolved)) != len(resolved):
            raise ValueError(f"duplicate axes {resolved} for tensor of shape {tuple(tensor.shape)}")
        self._tensor = tensor
        self._axes = resolved

    @property
    def axes(self) -> frozenset[Axis]:
        return frozenset(self._axes)

    @property
    def shape(self) -> dict[Axis, int]:
        return dict(zip(self._axes, self._tensor.shape))

    @property
    def ndim(self) -> int:
        return self._tensor.ndim

    @property
    def dtype(self) -> torch.dtype:
        return self._tensor.dtype

    @property
    def device(self) -> torch.device:
        return self._tensor.device

    def item(self) -> Scalar:
        return self._tensor.item()

    def __bool__(self) -> bool:
        return bool(self._tensor)

    def __repr__(self) -> str:
        content: object = self._tensor.item() if self._tensor.ndim == 0 else self.shape
        return f"NamedTensor({content}, dtype={self._tensor.dtype})"

    @overload
    def tensor(self, axes: Sequence[Axis], /) -> torch.Tensor: ...
    @overload
    def tensor(self, *axes: Axis) -> torch.Tensor: ...
    def tensor(self, *axes: Axis | Sequence[Axis]) -> torch.Tensor:
        target = _parse_axes(axes)
        if len(target) != len(set(target)):
            raise ValueError(f"duplicate export axes {target} for tensor axes {self._axes}")
        if set(target) != set(self._axes):
            missing = [a for a in self._axes if a not in target]
            extra = [a for a in target if a not in self._axes]
            raise ValueError(
                f"export axes {target} do not match tensor axes {self._axes}: missing {missing}, unexpected {extra}"
            )
        return self._tensor.permute([self._axes.index(a) for a in target])

    def _align_to(self, target: Sequence[Axis]) -> torch.Tensor:
        if self._tensor.ndim == 0:
            return self._tensor
        order = [a for a in target if a in self._axes]
        t = self._tensor.permute([self._axes.index(a) for a in order])
        return t.reshape([t.shape[order.index(a)] if a in self._axes else 1 for a in target])

    def _apply_binary(self, other: Operand, op: Callable[[Any, Any], torch.Tensor]) -> NamedTensor:
        if isinstance(other, _SCALAR):
            return NamedTensor(op(self._tensor, other), self._axes)
        rhs = as_named_tensor(other)
        axes = _union_axes([self, rhs])
        return NamedTensor(op(self._align_to(axes), rhs._align_to(axes)), axes)

    def __getitem__(self, items: SubscriptItem | tuple[SubscriptItem, ...]) -> NamedTensor:
        entries = items if isinstance(items, tuple) else (items,)
        index: list[int | slice] = [slice(None)] * len(self._axes)
        renames: dict[int, Axis] = {}
        flips: set[int] = set()
        seen: set[int] = set()
        for item in entries:
            new: Axis | None = None
            if isinstance(item, slice):
                if item.step is not None:
                    raise ValueError(f"rename syntax does not accept step, got {item!r}")
                source, new = item.start, item.stop
                if new is None:
                    raise ValueError(f"rename requires a target Axis after ':', got {item!r}")
                if isinstance(source, AxisIndex):
                    if not isinstance(source.index, slice):
                        raise ValueError(
                            f"renaming {source.axis} to {new} requires a slice index, got {source.index!r}"
                        )
                    axis, idx = source.axis, source.index
                else:
                    axis, idx = source, slice(None)
            else:
                axis, idx = item.axis, item.index
                if not isinstance(idx, slice) and (isinstance(idx, bool) or not isinstance(idx, (int, torch.SymInt))):
                    raise TypeError(f"index on axis {axis} must be a slice or int, got {idx!r}")
            pos = self._axes.index(axis)
            if pos in seen:
                raise ValueError(f"axis {axis} is specified more than once")
            seen.add(pos)
            if isinstance(idx, slice):
                start = None if idx.start is None else _as_index(idx.start)
                stop = None if idx.stop is None else _as_index(idx.stop)
                step = None if idx.step is None else _as_index(idx.step)
                if step == 0:
                    raise ValueError("slice step cannot be zero")
                if step is not None and step < 0:
                    idx = _reverse_slice_to_forward(start, stop, step, self._tensor.shape[pos])
                    flips.add(pos)
                else:
                    if step is not None and step > 1:
                        step = torch.sym_min(step, torch.sym_max(self._tensor.shape[pos], 1))
                    idx = slice(start, stop, step)
            index[pos] = idx
            if new is not None:
                renames[pos] = new
        t = self._tensor[tuple(index)]
        axes: list[Axis] = []
        flip_dims: list[int] = []
        for p, a in enumerate(self._axes):
            if isinstance(index[p], slice):
                if p in flips:
                    flip_dims.append(len(axes))
                axes.append(renames.get(p, a))
        if flip_dims:
            t = torch.flip(t, dims=flip_dims)
        return NamedTensor(t, axes)

    def merge(self, by: Axis | Sequence[Axis], to: Axis) -> NamedTensor:
        sources = _as_axis_list(by)
        if not sources:
            raise ValueError("merge requires at least one axis in by")
        if len(set(sources)) != len(sources):
            raise ValueError(f"duplicate axes {sources} in merge")
        pos = [self._axes.index(a) for a in sources]
        first = min(pos)
        before = [p for p in range(first) if p not in pos]
        after = [p for p in range(first, len(self._axes)) if p not in pos]
        size = self._tensor.shape
        t = self._tensor.permute(before + pos + after)
        shape = [size[p] for p in before] + [math.prod([size[p] for p in pos])] + [size[p] for p in after]
        axes = [self._axes[p] for p in before] + [to] + [self._axes[p] for p in after]
        return NamedTensor(t.reshape(shape), axes)

    def split(self, on: Axis, to: Mapping[Axis, int]) -> NamedTensor:
        if not to:
            raise ValueError("split requires at least one target axis in to")
        pos = self._axes.index(on)
        dim_size = self._tensor.shape[pos]
        target_sizes = list(to.values())
        inferred_idx: int | None = None
        known_prod = 1
        for i, s in enumerate(target_sizes):
            if isinstance(s, bool):
                raise TypeError(f"split target size must be int, got {s!r}")
            if s == -1:
                if inferred_idx is not None:
                    raise ValueError(f"split can infer at most one axis size, got {dict(to)}")
                inferred_idx = i
            elif s < 0:
                raise ValueError(f"split target size must be non-negative or -1, got {dict(to)}")
            else:
                known_prod *= s
        if inferred_idx is not None:
            if known_prod == 0 or dim_size % known_prod != 0:
                raise ValueError(f"cannot split axis {on} of size {dim_size} into {dict(to)}")
            target_sizes[inferred_idx] = dim_size // known_prod
        elif known_prod != dim_size:
            raise ValueError(f"cannot split axis {on} of size {dim_size} into {dict(to)}")
        axes = list(self._axes)
        axes[pos : pos + 1] = to.keys()
        if len(set(axes)) != len(axes):
            raise ValueError(f"duplicate axes {axes} after splitting {on} into {list(to)}")
        shape = list(self._tensor.shape)
        shape[pos : pos + 1] = target_sizes
        return NamedTensor(self._tensor.reshape(shape), axes)

    def unbind(self, on: Axis) -> tuple[NamedTensor, ...]:
        pos = self._axes.index(on)
        axes = [a for a in self._axes if a is not on]
        return tuple(NamedTensor(t, axes) for t in self._tensor.unbind(pos))

    @overload
    def apply(
        self,
        fn: Callable[..., torch.Tensor],
        *args: Any,
        on: Axis | Iterable[Axis] | None = None,
        to: Axis | None = None,
        **kwargs: Any,
    ) -> NamedTensor: ...
    @overload
    def apply(
        self,
        fn: Callable[..., tuple[torch.Tensor, ...]],
        *args: Any,
        on: Axis | Iterable[Axis] | None = None,
        to: Axis | None = None,
        **kwargs: Any,
    ) -> tuple[NamedTensor, ...]: ...
    def apply(
        self,
        fn: Callable[..., Any],
        *args: Any,
        on: Axis | Iterable[Axis] | None = None,
        to: Axis | None = None,
        **kwargs: Any,
    ) -> NamedTensor | tuple[NamedTensor, ...]:
        if "keepdim" in kwargs:
            raise ValueError("apply does not accept keepdim; use missing-axis broadcasting after reduction")
        for forbidden in ("dim", "dims", "axis"):
            if forbidden in kwargs:
                raise ValueError(f"apply does not accept {forbidden}; specify target axes with on=")
        if on is None:
            if to is not None:
                raise ValueError("apply with to requires a single Axis in on")
            dims: list[int] | None = None
            out = fn(self._tensor, *args, **kwargs)
        elif isinstance(on, Axis):
            dims = [self._axes.index(on)]
            if to is not None:
                out_axes = list(self._axes)
                out_axes[dims[0]] = to
                if len(set(out_axes)) != len(out_axes):
                    raise ValueError(f"duplicate axes {out_axes} after applying on {on} to {to}")
            out = fn(self._tensor, *args, dim=dims[0], **kwargs)
        else:
            targets = list(on)
            if not targets:
                raise ValueError("apply requires at least one axis in on")
            if len(set(targets)) != len(targets):
                raise ValueError(f"duplicate axes {targets} in apply")
            if to is not None:
                raise ValueError("apply with to requires a single Axis in on")
            dims = sorted(self._axes.index(a) for a in targets)
            out = fn(self._tensor, *args, dim=dims, **kwargs)
        if isinstance(out, tuple):
            return tuple(self._wrap_apply(o, dims, to) for o in out)
        return self._wrap_apply(out, dims, to)

    def _wrap_apply(self, out: torch.Tensor, dims: list[int] | None, to: Axis | None) -> NamedTensor:
        size = self._tensor.shape
        if dims is None:
            if out.shape != size:
                raise ValueError(f"elementwise fn changed shape from {tuple(size)} to {tuple(out.shape)}")
            return NamedTensor(out, self._axes)
        keep = [p for p in range(len(self._axes)) if p not in dims]
        kept = tuple(size[p] for p in keep)
        if out.ndim == len(self._axes) and tuple(out.shape[p] for p in keep) == kept:
            axes = list(self._axes)
            if to is not None:
                axes[dims[0]] = to
            return NamedTensor(out, axes)
        if to is None and out.ndim == len(keep) and tuple(out.shape) == kept:
            return NamedTensor(out, [self._axes[p] for p in keep])
        raise ValueError(
            f"fn output shape {tuple(out.shape)} is incompatible with input {self.shape} on {[self._axes[p] for p in dims]}"
        )

    @overload
    def via(
        self,
        fn: Callable[..., torch.Tensor],
        *args: Any,
        by: Axis | Sequence[Axis] = (),
        to: Axis | Sequence[Axis] | None = None,
        **kwargs: Any,
    ) -> NamedTensor: ...
    @overload
    def via(
        self,
        fn: Callable[..., tuple[torch.Tensor, ...]],
        *args: Any,
        by: Axis | Sequence[Axis] = (),
        to: Axis | Sequence[Axis] | None = None,
        **kwargs: Any,
    ) -> tuple[NamedTensor, ...]: ...
    def via(
        self,
        fn: Callable[..., Any],
        *args: Any,
        by: Axis | Sequence[Axis] = (),
        to: Axis | Sequence[Axis] | None = None,
        **kwargs: Any,
    ) -> NamedTensor | tuple[NamedTensor, ...]:
        by_axes = _as_axis_list(by)
        if len(set(by_axes)) != len(by_axes):
            raise ValueError(f"duplicate axes {by_axes} in via")
        to_axes = by_axes if to is None else _as_axis_list(to)
        by_pos = [self._axes.index(a) for a in by_axes]
        free_pos = [p for p in range(len(self._axes)) if p not in by_pos]
        out_axes = [self._axes[p] for p in free_pos] + to_axes
        if len(set(out_axes)) != len(out_axes):
            raise ValueError(f"duplicate output axes {out_axes} in via")
        size = self._tensor.shape
        free_sizes = [size[p] for p in free_pos]
        by_sizes = [size[p] for p in by_pos]
        n = math.prod(free_sizes)
        order = free_pos + by_pos
        t = self._tensor if order == list(range(len(self._axes))) else self._tensor.permute(order)
        out = fn(t.reshape([n, *by_sizes]), *args, **kwargs)
        if isinstance(out, tuple):
            return tuple(self._wrap_via(o, n, free_sizes, out_axes, len(to_axes)) for o in out)
        return self._wrap_via(out, n, free_sizes, out_axes, len(to_axes))

    def _wrap_via(
        self,
        out: torch.Tensor,
        n: int,
        free_sizes: list[int],
        out_axes: list[Axis],
        to_len: int,
    ) -> NamedTensor:
        if out.ndim != 1 + to_len or out.shape[0] != n:
            raise ValueError(
                f"via fn output shape {tuple(out.shape)} must have {1 + to_len} dims and leading size {n}"
            )
        return NamedTensor(out.reshape([*free_sizes, *out.shape[1:]]), out_axes)

    def __add__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.add)

    def __radd__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, lambda a, b: b + a)

    def __sub__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.sub)

    def __rsub__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, lambda a, b: b - a)

    def __mul__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.mul)

    def __rmul__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, lambda a, b: b * a)

    def __truediv__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.truediv)

    def __rtruediv__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, lambda a, b: b / a)

    def __floordiv__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.floordiv)

    def __rfloordiv__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, lambda a, b: b // a)

    def __mod__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.mod)

    def __rmod__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, lambda a, b: b % a)

    def __pow__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.pow)

    def __rpow__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, lambda a, b: b**a)

    def __and__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.and_)

    def __rand__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, lambda a, b: b & a)

    def __or__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.or_)

    def __ror__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, lambda a, b: b | a)

    def __xor__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.xor)

    def __rxor__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, lambda a, b: b ^ a)

    def __lt__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.lt)

    def __le__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.le)

    def __gt__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.gt)

    def __ge__(self, other: Operand) -> NamedTensor:
        return self._apply_binary(other, operator.ge)

    @overload  # type: ignore[override]
    def __eq__(self, other: Operand) -> NamedTensor: ...
    @overload
    def __eq__(self, other: object) -> bool: ...
    def __eq__(self, other: object) -> NamedTensor | bool:
        if _is_operand(other):
            return self._apply_binary(other, operator.eq)
        return NotImplemented

    @overload  # type: ignore[override]
    def __ne__(self, other: Operand) -> NamedTensor: ...
    @overload
    def __ne__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> NamedTensor | bool:
        if _is_operand(other):
            return self._apply_binary(other, operator.ne)
        return NotImplemented

    def __neg__(self) -> NamedTensor:
        return NamedTensor(-self._tensor, self._axes)

    def __pos__(self) -> NamedTensor:
        return NamedTensor(+self._tensor, self._axes)

    def __abs__(self) -> NamedTensor:
        return NamedTensor(abs(self._tensor), self._axes)

    def __invert__(self) -> NamedTensor:
        return NamedTensor(~self._tensor, self._axes)
