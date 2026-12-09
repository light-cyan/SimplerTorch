from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import math
import operator
from typing import Any, Protocol, TypeGuard, cast, overload

import torch

from .axis import Axis, AxisIndex

type Scalar = int | float | bool
type TensorLike = NamedTensor | tuple[torch.Tensor, Sequence[Axis]]
type Operand = TensorLike | Scalar
type SubscriptItem = AxisIndex | slice

_SCALAR = (int, float, bool)


class _Axis0Fn[R](Protocol):
    def __call__(self, input: torch.Tensor, /, dim: int) -> R: ...


class _AxisFn[R, *Ts](Protocol):
    def __call__(self, input: torch.Tensor, /, *args: *Ts, dim: int) -> R: ...


class _Axes0Fn[R](Protocol):
    def __call__(self, input: torch.Tensor, /, dim: list[int]) -> R: ...


class _AxesFn[R, *Ts](Protocol):
    def __call__(self, input: torch.Tensor, /, *args: *Ts, dim: list[int]) -> R: ...


def _validate_axes(items: Iterable[object]) -> list[Axis]:
    result: list[Axis] = []
    for a in items:
        if not isinstance(a, Axis):
            raise TypeError(f"expected Axis, got {a!r}")
        result.append(a)
    return result


def _is_axis_seq(value: object) -> TypeGuard[Sequence[Axis]]:
    return (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and all(isinstance(a, Axis) for a in cast(Sequence[object], value))
    )


def _parse_axes(axes: tuple[Axis | Sequence[Axis], ...]) -> list[Axis]:
    if len(axes) == 1 and not isinstance(axes[0], Axis):
        seq = axes[0]
        if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"axes must be Axis arguments or a Sequence of Axis, got {seq!r}")
        return _validate_axes(seq)
    return _validate_axes(axes)


def _as_axis_list(axes: Axis | Sequence[Axis]) -> list[Axis]:
    if isinstance(axes, Axis):
        return [axes]
    if not isinstance(axes, Sequence) or isinstance(axes, (str, bytes)):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"axes must be Axis or a Sequence of Axis, got {axes!r}")
    return _validate_axes(axes)


@overload
def bind(tensor: torch.Tensor, axes: Sequence[Axis], /) -> NamedTensor: ...
@overload
def bind(tensor: torch.Tensor, *axes: Axis) -> NamedTensor: ...
def bind(tensor: torch.Tensor, *axes: Axis | Sequence[Axis]) -> NamedTensor:
    return NamedTensor(tensor, _parse_axes(axes))


def _as_named_tensor(x: TensorLike) -> NamedTensor:
    if isinstance(x, NamedTensor):
        return x
    if isinstance(x, tuple):  # pyright: ignore[reportUnnecessaryIsInstance]
        pair = cast(tuple[object, ...], x)
        if len(pair) == 2 and isinstance(pair[1], Sequence) and not isinstance(pair[1], (str, bytes)):
            return NamedTensor(cast(torch.Tensor, pair[0]), cast(Sequence[Axis], pair[1]))
    raise TypeError(f"expected NamedTensor or (Tensor, Sequence[Axis]) tuple, got {x!r}")


def _union_axes(operands: Sequence[NamedTensor]) -> list[Axis]:
    sizes: dict[Axis, tuple[int, int]] = {}
    for i, x in enumerate(operands):
        for axis, n in zip(x._axes, x._tensor.shape):  # pyright: ignore[reportPrivateUsage]
            if axis in sizes:
                j, m = sizes[axis]
                if m != n:
                    raise ValueError(f"axis {axis} length mismatch: operand {j} has {m}, operand {i} has {n}")
            else:
                sizes[axis] = (i, n)
    return list(sizes)


def _is_operand(other: object) -> TypeGuard[Operand]:
    if isinstance(other, (*_SCALAR, NamedTensor)):
        return True
    if isinstance(other, tuple):
        pair = cast(tuple[object, ...], other)
        return len(pair) == 2 and isinstance(pair[0], torch.Tensor) and _is_axis_seq(pair[1])
    return False


def _as_index(value: Any) -> int:
    if isinstance(value, torch.SymInt):
        return cast(int, value)
    return value if isinstance(value, int) else operator.index(value)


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


def _claim_pos(axes: list[Axis], axis: Axis, seen: set[int]) -> int:
    pos = axes.index(axis)
    if pos in seen:
        raise ValueError(f"axis {axis} is specified more than once")
    seen.add(pos)
    return pos


def _normalize_slice(idx: slice, n: int) -> tuple[slice, bool]:
    start = None if idx.start is None else _as_index(idx.start)
    stop = None if idx.stop is None else _as_index(idx.stop)
    step = None if idx.step is None else _as_index(idx.step)
    if step == 0:
        raise ValueError("slice step cannot be zero")
    if step is not None and step < 0:
        return _reverse_slice_to_forward(start, stop, step, n), True
    if step is not None and step > 1:
        step = torch.sym_min(step, torch.sym_max(n, 1))
    return slice(start, stop, step), False


def _resolve_dst(src_prod: int, dst: Axis | Mapping[object, object]) -> tuple[list[Axis], list[int]]:
    if isinstance(dst, Axis):
        return [dst], [src_prod]
    if not dst:
        raise ValueError("structural mapping target cannot be empty")
    axes: list[Axis] = []
    sizes: list[int] = []
    inferred: int | None = None
    known_prod = 1
    for i, (ax, s) in enumerate(dst.items()):
        if not isinstance(ax, Axis):
            raise TypeError(f"target mapping key must be Axis, got {ax!r}")
        if isinstance(s, bool) or not isinstance(s, (int, torch.SymInt)):
            raise TypeError(f"target axis size must be int, got {s!r}")
        size = cast(int, s)
        if size == -1:
            if inferred is not None:
                raise ValueError(f"can infer at most one axis size, got {dict(dst)}")
            inferred = i
        elif size < 0:
            raise ValueError(f"target axis size must be non-negative or -1, got {dict(dst)}")
        else:
            known_prod *= size
        axes.append(ax)
        sizes.append(size)
    if inferred is not None:
        if known_prod == 0 or src_prod % known_prod != 0:
            raise ValueError(f"cannot reshape size {src_prod} into {dict(dst)}")
        sizes[inferred] = src_prod // known_prod
    elif known_prod != src_prod:
        raise ValueError(f"cannot reshape size {src_prod} into {dict(dst)}")
    return axes, sizes


class NamedTensor:
    _tensor: torch.Tensor
    _axes: list[Axis]

    @overload
    def __init__(self, tensor: torch.Tensor, axes: Sequence[Axis], /) -> None: ...
    @overload
    def __init__(self, tensor: torch.Tensor, *axes: Axis) -> None: ...
    def __init__(self, tensor: torch.Tensor, *axes: Axis | Sequence[Axis]) -> None:
        if not isinstance(tensor, torch.Tensor):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"tensor must be torch.Tensor, got {type(tensor).__name__}")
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

    def detach(self) -> NamedTensor:
        return NamedTensor(self._tensor.detach(), self._axes)

    def clone(self) -> NamedTensor:
        return NamedTensor(self._tensor.clone(), self._axes)

    @overload
    def to(self, dtype: torch.dtype, non_blocking: bool = False, copy: bool = False) -> NamedTensor: ...
    @overload
    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        non_blocking: bool = False,
        copy: bool = False,
    ) -> NamedTensor: ...
    @overload
    def to(
        self,
        other: torch.Tensor | NamedTensor,
        /,
        non_blocking: bool = False,
        copy: bool = False,
    ) -> NamedTensor: ...
    @overload
    def to(
        self,
        *,
        tensor: torch.Tensor | NamedTensor,
        non_blocking: bool = False,
        copy: bool = False,
    ) -> NamedTensor: ...
    def to(self, *args: Any, **kwargs: Any) -> NamedTensor:
        if args and isinstance(args[0], NamedTensor):
            args = (args[0]._tensor, *args[1:])
        if "tensor" in kwargs and isinstance(kwargs["tensor"], NamedTensor):
            kwargs = {**kwargs, "tensor": kwargs["tensor"]._tensor}
        return NamedTensor(self._tensor.to(*args, **kwargs), self._axes)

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
        if self._tensor.ndim == 0 or (self._axes == target if isinstance(target, list) else self._axes == list(target)):
            return self._tensor
        order = [a for a in target if a in self._axes]
        t = self._tensor.permute([self._axes.index(a) for a in order])
        return t.reshape([t.shape[order.index(a)] if a in self._axes else 1 for a in target])

    def _apply_binary(self, other: object, op: Callable[[Any, Any], torch.Tensor]) -> NamedTensor | None:
        if not _is_operand(other):
            return None
        if isinstance(other, _SCALAR):
            return NamedTensor(op(self._tensor, other), self._axes)
        rhs = _as_named_tensor(other)
        axes = _union_axes([self, rhs])
        return NamedTensor(op(self._align_to(axes), rhs._align_to(axes)), axes)

    def __getitem__(self, items: SubscriptItem | tuple[SubscriptItem, ...]) -> NamedTensor:
        entries = items if isinstance(items, tuple) else (items,)
        index: list[int | slice] = [slice(None)] * len(self._axes)
        has_index = False
        flips: set[int] = set()
        seen: set[int] = set()
        blocks: list[tuple[list[int], Axis | Mapping[object, object]]] = []
        for item in entries:
            if isinstance(item, AxisIndex):
                if not isinstance(item.index, slice):
                    if isinstance(item.index, bool) or not isinstance(item.index, (int, torch.SymInt)):  # pyright: ignore[reportUnnecessaryIsInstance]
                        raise TypeError(f"index on axis {item.axis} must be a slice or int, got {item.index!r}")
                    index[_claim_pos(self._axes, item.axis, seen)] = item.index
                    has_index = True
                    continue
                raw_sources: Sequence[object] = (item,)
                dst: Axis | Mapping[object, object] = item.axis
            elif isinstance(item, slice):  # pyright: ignore[reportUnnecessaryIsInstance]
                if item.step is not None:
                    raise ValueError(f"structural mapping does not accept step, got {item!r}")
                src, raw_dst = item.start, item.stop
                if src is None or raw_dst is None:
                    raise ValueError(f"structural mapping requires source and target around ':', got {item!r}")
                if not isinstance(raw_dst, (Axis, Mapping)):
                    raise TypeError(f"structural mapping target must be Axis or Mapping, got {raw_dst!r}")
                dst = raw_dst if isinstance(raw_dst, Axis) else cast(Mapping[object, object], raw_dst)
                if isinstance(src, (Axis, AxisIndex)):
                    raw_sources = (src,)
                elif isinstance(src, Sequence) and not isinstance(src, (str, bytes)):
                    if not src:
                        raise ValueError("structural mapping source sequence cannot be empty")
                    raw_sources = cast(Sequence[object], src)
                else:
                    raise TypeError(f"structural mapping source must be Axis, AxisIndex, or Sequence, got {src!r}")
            else:
                raise TypeError(f"subscript item must be AxisIndex or structural mapping, got {item!r}")
            src_pos: list[int] = []
            for s_item in raw_sources:
                if isinstance(s_item, Axis):
                    axis, s = s_item, None
                elif isinstance(s_item, AxisIndex):
                    if not isinstance(s_item.index, slice):
                        raise ValueError(f"mapping source {s_item.axis} requires a slice index, got {s_item.index!r}")
                    axis, s = s_item.axis, s_item.index
                else:
                    raise TypeError(f"mapping source element must be Axis or AxisIndex, got {s_item!r}")
                pos = _claim_pos(self._axes, axis, seen)
                if s is not None:
                    norm, flip = _normalize_slice(s, self._tensor.shape[pos])
                    index[pos] = norm
                    has_index = True
                    if flip:
                        flips.add(pos)
                src_pos.append(pos)
            blocks.append((src_pos, dst))
        for pos, axis in enumerate(self._axes):
            if pos not in seen:
                blocks.append(([pos], axis))
        t = self._tensor[tuple(index)] if has_index else self._tensor
        surviving = [p for p, idx in enumerate(index) if isinstance(idx, slice)]
        if flips:
            t = torch.flip(t, dims=[i for i, p in enumerate(surviving) if p in flips])
        orig_to_surv = {p: i for i, p in enumerate(surviving)}
        surv_blocks = [([orig_to_surv[p] for p in src_pos], dst) for src_pos, dst in blocks]
        surv_blocks.sort(key=lambda b: min(b[0]))
        perm: list[int] = []
        out_axes: list[Axis] = []
        out_shape: list[int] = []
        reshape = False
        for src_dims, dst in surv_blocks:
            src_prod = t.shape[src_dims[0]] if len(src_dims) == 1 else math.prod([t.shape[q] for q in src_dims])
            dst_axes, dst_sizes = _resolve_dst(src_prod, dst)
            perm.extend(src_dims)
            out_axes.extend(dst_axes)
            out_shape.extend(dst_sizes)
            if len(src_dims) != 1 or len(dst_sizes) != 1:
                reshape = True
        if perm != list(range(len(surviving))):
            t = t.permute(perm)
        if reshape:
            t = t.reshape(out_shape)
        return NamedTensor(t, out_axes)

    def unbind(self, on: Axis) -> tuple[NamedTensor, ...]:
        if not isinstance(on, Axis):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"unbind on must be Axis, got {on!r}")
        pos = self._axes.index(on)
        axes = [a for a in self._axes if a is not on]
        return tuple(NamedTensor(t, axes) for t in self._tensor.unbind(pos))

    @overload
    def apply[*Ts](
        self,
        fn: Callable[[torch.Tensor, *Ts], torch.Tensor],
        *args: *Ts,
        on: None = None,
        to: None = None,
    ) -> NamedTensor: ...
    @overload
    def apply[*Ts](
        self,
        fn: Callable[[torch.Tensor, *Ts], tuple[torch.Tensor, ...]],
        *args: *Ts,
        on: None = None,
        to: None = None,
    ) -> tuple[NamedTensor, ...]: ...
    @overload
    def apply(
        self,
        fn: _Axis0Fn[torch.Tensor],
        *,
        on: Axis,
        to: Axis | None = None,
    ) -> NamedTensor: ...
    @overload
    def apply(
        self,
        fn: _Axis0Fn[tuple[torch.Tensor, ...]],
        *,
        on: Axis,
        to: Axis | None = None,
    ) -> tuple[NamedTensor, ...]: ...
    @overload
    def apply[*Ts](
        self,
        fn: _AxisFn[torch.Tensor, *Ts],
        *args: *Ts,
        on: Axis,
        to: Axis | None = None,
    ) -> NamedTensor: ...
    @overload
    def apply[*Ts](
        self,
        fn: _AxisFn[tuple[torch.Tensor, ...], *Ts],
        *args: *Ts,
        on: Axis,
        to: Axis | None = None,
    ) -> tuple[NamedTensor, ...]: ...
    @overload
    def apply(
        self,
        fn: _Axes0Fn[torch.Tensor],
        *,
        on: Iterable[Axis],
        to: None = None,
    ) -> NamedTensor: ...
    @overload
    def apply(
        self,
        fn: _Axes0Fn[tuple[torch.Tensor, ...]],
        *,
        on: Iterable[Axis],
        to: None = None,
    ) -> tuple[NamedTensor, ...]: ...
    @overload
    def apply[*Ts](
        self,
        fn: _AxesFn[torch.Tensor, *Ts],
        *args: *Ts,
        on: Iterable[Axis],
        to: None = None,
    ) -> NamedTensor: ...
    @overload
    def apply[*Ts](
        self,
        fn: _AxesFn[tuple[torch.Tensor, ...], *Ts],
        *args: *Ts,
        on: Iterable[Axis],
        to: None = None,
    ) -> tuple[NamedTensor, ...]: ...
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
        if to is not None and not isinstance(to, Axis):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"apply to must be Axis or None, got {to!r}")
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
        elif isinstance(on, Iterable) and not isinstance(on, (str, bytes)):  # pyright: ignore[reportUnnecessaryIsInstance]
            targets = _validate_axes(on)
            if not targets:
                raise ValueError("apply requires at least one axis in on")
            if len(set(targets)) != len(targets):
                raise ValueError(f"duplicate axes {targets} in apply")
            if to is not None:
                raise ValueError("apply with to requires a single Axis in on")
            dims = sorted(self._axes.index(a) for a in targets)
            out = fn(self._tensor, *args, dim=dims, **kwargs)
        else:
            raise TypeError(f"apply on must be Axis, Iterable of Axis, or None, got {on!r}")
        if isinstance(out, tuple):
            return tuple(self._wrap_apply(o, dims, to) for o in cast(tuple[torch.Tensor, ...], out))
        return self._wrap_apply(out, dims, to)

    def _wrap_apply(self, out: torch.Tensor, dims: list[int] | None, to: Axis | None) -> NamedTensor:
        size = self._tensor.shape
        if dims is None:
            if out.shape != size:
                raise ValueError(f"elementwise fn changed shape from {tuple(size)} to {tuple(out.shape)}")
            return NamedTensor(out, self._axes)
        keep = [p for p in range(len(self._axes)) if p not in dims]
        kept = tuple(size[p] for p in keep)
        if out.ndim == len(self._axes) and (
            tuple(out.shape[p] for p in keep) == kept if len(dims) == 1 else out.shape == size
        ):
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
    def via[*Ts](
        self,
        fn: Callable[[torch.Tensor, *Ts], torch.Tensor],
        *args: *Ts,
        by: Axis | Sequence[Axis] = (),
        to: Axis | Sequence[Axis] | None = None,
    ) -> NamedTensor: ...
    @overload
    def via[*Ts](
        self,
        fn: Callable[[torch.Tensor, *Ts], tuple[torch.Tensor, ...]],
        *args: *Ts,
        by: Axis | Sequence[Axis] = (),
        to: Axis | Sequence[Axis] | None = None,
    ) -> tuple[NamedTensor, ...]: ...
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
            return tuple(
                self._wrap_via(o, n, free_sizes, out_axes, len(to_axes))
                for o in cast(tuple[torch.Tensor, ...], out)
            )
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
        res = self._apply_binary(other, operator.add)
        return NotImplemented if res is None else res

    def __radd__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: b + a)
        return NotImplemented if res is None else res

    def __sub__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, operator.sub)
        return NotImplemented if res is None else res

    def __rsub__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: b - a)
        return NotImplemented if res is None else res

    def __mul__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, operator.mul)
        return NotImplemented if res is None else res

    def __rmul__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: b * a)
        return NotImplemented if res is None else res

    def __truediv__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: a / b)
        return NotImplemented if res is None else res

    def __rtruediv__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: b / a)
        return NotImplemented if res is None else res

    def __floordiv__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: a // b)
        return NotImplemented if res is None else res

    def __rfloordiv__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: b // a)
        return NotImplemented if res is None else res

    def __mod__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, operator.mod)
        return NotImplemented if res is None else res

    def __rmod__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: b % a)
        return NotImplemented if res is None else res

    def __pow__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: a**b)
        return NotImplemented if res is None else res

    def __rpow__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: b**a)
        return NotImplemented if res is None else res

    def __and__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: a & b)
        return NotImplemented if res is None else res

    def __rand__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: b & a)
        return NotImplemented if res is None else res

    def __or__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: a | b)
        return NotImplemented if res is None else res

    def __ror__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: b | a)
        return NotImplemented if res is None else res

    def __xor__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: a ^ b)
        return NotImplemented if res is None else res

    def __rxor__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, lambda a, b: b ^ a)
        return NotImplemented if res is None else res

    def __lt__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, operator.lt)
        return NotImplemented if res is None else res

    def __le__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, operator.le)
        return NotImplemented if res is None else res

    def __gt__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, operator.gt)
        return NotImplemented if res is None else res

    def __ge__(self, other: Operand) -> NamedTensor:
        res = self._apply_binary(other, operator.ge)
        return NotImplemented if res is None else res

    @overload
    def __eq__(self, other: Operand) -> NamedTensor: ...  # pyright: ignore[reportOverlappingOverload]
    @overload
    def __eq__(self, other: object) -> bool: ...
    def __eq__(self, other: object) -> NamedTensor | bool:
        res = self._apply_binary(other, operator.eq)
        return NotImplemented if res is None else res

    @overload
    def __ne__(self, other: Operand) -> NamedTensor: ...  # pyright: ignore[reportOverlappingOverload]
    @overload
    def __ne__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> NamedTensor | bool:
        res = self._apply_binary(other, operator.ne)
        return NotImplemented if res is None else res

    def __neg__(self) -> NamedTensor:
        return NamedTensor(-self._tensor, self._axes)

    def __pos__(self) -> NamedTensor:
        return NamedTensor(+self._tensor, self._axes)

    def __abs__(self) -> NamedTensor:
        return NamedTensor(abs(self._tensor), self._axes)

    def __invert__(self) -> NamedTensor:
        return NamedTensor(~self._tensor, self._axes)
