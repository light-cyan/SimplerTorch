# pyright: reportPrivateUsage=false
from __future__ import annotations

from collections.abc import Iterable
from typing import Any, overload

import torch

from .axis import Axis, AxisPair
from .tensor import _SCALAR, NamedTensor, Operand, Scalar, TensorLike, _as_named_tensor, _union_axes


def _pair_sort_key(ops: list[NamedTensor], pair: AxisPair) -> tuple[int, tuple[tuple[int, int, str], ...]]:
    positions = tuple(
        (i, ops[i]._axes.index(a) if a in ops[i]._axes else -1, a.name)
        for i, a in enumerate(pair.items)
        if i < len(ops) and isinstance(a, Axis)
    )
    return (len(pair.items), positions)


def _axis_sort_key(ops: list[NamedTensor], axis: Axis) -> tuple[tuple[tuple[int, int], ...], str]:
    positions = tuple((i, x._axes.index(axis)) for i, x in enumerate(ops) if axis in x._axes)
    return (positions, axis.name)


def contract(*operands: TensorLike, over: Axis | AxisPair | Iterable[Axis | AxisPair]) -> NamedTensor:
    if not operands:
        raise ValueError("contract requires at least one operand")
    ops = [_as_named_tensor(x) for x in operands]
    if isinstance(over, (Axis, AxisPair)):
        items: list[Axis | AxisPair] = [over]
    elif isinstance(over, Iterable) and not isinstance(over, (str, bytes)):  # pyright: ignore[reportUnnecessaryIsInstance]
        items = list(over)
    else:
        raise TypeError(f"contract over must be Axis, AxisPair, or Iterable, got {over!r}")
    pairs: list[AxisPair] = []
    shared: list[Axis] = []
    for item in items:
        if isinstance(item, AxisPair):
            pairs.append(item)
        elif isinstance(item, Axis):  # pyright: ignore[reportUnnecessaryIsInstance]
            shared.append(item)
        else:
            raise TypeError(f"contract over item must be Axis or AxisPair, got {item!r}")
    pairs.sort(key=lambda p: _pair_sort_key(ops, p))
    shared.sort(key=lambda a: _axis_sort_key(ops, a))
    groups: list[AxisPair | Axis] = [*pairs, *shared]
    remaining = [list(x._axes) for x in ops]
    ids: list[list[int | None]] = [[None] * len(x._axes) for x in ops]
    next_id = 0
    for group in groups:
        if isinstance(group, Axis):
            axis = group
            holders = [i for i, rest in enumerate(remaining) if axis in rest]
            if len(holders) < min(2, len(ops)):
                raise ValueError(
                    f"shared axis {axis} must be held by at least {min(2, len(ops))} operands, found in operands {holders}"
                )
            members = [(i, axis) for i in holders]
        else:
            members = [(i, a) for i, a in enumerate(group.items) if isinstance(a, Axis)]
            if len(group.items) != len(ops) or len(members) < 2:
                raise ValueError(
                    f"paired axes {group} must have one entry per operand ({len(ops)}) with at least 2 axes"
                )
        first: tuple[int, Axis, int] | None = None
        for i, axis in members:
            if axis not in remaining[i]:
                raise ValueError(f"axis {axis} of operand {i} is missing or already consumed")
            pos = ops[i]._axes.index(axis)
            n = ops[i]._tensor.shape[pos]
            if first is None:
                first = (i, axis, n)
            elif n != first[2]:
                raise ValueError(
                    f"contracted axis {axis} of operand {i} has length {n}, but axis {first[1]} of operand {first[0]} has length {first[2]}"
                )
            remaining[i].remove(axis)
            ids[i][pos] = next_id
        next_id += 1
    free: dict[Axis, tuple[int, int, int]] = {}
    for i, x in enumerate(ops):
        for pos, axis in enumerate(x._axes):
            if ids[i][pos] is not None:
                continue
            n = x._tensor.shape[pos]
            if axis in free:
                j, m, k = free[axis]
                if m != n:
                    raise ValueError(f"free axis {axis} length mismatch: operand {j} has {m}, operand {i} has {n}")
                ids[i][pos] = k
            else:
                free[axis] = (i, n, next_id)
                ids[i][pos] = next_id
                next_id += 1
    args: list[Any] = []
    for x, sub in zip(ops, ids):
        args.extend((x._tensor, sub))
    args.append([k for _, _, k in free.values()])
    return NamedTensor(torch.einsum(*args), list(free))


@overload
def cat(*operands: TensorLike, on: Axis, to: Axis | None = None) -> NamedTensor: ...
@overload
def cat(*operands: TensorLike, on: AxisPair, to: Axis) -> NamedTensor: ...
def cat(*operands: TensorLike, on: Axis | AxisPair, to: Axis | None = None) -> NamedTensor:
    if not operands:
        raise ValueError("cat requires at least one operand")
    ops = [_as_named_tensor(x) for x in operands]
    if to is not None and not isinstance(to, Axis):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"cat to must be Axis or None, got {to!r}")
    if isinstance(on, AxisPair):
        if len(on.items) != len(ops):
            raise ValueError(f"cat on pair length {len(on.items)} must match operand count {len(ops)}")
        cat_axes = [a for a in on.items if isinstance(a, Axis)]
        if len(cat_axes) != len(on.items):
            raise ValueError(f"cat on pair {on} cannot contain skip")
        if to is None:
            raise ValueError(f"cat over differently named axes {on} requires to")
    elif isinstance(on, Axis):  # pyright: ignore[reportUnnecessaryIsInstance]
        cat_axes = [on] * len(ops)
    else:
        raise TypeError(f"cat on must be Axis or AxisPair, got {on!r}")
    ref = ops[0]
    first_axis = cat_axes[0]
    if first_axis not in ref._axes:
        raise ValueError(f"cat operand 0 does not have axis {first_axis}")
    base = ref.shape
    del base[first_axis]
    if to is not None and to in base:
        raise ValueError(f"cat target axis {to} already exists in non-concatenated axes {list(base)}")
    tensors: list[torch.Tensor] = [ref._tensor]
    for i, (x, axis) in enumerate(zip(ops[1:], cat_axes[1:]), start=1):
        if axis not in x._axes:
            raise ValueError(f"cat operand {i} does not have axis {axis}")
        rest = x.shape
        del rest[axis]
        if rest != base:
            raise ValueError(f"cat operand {i} has non-concatenated axes {rest}, expected {base}")
        order = [axis if a is first_axis else a for a in ref._axes]
        tensors.append(x._tensor.permute([x._axes.index(a) for a in order]))
    pos = ref._axes.index(first_axis)
    axes = list(ref._axes)
    axes[pos] = first_axis if to is None else to
    return NamedTensor(torch.cat(tensors, dim=pos), axes)


def stack(*operands: TensorLike, to: Axis) -> NamedTensor:
    if not operands:
        raise ValueError("stack requires at least one operand")
    if not isinstance(to, Axis):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise TypeError(f"stack to must be Axis, got {to!r}")
    ops = [_as_named_tensor(x) for x in operands]
    ref = ops[0]
    base = ref.shape
    if to in base:
        raise ValueError(f"stack target axis {to} already exists in operand axes {ref._axes}")
    tensors: list[torch.Tensor] = [ref._tensor]
    for i, x in enumerate(ops[1:], start=1):
        if x.shape != base:
            raise ValueError(f"stack operand {i} has axes {x.shape}, expected {base}")
        tensors.append(x._tensor.permute([x._axes.index(a) for a in ref._axes]))
    return NamedTensor(torch.stack(tensors, dim=0), [to, *ref._axes])


def unbind(x: TensorLike, on: Axis) -> tuple[NamedTensor, ...]:
    return _as_named_tensor(x).unbind(on)


def where(cond: TensorLike, x: Operand, y: Operand) -> NamedTensor:
    c = _as_named_tensor(cond)
    if c.dtype is not torch.bool:
        raise TypeError(f"where condition must have dtype torch.bool, got {c.dtype}")
    vx: NamedTensor | Scalar = x if isinstance(x, _SCALAR) else _as_named_tensor(x)
    vy: NamedTensor | Scalar = y if isinstance(y, _SCALAR) else _as_named_tensor(y)
    tensors = [t for t in (c, vx, vy) if isinstance(t, NamedTensor)]
    axes = _union_axes(tensors)
    cx = c._align_to(axes)
    tx = vx._align_to(axes) if isinstance(vx, NamedTensor) else vx
    ty = vy._align_to(axes) if isinstance(vy, NamedTensor) else vy
    return NamedTensor(torch.where(cx, tx, ty), axes)
