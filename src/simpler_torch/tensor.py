import math
import operator

import torch

from .axis import Axes, Axis, AxisIndex

_SCALAR = (int, float, bool)


def _axis_list(axes):
    if not isinstance(axes, (list, tuple, Axes)):
        raise TypeError(f"axes must be a list, tuple or Axes, got {type(axes).__name__}")
    axes = list(axes)
    for axis in axes:
        if not isinstance(axis, Axis):
            raise TypeError(f"axes must contain only Axis objects, got {axis!r}")
    return axes


def as_tensor_with_axes(x):
    return x if isinstance(x, TensorWithAxes) else TensorWithAxes(*x)


def _union_axes(operands):
    sizes = {}
    for i, x in enumerate(operands):
        for axis, n in zip(x._axes, x._tensor.shape):
            if axis in sizes:
                j, m = sizes[axis]
                if m != n:
                    raise ValueError(f"axis {axis} length mismatch: operand {j} has {m}, operand {i} has {n}")
            else:
                sizes[axis] = (i, n)
    return list(sizes)


def _binary(op):
    def forward(self, other):
        return self._apply_binary(other, op)

    def reverse(self, other):
        return self._apply_binary(other, lambda a, b: op(b, a))

    return forward, reverse


def _equality(op):
    def compare(self, other):
        if isinstance(other, (*_SCALAR, TensorWithAxes)) or (
            isinstance(other, tuple) and len(other) == 2 and isinstance(other[0], torch.Tensor)
        ):
            return self._apply_binary(other, op)
        return NotImplemented

    return compare


def _unary(op):
    def apply(self):
        return TensorWithAxes(op(self._tensor), self._axes)

    return apply


class TensorWithAxes:
    def __init__(self, tensor, axes):
        axes = _axis_list(axes)
        if tensor.ndim != len(axes):
            raise ValueError(f"tensor of shape {tuple(tensor.shape)} has {tensor.ndim} dims but got {len(axes)} axes {axes}")
        if len(set(axes)) != len(axes):
            raise ValueError(f"duplicate axes {axes} for tensor of shape {tuple(tensor.shape)}")
        self._tensor = tensor
        self._axes = axes

    @property
    def axes(self):
        return frozenset(self._axes)

    @property
    def shape(self):
        return dict(zip(self._axes, self._tensor.shape))

    @property
    def ndim(self):
        return self._tensor.ndim

    @property
    def dtype(self):
        return self._tensor.dtype

    @property
    def device(self):
        return self._tensor.device

    def item(self):
        return self._tensor.item()

    def __bool__(self):
        return bool(self._tensor)

    def __repr__(self):
        content = self._tensor.item() if self._tensor.ndim == 0 else self.shape
        return f"TensorWithAxes({content}, dtype={self._tensor.dtype})"

    def tensor(self, *axes):
        if len(axes) == 1 and not isinstance(axes[0], Axis):
            axes = axes[0]
        axes = _axis_list(axes)
        if len(axes) != len(set(axes)):
            raise ValueError(f"duplicate export axes {axes} for tensor axes {self._axes}")
        if set(axes) != set(self._axes):
            missing = [a for a in self._axes if a not in axes]
            extra = [a for a in axes if a not in self._axes]
            raise ValueError(f"export axes {axes} do not match tensor axes {self._axes}: missing {missing}, unexpected {extra}")
        return self._tensor.permute([self._axes.index(a) for a in axes])

    def _align_to(self, target):
        order = [a for a in target if a in self._axes]
        t = self._tensor.permute([self._axes.index(a) for a in order])
        return t.reshape([t.shape[order.index(a)] if a in self._axes else 1 for a in target])

    def _apply_binary(self, other, op):
        if isinstance(other, _SCALAR):
            return TensorWithAxes(op(self._tensor, other), self._axes)
        other = as_tensor_with_axes(other)
        axes = _union_axes([self, other])
        return TensorWithAxes(op(self._align_to(axes), other._align_to(axes)), axes)

    def __getitem__(self, items):
        if not isinstance(items, tuple):
            items = (items,)
        index = [slice(None)] * len(self._axes)
        renames = {}
        flips = []
        seen = set()
        for item in items:
            new = None
            if isinstance(item, slice):
                if item.step is not None:
                    raise ValueError(f"rename syntax does not accept step, got {item!r}")
                source, new = item.start, item.stop
                if new is None:
                    raise ValueError(f"rename requires a target Axis after ':', got {item!r}")
                if isinstance(source, AxisIndex):
                    if not isinstance(source.index, slice):
                        raise ValueError(f"renaming {source.axis} to {new} requires a slice index, got {source.index!r}")
                    axis, idx = source.axis, source.index
                elif isinstance(source, Axis):
                    axis, idx = source, slice(None)
                else:
                    raise TypeError(f"rename source must be Axis or AxisIndex, got {source!r}")
            elif isinstance(item, AxisIndex):
                axis, idx = item.axis, item.index
                if not isinstance(idx, slice) and (isinstance(idx, bool) or not isinstance(idx, int)):
                    raise TypeError(f"index on axis {axis} must be a slice or int, got {idx!r}")
            else:
                raise TypeError(f"subscript item must be AxisIndex or rename slice, got {item!r}")
            pos = self._axes.index(axis)
            if pos in seen:
                raise ValueError(f"axis {axis} is specified more than once")
            seen.add(pos)
            if isinstance(idx, slice) and idx.step is not None and idx.step < 0:
                n = self._tensor.shape[pos]
                r = range(*idx.indices(n))
                if len(r) == 0:
                    idx = slice(0, 0, 1)
                else:
                    flips.append(pos)
                    idx = slice((n - 1) - r[0], (n - 1) - r[-1] + 1, -idx.step)
            index[pos] = idx
            if new is not None:
                renames[pos] = new
        t = torch.flip(self._tensor, dims=flips) if flips else self._tensor
        t = t[tuple(index)]
        axes = [renames.get(p, a) for p, a in enumerate(self._axes) if isinstance(index[p], slice)]
        return TensorWithAxes(t, axes)

    def merge(self, on, to):
        on = _axis_list(on)
        if not on:
            raise ValueError("merge requires at least one axis in on")
        if len(set(on)) != len(on):
            raise ValueError(f"duplicate axes {on} in merge")
        pos = [self._axes.index(a) for a in on]
        first = min(pos)
        before = [p for p in range(first) if p not in pos]
        after = [p for p in range(first, len(self._axes)) if p not in pos]
        size = self._tensor.shape
        t = self._tensor.permute(before + pos + after)
        shape = [size[p] for p in before] + [math.prod([size[p] for p in pos])] + [size[p] for p in after]
        axes = [self._axes[p] for p in before] + [to] + [self._axes[p] for p in after]
        return TensorWithAxes(t.reshape(shape), axes)

    def split(self, on, to):
        if not to:
            raise ValueError("split requires at least one target axis in to")
        pos = self._axes.index(on)
        shape = list(self._tensor.shape)
        shape[pos : pos + 1] = to.values()
        axes = list(self._axes)
        axes[pos : pos + 1] = to.keys()
        return TensorWithAxes(self._tensor.reshape(shape), axes)

    def unbind(self, on):
        pos = self._axes.index(on)
        axes = [a for a in self._axes if a is not on]
        return tuple(TensorWithAxes(t, axes) for t in self._tensor.unbind(pos))

    def apply(self, fn, *args, on=None, to=None, **kwargs):
        if on is None:
            if to is not None:
                raise ValueError("apply with to requires a single Axis in on")
            out = fn(self._tensor, *args, **kwargs)
            dims = None
        elif isinstance(on, Axis):
            dims = [self._axes.index(on)]
            out = fn(self._tensor, *args, dim=dims[0], **kwargs)
        elif isinstance(on, list):
            if not on:
                raise ValueError("apply requires at least one axis in on")
            if to is not None:
                raise ValueError("apply with to requires a single Axis in on")
            dims = [self._axes.index(a) for a in on]
            out = fn(self._tensor, *args, dim=dims, **kwargs)
        else:
            raise TypeError(f"apply on must be None, Axis, or list of Axis, got {on!r}")
        if isinstance(out, tuple):
            return tuple(self._wrap_output(o, dims, to) for o in out)
        return self._wrap_output(out, dims, to)

    def _wrap_output(self, out, dims, to):
        size = self._tensor.shape
        if dims is None:
            if out.shape != size:
                raise ValueError(f"elementwise fn changed shape from {tuple(size)} to {tuple(out.shape)}")
            return TensorWithAxes(out, self._axes)
        keep = [p for p in range(len(self._axes)) if p not in dims]
        kept = tuple(size[p] for p in keep)
        if out.ndim == len(self._axes) and tuple(out.shape[p] for p in keep) == kept:
            axes = list(self._axes)
            if to is not None:
                axes[dims[0]] = to
            return TensorWithAxes(out, axes)
        if to is None and out.ndim == len(keep) and tuple(out.shape) == kept:
            return TensorWithAxes(out, [self._axes[p] for p in keep])
        raise ValueError(f"fn output shape {tuple(out.shape)} is incompatible with input {self.shape} on {[self._axes[p] for p in dims]}")

    __add__, __radd__ = _binary(operator.add)
    __sub__, __rsub__ = _binary(operator.sub)
    __mul__, __rmul__ = _binary(operator.mul)
    __truediv__, __rtruediv__ = _binary(operator.truediv)
    __floordiv__, __rfloordiv__ = _binary(operator.floordiv)
    __mod__, __rmod__ = _binary(operator.mod)
    __pow__, __rpow__ = _binary(operator.pow)
    __and__, __rand__ = _binary(operator.and_)
    __or__, __ror__ = _binary(operator.or_)
    __xor__, __rxor__ = _binary(operator.xor)
    __lt__ = _binary(operator.lt)[0]
    __le__ = _binary(operator.le)[0]
    __gt__ = _binary(operator.gt)[0]
    __ge__ = _binary(operator.ge)[0]
    __eq__ = _equality(operator.eq)
    __ne__ = _equality(operator.ne)
    __neg__ = _unary(operator.neg)
    __pos__ = _unary(operator.pos)
    __abs__ = _unary(operator.abs)
    __invert__ = _unary(operator.invert)
