from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Final, overload

import torch

_AXIS_POOL: dict[str, Axis] = {}
_PAIR_POOL: dict[tuple[str | None, ...], AxisPair] = {}


@torch.compiler.assume_constant_result
def _intern_axis(name: str) -> Axis:
    axis = _AXIS_POOL.get(name)
    if axis is None:
        axis = object.__new__(Axis)
        axis.name = name
        _AXIS_POOL[name] = axis
    return axis


@torch.compiler.assume_constant_result
def _intern_pair(names: tuple[str | None, ...]) -> AxisPair:
    pair = _PAIR_POOL.get(names)
    if pair is None:
        pair = object.__new__(AxisPair)
        pair.items = tuple(_intern_axis(n) if n is not None else skip for n in names)
        pair._names = names
        _PAIR_POOL[names] = pair
    return pair


class _Skip:
    __slots__ = ()

    def __and__(self, other: Axis | _Skip | AxisPair) -> AxisPair:
        if isinstance(other, AxisPair):
            return _intern_pair((None, *other._names))
        if isinstance(other, Axis):
            return _intern_pair((None, other.name))
        if isinstance(other, _Skip):
            return _intern_pair((None, None))
        return NotImplemented

    def __repr__(self) -> str:
        return "skip"


skip: Final[_Skip] = _Skip()


class Axis:
    __slots__ = ("name",)
    name: str

    def __new__(cls, name: str) -> Axis:
        if not name.isidentifier():
            raise ValueError(f"axis name must be a valid Python identifier, got {name!r}")
        return _intern_axis(name)

    def __getitem__(self, index: int | slice) -> AxisIndex:
        return AxisIndex(self, index)

    def __and__(self, other: Axis | _Skip | AxisPair) -> AxisPair:
        if isinstance(other, AxisPair):
            return _intern_pair((self.name, *other._names))
        if isinstance(other, Axis):
            return _intern_pair((self.name, other.name))
        if isinstance(other, _Skip):
            return _intern_pair((self.name, None))
        return NotImplemented

    def __repr__(self) -> str:
        return self.name


class AxisPair:
    __slots__ = ("items", "_names")
    items: tuple[Axis | _Skip, ...]
    _names: tuple[str | None, ...]

    def __new__(cls, *items: Axis | _Skip) -> AxisPair:
        return _intern_pair(tuple(None if a is skip else a.name for a in items))

    def __len__(self) -> int:
        return len(self.items)

    def __and__(self, other: Axis | _Skip | AxisPair) -> AxisPair:
        if isinstance(other, AxisPair):
            return _intern_pair((*self._names, *other._names))
        if isinstance(other, Axis):
            return _intern_pair((*self._names, other.name))
        if isinstance(other, _Skip):
            return _intern_pair((*self._names, None))
        return NotImplemented

    def __repr__(self) -> str:
        return " & ".join(repr(item) for item in self.items)


class AxisIndex:
    axis: Axis
    index: int | slice

    def __init__(self, axis: Axis, index: int | slice) -> None:
        self.axis = axis
        self.index = index

    def __repr__(self) -> str:
        return f"AxisIndex(axis={self.axis!r}, index={self.index!r})"


class Axes(Sequence[Axis]):
    _axes: tuple[Axis, ...]

    def __init__(self, *names: str) -> None:
        parsed = [part for group in names for part in group.split()]
        if not parsed:
            raise ValueError("Axes requires at least one axis name")
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"duplicate axis names in Axes({', '.join(repr(n) for n in names)})")
        axes = tuple(Axis(name) for name in parsed)
        self._axes = axes
        for name, axis in zip(parsed, axes):
            setattr(self, name, axis)

    if TYPE_CHECKING:
        def __getattr__(self, name: str) -> Axis: ...

    @overload
    def __getitem__(self, index: int) -> Axis: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[Axis, ...]: ...
    def __getitem__(self, index: int | slice) -> Axis | tuple[Axis, ...]:
        return self._axes[index]

    def __len__(self) -> int:
        return len(self._axes)

    def __iter__(self) -> Iterator[Axis]:
        return iter(self._axes)

    def __repr__(self) -> str:
        return f"Axes({' '.join(a.name for a in self._axes)!r})"
