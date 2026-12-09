from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Final, NoReturn, overload

import torch

_AXIS_POOL: dict[str, Axis] = {}
_PAIR_POOL: dict[tuple[str | None, ...], AxisPair] = {}


@torch.compiler.assume_constant_result  # pyright: ignore[reportUnknownMemberType]
def _intern_axis(name: str) -> Axis:
    axis = _AXIS_POOL.get(name)
    if axis is None:
        new = object.__new__(Axis)
        object.__setattr__(new, "name", name)
        axis = _AXIS_POOL.setdefault(name, new)
    return axis


@torch.compiler.assume_constant_result  # pyright: ignore[reportUnknownMemberType]
def _intern_pair(names: tuple[str | None, ...]) -> AxisPair:
    pair = _PAIR_POOL.get(names)
    if pair is None:
        new = object.__new__(AxisPair)
        object.__setattr__(new, "items", tuple(_intern_axis(n) if n is not None else skip for n in names))
        object.__setattr__(new, "_names", names)
        pair = _PAIR_POOL.setdefault(names, new)
    return pair


def _pair_names(other: Axis | _Skip | AxisPair) -> tuple[str | None, ...] | None:
    if isinstance(other, AxisPair):
        return other._names  # pyright: ignore[reportPrivateUsage]
    if isinstance(other, Axis):
        return (other.name,)
    if isinstance(other, _Skip):  # pyright: ignore[reportUnnecessaryIsInstance]
        return (None,)
    return None


def _unpickle_skip() -> _Skip:
    return skip


class _Skip:
    __slots__ = ()

    def __and__(self, other: Axis | _Skip | AxisPair) -> AxisPair:
        rhs = _pair_names(other)
        return NotImplemented if rhs is None else _intern_pair((None, *rhs))

    def __reduce__(self) -> tuple[Callable[[], _Skip], tuple[()]]:
        return (_unpickle_skip, ())

    def __repr__(self) -> str:
        return "skip"


skip: Final[_Skip] = _Skip()


class Axis:
    __slots__ = ("name",)
    name: str

    def __new__(cls, name: str) -> Axis:
        if not isinstance(name, str):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"axis name must be str, got {name!r}")
        if not name.isidentifier():
            raise ValueError(f"axis name must be a valid Python identifier, got {name!r}")
        return _intern_axis(name)

    def __setattr__(self, attr: str, value: object) -> NoReturn:
        raise AttributeError(f"Axis is immutable; cannot set attribute {attr!r}")

    def __delattr__(self, attr: str) -> NoReturn:
        raise AttributeError(f"Axis is immutable; cannot delete attribute {attr!r}")

    def __reduce__(self) -> tuple[Callable[[str], Axis], tuple[str]]:
        return (_intern_axis, (self.name,))

    def __getitem__(self, index: int | slice) -> AxisIndex:
        return AxisIndex(self, index)

    def __and__(self, other: Axis | _Skip | AxisPair) -> AxisPair:
        rhs = _pair_names(other)
        return NotImplemented if rhs is None else _intern_pair((self.name, *rhs))

    def __repr__(self) -> str:
        return self.name


class AxisPair:
    __slots__ = ("items", "_names")
    items: tuple[Axis | _Skip, ...]
    _names: tuple[str | None, ...]

    def __new__(cls, *items: Axis | _Skip) -> AxisPair:
        names: list[str | None] = []
        for item in items:
            if isinstance(item, _Skip):
                names.append(None)
            elif isinstance(item, Axis):  # pyright: ignore[reportUnnecessaryIsInstance]
                names.append(item.name)
            else:
                raise TypeError(f"AxisPair item must be Axis or skip, got {item!r}")
        return _intern_pair(tuple(names))

    def __setattr__(self, attr: str, value: object) -> NoReturn:
        raise AttributeError(f"AxisPair is immutable; cannot set attribute {attr!r}")

    def __delattr__(self, attr: str) -> NoReturn:
        raise AttributeError(f"AxisPair is immutable; cannot delete attribute {attr!r}")

    def __reduce__(self) -> tuple[Callable[[tuple[str | None, ...]], AxisPair], tuple[tuple[str | None, ...]]]:
        return (_intern_pair, (self._names,))

    def __len__(self) -> int:
        return len(self.items)

    def __and__(self, other: Axis | _Skip | AxisPair) -> AxisPair:
        rhs = _pair_names(other)
        return NotImplemented if rhs is None else _intern_pair((*self._names, *rhs))

    def __repr__(self) -> str:
        return " & ".join(repr(item) for item in self.items)


class AxisIndex:
    axis: Axis
    index: int | slice

    def __init__(self, axis: Axis, index: int | slice) -> None:
        if not isinstance(axis, Axis):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"AxisIndex axis must be Axis, got {axis!r}")
        self.axis = axis
        self.index = index

    def __repr__(self) -> str:
        return f"AxisIndex(axis={self.axis!r}, index={self.index!r})"


class Axes(Sequence[Axis]):
    _axes: tuple[Axis, ...]

    def __init__(self, *names: str) -> None:
        for group in names:
            if not isinstance(group, str):  # pyright: ignore[reportUnnecessaryIsInstance]
                raise TypeError(f"Axes argument must be str, got {group!r}")
        parsed = [part for group in names for part in group.split()]
        if not parsed:
            raise ValueError("Axes requires at least one axis name")
        if len(set(parsed)) != len(parsed):
            raise ValueError(f"duplicate axis names in Axes({', '.join(repr(n) for n in names)})")
        for name in parsed:
            if name in _AXES_RESERVED:
                raise ValueError(f"axis name {name!r} conflicts with Axes attribute")
        axes = tuple(Axis(name) for name in parsed)
        self._axes = axes
        for name, axis in zip(parsed, axes):
            setattr(self, name, axis)

    if TYPE_CHECKING:
        def __getattr__(self, name: str) -> Axis: ...

    def __reduce__(self) -> tuple[type[Axes], tuple[str, ...]]:
        return (Axes, tuple(a.name for a in self._axes))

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


_AXES_RESERVED: Final[frozenset[str]] = frozenset(
    {"_axes", *(name for cls in Axes.__mro__ for name in cls.__dict__)}
)


def _unpickle_ax() -> _Ax:
    return ax


class _Ax:
    __slots__ = ()

    def __getattr__(self, name: str) -> Axis:
        if (name.startswith("__") and name.endswith("__")) or not name.isidentifier():
            raise AttributeError(f"ax has no attribute {name!r}")
        return _intern_axis(name)

    def __setattr__(self, attr: str, value: object) -> NoReturn:
        raise AttributeError(f"ax is immutable; cannot set attribute {attr!r}")

    def __delattr__(self, attr: str) -> NoReturn:
        raise AttributeError(f"ax is immutable; cannot delete attribute {attr!r}")

    def __reduce__(self) -> tuple[Callable[[], _Ax], tuple[()]]:
        return (_unpickle_ax, ())

    def __repr__(self) -> str:
        return "ax"


ax: Final[_Ax] = _Ax()
