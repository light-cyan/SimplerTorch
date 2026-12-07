from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import threading
from types import FunctionType
from typing import TYPE_CHECKING, Any, Final, NoReturn, overload

import torch

_POOL_LOCK = threading.RLock()
_AXIS_POOL: dict[str, Axis] = {}
_TRACE_AXIS_POOL: dict[str, Axis] = {}
_PAIR_POOL: dict[tuple[str | None, ...], AxisPair] = {}
_TRACE_PAIR_POOL: dict[tuple[str | None, ...], AxisPair] = {}


def _new_axis(name: str) -> Axis:
    new = object.__new__(Axis)
    object.__setattr__(new, "name", name)
    return new


@torch.compiler.assume_constant_result
def _intern_axis_trace(name: str) -> Axis:
    with _POOL_LOCK:
        axis = _AXIS_POOL.get(name) or _TRACE_AXIS_POOL.get(name)
        if axis is None:
            axis = _new_axis(name)
            _TRACE_AXIS_POOL[name] = axis
        return axis


def _intern_axis(name: str) -> Axis:
    axis = _AXIS_POOL.get(name)
    if axis is not None:
        return axis
    if not torch.compiler.is_compiling():
        with _POOL_LOCK:
            axis = _AXIS_POOL.get(name)
            if axis is None:
                axis = _TRACE_AXIS_POOL.get(name) or _new_axis(name)
                _AXIS_POOL[name] = axis
            return axis
    return _intern_axis_trace(name)


def _new_pair(names: tuple[str | None, ...], resolve_axis: Callable[[str], Axis]) -> AxisPair:
    new = object.__new__(AxisPair)
    object.__setattr__(new, "items", tuple(resolve_axis(n) if n is not None else skip for n in names))
    object.__setattr__(new, "_names", names)
    return new


@torch.compiler.assume_constant_result
def _intern_pair_trace(names: tuple[str | None, ...]) -> AxisPair:
    with _POOL_LOCK:
        pair = _PAIR_POOL.get(names) or _TRACE_PAIR_POOL.get(names)
        if pair is None:
            pair = _new_pair(names, _intern_axis_trace)
            _TRACE_PAIR_POOL[names] = pair
        return pair


def _intern_pair(names: tuple[str | None, ...]) -> AxisPair:
    pair = _PAIR_POOL.get(names)
    if pair is not None:
        return pair
    if not torch.compiler.is_compiling():
        with _POOL_LOCK:
            pair = _PAIR_POOL.get(names)
            if pair is None:
                pair = _TRACE_PAIR_POOL.get(names) or _new_pair(names, _intern_axis)
                _PAIR_POOL[names] = pair
            return pair
    return _intern_pair_trace(names)


def _unpickle_skip() -> _Skip:
    return skip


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

    def __reduce__(self) -> tuple[Callable[[], _Skip], tuple[()]]:
        return (_unpickle_skip, ())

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

    def __setattr__(self, attr: str, value: object) -> NoReturn:
        raise AttributeError(f"Axis is immutable; cannot set attribute {attr!r}")

    def __delattr__(self, attr: str) -> NoReturn:
        raise AttributeError(f"Axis is immutable; cannot delete attribute {attr!r}")

    def __reduce__(self) -> tuple[Callable[[str], Axis], tuple[str]]:
        return (_intern_axis, (self.name,))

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
        names: list[str | None] = []
        for item in items:
            if item is skip:
                names.append(None)
            elif isinstance(item, Axis):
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


if TYPE_CHECKING:
    class _Ax(Axis):
        def __new__(cls) -> _Ax: ...
        def __getattr__(self, name: str) -> Axis: ...
else:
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


def _unwrap_functions(fn: object) -> list[FunctionType]:
    targets: list[FunctionType] = []
    seen: set[int] = set()
    cur: object = fn
    while id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (staticmethod, classmethod)):
            cur = cur.__func__
            continue
        if isinstance(cur, FunctionType):
            targets.append(cur)
        wrapped = getattr(cur, "__wrapped__", None)
        if wrapped is None:
            break
        cur = wrapped
    return targets


def with_axes[F: Callable[..., Any] | staticmethod[Any, Any] | classmethod[Any, Any, Any]](fn: F) -> F:
    targets = _unwrap_functions(fn)
    if not targets:
        raise TypeError(f"with_axes expects a function, staticmethod, or classmethod, got {fn!r}")
    for target in targets:
        if target.__defaults__ is not None and any(v is ax for v in target.__defaults__):
            raise ValueError(
                f"with_axes placeholder ax in {target.__qualname__} must be placed in keyword-only parameters after '*'"
            )
    for target in targets:
        if target.__kwdefaults__ is not None:
            for name, value in target.__kwdefaults__.items():
                if value is ax:
                    target.__kwdefaults__[name] = Axis(name)
    return fn
