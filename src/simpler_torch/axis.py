import torch

_AXIS_POOL: dict[str, "Axis"] = {}


@torch.compiler.assume_constant_result
def _intern_axis(name):
    axis = _AXIS_POOL.get(name)
    if axis is None:
        axis = object.__new__(Axis)
        axis.name = name
        _AXIS_POOL[name] = axis
    return axis


class Axis:
    __slots__ = ("name",)

    def __new__(cls, name):
        return _intern_axis(name)

    def __getitem__(self, index):
        return AxisIndex(self, index)

    def __repr__(self):
        return self.name


class AxisIndex:
    def __init__(self, axis, index):
        self.axis = axis
        self.index = index

    def __repr__(self):
        return f"AxisIndex(axis={self.axis!r}, index={self.index!r})"


class Axes:
    def __init__(self, *names):
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate axis names in Axes{names}")
        for name in names:
            setattr(self, name, Axis(name))

    def __iter__(self):
        return iter(self.__dict__.values())
