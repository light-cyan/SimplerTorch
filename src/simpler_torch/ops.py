import torch

from .axis import Axis
from .tensor import _SCALAR, TensorWithAxes, _union_axes, as_tensor_with_axes


def contract(*operands, on=()):
    if not operands:
        raise ValueError("contract requires at least one operand")
    ops = [as_tensor_with_axes(x) for x in operands]
    if on == ():
        items = []
    elif isinstance(on, (Axis, tuple)):
        items = [on]
    elif isinstance(on, list):
        items = on
    else:
        raise TypeError(f"contract on must be Axis, tuple, or list, got {on!r}")
    for item in items:
        if not isinstance(item, (Axis, tuple)):
            raise TypeError(f"contract on item must be Axis or tuple, got {item!r}")
    groups = [i for i in items if isinstance(i, tuple)] + [i for i in items if isinstance(i, Axis)]
    remaining = [list(x._axes) for x in ops]
    ids = [[None] * len(x._axes) for x in ops]
    next_id = 0
    for group in groups:
        if isinstance(group, Axis):
            axis = group
            holders = [i for i, rest in enumerate(remaining) if axis in rest]
            if len(holders) < min(2, len(ops)):
                raise ValueError(f"shared axis {axis} must be held by at least {min(2, len(ops))} operands, found in operands {holders}")
            members = [(i, axis) for i in holders]
        else:
            if len(group) != len(ops) or sum(a is not None for a in group) < 2:
                raise ValueError(f"paired axes {group} must have one entry per operand ({len(ops)}) with at least 2 axes")
            members = [(i, a) for i, a in enumerate(group) if a is not None]
        first = None
        for i, axis in members:
            if axis not in remaining[i]:
                raise ValueError(f"axis {axis} of operand {i} is missing or already consumed")
            pos = ops[i]._axes.index(axis)
            n = ops[i]._tensor.shape[pos]
            if first is None:
                first = (i, axis, n)
            elif n != first[2]:
                raise ValueError(f"contracted axis {axis} of operand {i} has length {n}, but axis {first[1]} of operand {first[0]} has length {first[2]}")
            remaining[i].remove(axis)
            ids[i][pos] = next_id
        next_id += 1
    free = {}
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
    args = []
    for x, sub in zip(ops, ids):
        args += [x._tensor, sub]
    args.append([k for _, _, k in free.values()])
    return TensorWithAxes(torch.einsum(*args), list(free))


def cat(*operands, on, to=None):
    if not operands:
        raise ValueError("cat requires at least one operand")
    ops = [as_tensor_with_axes(x) for x in operands]
    if isinstance(on, tuple):
        if len(on) != len(ops):
            raise ValueError(f"cat on tuple length {len(on)} must match operand count {len(ops)}")
        if to is None:
            raise ValueError(f"cat over differently named axes {on} requires to")
    elif isinstance(on, Axis):
        on = (on,) * len(ops)
    else:
        raise TypeError(f"cat on must be Axis or tuple of Axis, got {on!r}")
    ref = ops[0]
    if on[0] not in ref._axes:
        raise ValueError(f"cat operand 0 does not have axis {on[0]}")
    base = ref.shape
    del base[on[0]]
    tensors = []
    for i, (x, axis) in enumerate(zip(ops, on)):
        if axis not in x._axes:
            raise ValueError(f"cat operand {i} does not have axis {axis}")
        rest = x.shape
        del rest[axis]
        if rest != base:
            raise ValueError(f"cat operand {i} has non-concatenated axes {rest}, expected {base}")
        order = [axis if a is on[0] else a for a in ref._axes]
        tensors.append(x._tensor.permute([x._axes.index(a) for a in order]))
    pos = ref._axes.index(on[0])
    axes = list(ref._axes)
    axes[pos] = on[0] if to is None else to
    return TensorWithAxes(torch.cat(tensors, dim=pos), axes)


def stack(*operands, to):
    if not operands:
        raise ValueError("stack requires at least one operand")
    ops = [as_tensor_with_axes(x) for x in operands]
    ref = ops[0]
    base = ref.shape
    for i, x in enumerate(ops):
        if x.shape != base:
            raise ValueError(f"stack operand {i} has axes {x.shape}, expected {base}")
    tensors = [x._tensor.permute([x._axes.index(a) for a in ref._axes]) for x in ops]
    return TensorWithAxes(torch.stack(tensors, dim=0), [to, *ref._axes])


def unbind(x, on):
    return as_tensor_with_axes(x).unbind(on)


def where(cond, x, y):
    args = [as_tensor_with_axes(cond)] + [a if isinstance(a, _SCALAR) else as_tensor_with_axes(a) for a in (x, y)]
    axes = _union_axes([a for a in args if isinstance(a, TensorWithAxes)])
    values = [a._align_to(axes) if isinstance(a, TensorWithAxes) else a for a in args]
    return TensorWithAxes(torch.where(*values), axes)
