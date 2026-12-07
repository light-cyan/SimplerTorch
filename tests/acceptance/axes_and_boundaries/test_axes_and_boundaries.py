"""Acceptance tests for Axis, AxisIndex, AxisPair, skip, Axes, ax, with_axes, NamedTensor boundaries, and public API.

Requirement reference: design/named-tensor-design.md
- Section: 维度对象与命名空间 (Axis, AxisIndex, AxisPair & skip, Axes, ax & @with_axes)
- Section: 带轴张量与进出边界 (bind & NamedTensor construction, metadata, scalar interface, .tensor(*axes))
"""

from collections.abc import Iterable, Sequence
import copy
import functools
import inspect
import pickle

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import simpler_torch
from simpler_torch import (
    Axes,
    Axis,
    AxisIndex,
    AxisPair,
    NamedTensor,
    ax,
    bind,
    cat,
    contract,
    skip,
    stack,
    unbind,
    with_axes,
)


def _make_axis_in_other_scope(name: str) -> Axis:
    return Axis(name)


def _make_pair_in_other_scope(a: str, b: str) -> AxisPair:
    return Axis(a) & Axis(b)


def test_public_exports() -> None:
    """Verify top-level public API symbols exported by simpler_torch."""
    expected = {
        "Axis",
        "Axes",
        "AxisIndex",
        "AxisPair",
        "ax",
        "skip",
        "with_axes",
        "NamedTensor",
        "bind",
        "contract",
        "cat",
        "stack",
        "unbind",
        "where",
    }
    assert set(simpler_torch.__all__) == expected
    for name in expected:
        assert hasattr(simpler_torch, name)


def test_axis_interning_and_identity_equality() -> None:
    """Requirement: Same-name Axis instances intern to the same object; equality holds only among Axis instances."""
    b1 = Axis("Acc_B")
    b2 = _make_axis_in_other_scope("Acc_B")
    l1 = Axis("Acc_L")
    assert b1 is b2
    assert b1 == b2
    assert hash(b1) == hash(b2)
    assert b1 is not l1
    assert b1 != l1
    assert (b1 == "Acc_B") is False
    assert (b1 != "Acc_B") is True
    assert repr(b1) == "Acc_B"


def test_axis_pair_and_skip_interning() -> None:
    """Requirement: Axis and skip chain via & into interned, hashable AxisPair instances."""
    E, In, S, L = Axes("Acc_P_E", "Acc_P_In", "Acc_P_S", "Acc_P_L")
    p1 = E & In
    p2 = _make_pair_in_other_scope("Acc_P_E", "Acc_P_In")
    assert isinstance(p1, AxisPair)
    assert p1 is p2
    assert hash(p1) == hash(p2)
    assert (p1 == (E, In)) is False

    s_pair = skip & skip & S & L
    assert s_pair is (skip & (skip & S) & L)
    assert s_pair is ((skip & skip) & (S & L))
    assert s_pair is AxisPair(skip, skip, S, L)
    assert s_pair.items == (skip, skip, S, L)
    assert len(s_pair) == 4
    assert repr(skip) == "skip"
    assert repr(p1) == "Acc_P_E & Acc_P_In"
    assert repr(s_pair) == "skip & skip & Acc_P_S & Acc_P_L"
    assert not isinstance(p1, Iterable)
    assert (E & (In & S)) is (E & In & S)
    assert (skip & skip).items == (skip, skip)
    assert frozenset({E, p1, s_pair}) == frozenset({Axis("Acc_P_E"), p2, skip & skip & S & L})


def test_axis_index_descriptor() -> None:
    """Requirement: ax[index] creates AxisIndex binding axis and slice/int index."""
    L = Axis("Acc_Idx_L")
    s_idx = L[1:8:2]
    i_idx = L[-1]
    assert isinstance(s_idx, AxisIndex)
    assert s_idx.axis is L
    assert s_idx.index == slice(1, 8, 2)
    assert isinstance(i_idx, AxisIndex)
    assert i_idx.axis is L
    assert i_idx.index == -1


def test_axes_namespace_sequence_unpacking_and_uniqueness() -> None:
    """Requirement: Axes(*names) splits whitespace-separated strings, validates non-empty/identifiers/uniqueness, and implements Sequence[Axis]."""
    ns = Axes("Acc_N1 Acc_N2", "Acc_N3")
    assert isinstance(ns, Sequence)
    a, b, c = ns
    assert a is ns.Acc_N1 is Axis("Acc_N1")
    assert b is ns.Acc_N2 is Axis("Acc_N2")
    assert c is ns.Acc_N3 is Axis("Acc_N3")
    assert len(ns) == 3
    assert ns[0] is a and ns[-1] is c and ns[1:] == (b, c)
    assert b in ns and ns.index(b) == 1 and ns.count(a) == 1
    assert list(reversed(ns)) == [c, b, a]
    assert repr(ns) == "Axes('Acc_N1 Acc_N2 Acc_N3')"
    assert list(Axes("Acc_Single")) == [Axis("Acc_Single")]
    assert list(Axes("Acc_N1 Acc_N2 Acc_N3")) == [a, b, c]
    with pytest.raises(ValueError):
        Axes()
    with pytest.raises(ValueError):
        Axes("   ")
    with pytest.raises(ValueError):
        Axes("Acc_Dup Acc_Other", "Acc_Dup")
    with pytest.raises(ValueError):
        Axis("1invalid")
    with pytest.raises(ValueError):
        Axes("Acc_Ok 1invalid")


def test_construction_valid_forms_and_zero_dim() -> None:
    """Requirement: bind and NamedTensor accept variadic Axis or Sequence[Axis]; 0D tensor binds to 0 axes."""
    B, L, E = Axes("Acc_C_B", "Acc_C_L", "Acc_C_E")
    t = torch.randn(2, 3, 4)
    assert bind(t, B, L, E).axes == frozenset({B, L, E})
    assert bind(t, [B, L, E]).axes == frozenset({B, L, E})
    assert NamedTensor(t, B, L, E).axes == frozenset({B, L, E})
    assert NamedTensor(t, [B, L, E]).axes == frozenset({B, L, E})
    assert NamedTensor(t, (B, L, E)).axes == frozenset({B, L, E})
    assert NamedTensor(t, Axes("Acc_C_B", "Acc_C_L", "Acc_C_E")).axes == frozenset({B, L, E})

    scalar = bind(torch.tensor(3.25))
    assert scalar.ndim == 0
    assert scalar.axes == frozenset()
    assert scalar.shape == {}
    assert NamedTensor(torch.tensor(3.25)).ndim == 0
    assert NamedTensor(torch.tensor(3.25), []).ndim == 0
    assert NamedTensor(torch.tensor(3.25), ()).ndim == 0


def test_construction_validation_errors() -> None:
    """Requirement: Construction validates ndim match and axis uniqueness."""
    B = Axis("Acc_V_B")
    t = torch.randn(2, 3)

    with pytest.raises(ValueError, match=r"\(2, 3\).*Acc_V_B"):
        bind(t, B)
    with pytest.raises(ValueError, match=r"Acc_V_B.*\(2, 3\)|\(2, 3\).*Acc_V_B"):
        NamedTensor(t, B, B)


def test_metadata_properties_and_shape_independence() -> None:
    """Requirement: .axes is frozenset, .shape is dict[Axis, int] independent of physical order, .ndim/.dtype/.device are read-only."""
    B, L, E = Axes("Acc_M_B", "Acc_M_L", "Acc_M_E")
    x = bind(torch.randn(2, 5, 7, dtype=torch.float64), B, L, E)
    y = bind(torch.randn(7, 2, 5, dtype=torch.float32), E, B, L)

    assert isinstance(x.axes, frozenset)
    assert x.axes == frozenset({B, L, E})
    assert isinstance(x.shape, dict)
    assert x.shape == {B: 2, L: 5, E: 7}
    assert x.shape[E] == 7
    assert x.shape == y.shape
    assert x.ndim == 3
    assert x.dtype == torch.float64
    assert x.device == torch.device("cpu")
    assert repr(x) == "NamedTensor({Acc_M_B: 2, Acc_M_L: 5, Acc_M_E: 7}, dtype=torch.float64)"

    # Mutating returned shape dict must not corrupt internal state.
    s = x.shape
    s[B] = 999
    assert x.shape[B] == 2

    # Metadata properties must be read-only.
    for attr in ("axes", "shape", "ndim", "dtype", "device"):
        with pytest.raises(AttributeError):
            setattr(x, attr, None)


def test_scalar_interface_item_bool_repr() -> None:
    """Requirement: .item() and __bool__() delegate to underlying tensor; 0D repr displays scalar value and dtype."""
    B = Axis("Acc_S_B")
    s0 = bind(torch.tensor(2.5))
    assert s0.item() == 2.5
    assert bool(s0) is True
    assert bool(bind(torch.tensor(0.0))) is False
    assert repr(s0) == "NamedTensor(2.5, dtype=torch.float32)"

    # Single-element 1D tensor supports .item() and bool(), while repr shows axis-length mapping.
    s1 = bind(torch.tensor([4.0]), B)
    assert s1.item() == 4.0
    assert bool(s1) is True
    assert repr(s1) == "NamedTensor({Acc_S_B: 1}, dtype=torch.float32)"

    # Multi-element tensor raises RuntimeError on bool(), matching torch.Tensor.
    with pytest.raises(RuntimeError):
        bool(bind(torch.ones(2), B))
    # Zero-element tensor raises RuntimeError on bool().
    with pytest.raises(RuntimeError):
        bool(bind(torch.zeros(0), B))


def test_tensor_export_ordering_and_validation() -> None:
    """Requirement: .tensor(*axes) exports ordered torch.Tensor (variadic or Sequence[Axis]) and enforces bijection."""
    B, L, E, Extra = Axes("Acc_E_B", "Acc_E_L", "Acc_E_E", "Acc_E_Extra")
    raw = torch.randn(2, 3, 4)
    x = bind(raw, B, L, E)

    assert torch.equal(x.tensor(B, L, E), raw)
    assert torch.equal(x.tensor(E, B, L), raw.permute(2, 0, 1))
    assert torch.equal(x.tensor([L, E, B]), raw.permute(1, 2, 0))
    assert torch.equal(x.tensor((E, L, B)), raw.permute(2, 1, 0))
    assert torch.equal(x.tensor(Axes("Acc_E_L", "Acc_E_B", "Acc_E_E")), raw.permute(1, 0, 2))
    # Export is a view (zero-copy permute).
    assert x.tensor(E, B, L).data_ptr() == raw.data_ptr()

    # 0D export supports empty call and empty sequence.
    s = bind(torch.tensor(7.0))
    assert s.tensor().shape == ()
    assert s.tensor([]).shape == ()
    assert s.tensor(()).shape == ()

    # Validation errors on mismatch / duplicates.
    with pytest.raises(ValueError, match="Acc_E_E"):
        x.tensor(B, L)
    with pytest.raises(ValueError, match="Acc_E_Extra"):
        x.tensor(B, L, Extra)
    with pytest.raises(ValueError):
        x.tensor(B, B, L)
    with pytest.raises(ValueError):
        x.tensor(B, L, E, E)


# --- ax singleton & @with_axes decorator ---


def test_ax_singleton_dynamic_access_and_safety() -> None:
    """Requirement: ax.<ident> returns interned Axis(name), rejects dunder/invalid names, is not an Axis at runtime, and is immutable/serializable."""
    E_ns, C_in_ns, L_pred_ns = Axes("Acc_Ax_E Acc_Ax_C_in Acc_Ax_L_pred")
    assert ax.Acc_Ax_E is E_ns is Axis("Acc_Ax_E")
    assert ax.Acc_Ax_C_in is C_in_ns is Axis("Acc_Ax_C_in")
    assert ax.Acc_Ax_L_pred is L_pred_ns is Axis("Acc_Ax_L_pred")
    assert ax._acc_priv is Axis("_acc_priv")
    assert ax.ax is Axis("ax") and ax.ax is not ax

    assert not isinstance(ax, Axis)
    assert not isinstance(ax, Sequence)
    assert not isinstance(ax, Iterable)
    assert (ax == Axis("ax")) is False
    assert repr(ax) == "ax"
    assert not hasattr(ax, "__dict__")

    for bad_name in ("__len__", "__iter__", "__wrapped__", "__custom__", "__", "___", "1bad", "a-b", "a b", ""):
        assert not hasattr(ax, bad_name)
        with pytest.raises(AttributeError):
            getattr(ax, bad_name)

    with pytest.raises(AttributeError):
        ax.Acc_Ax_E = E_ns  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del ax.Acc_Ax_E  # type: ignore[misc]

    assert copy.copy(ax) is ax
    assert copy.deepcopy(ax) is ax
    assert pickle.loads(pickle.dumps(ax)) is ax


def test_with_axes_definition_time_binding_and_descriptors() -> None:
    """Requirement: @with_axes binds kw-only `is ax` defaults in-place, preserves other defaults, returns original object/descriptor, and supports methods/static/classmethod/wrappers."""
    B, E, H, D, Out = Axes("Acc_Wa_B Acc_Wa_E Acc_Wa_H Acc_Wa_D Acc_Wa_Out")

    def split_heads(
        x: NamedTensor,
        n_heads: int,
        *,
        Acc_Wa_E: Axis = ax,
        Acc_Wa_H: Axis = ax,
        Acc_Wa_D: Axis = ax,
        keep_axis: Axis = Out,
        scale: float = 0.5,
    ) -> tuple[NamedTensor, Axis, float]:
        return x[Acc_Wa_E: {Acc_Wa_H: n_heads, Acc_Wa_D: -1}], keep_axis, scale

    ret = with_axes(split_heads)
    assert ret is split_heads
    sig = inspect.signature(split_heads)
    assert sig.parameters["Acc_Wa_E"].default is E
    assert sig.parameters["Acc_Wa_H"].default is H
    assert sig.parameters["Acc_Wa_D"].default is D
    assert sig.parameters["keep_axis"].default is Out
    assert sig.parameters["scale"].default == 0.5

    x = bind(torch.randn(2, 12), B, E)
    res, kept, sc = split_heads(x, 3)
    assert res.shape == {B: 2, H: 3, D: 4}
    assert kept is Out and sc == 0.5
    # Explicit keyword override at call site still works.
    assert split_heads(x, 3, Acc_Wa_H=Out)[0].shape == {B: 2, Out: 3, D: 4}

    # Descriptor identity preserved for staticmethod and classmethod.
    def _raw_stat(t: NamedTensor, *, Acc_Wa_E: Axis = ax, Acc_Wa_Out: Axis = ax) -> NamedTensor:
        return t[Acc_Wa_E: Acc_Wa_Out]

    def _raw_cls(cls: type, t: NamedTensor, *, Acc_Wa_E: Axis = ax, Acc_Wa_Out: Axis = ax) -> tuple[type, NamedTensor]:
        return cls, t[Acc_Wa_E: Acc_Wa_Out]

    sm = staticmethod(_raw_stat)
    cm = classmethod(_raw_cls)
    assert with_axes(sm) is sm
    assert with_axes(cm) is cm

    def _passthrough(fn: object) -> object:
        @functools.wraps(fn)  # type: ignore[arg-type]
        def _inner(*args: object, **kwargs: object) -> object:
            return fn(*args, **kwargs)  # type: ignore[operator]

        return _inner

    class Ops:
        stat_direct = sm
        cls_direct = cm

        @with_axes
        def inst(self, t: NamedTensor, *, Acc_Wa_E: Axis = ax, Acc_Wa_Out: Axis = ax) -> NamedTensor:
            return t[Acc_Wa_E: Acc_Wa_Out]

        @staticmethod
        @with_axes
        def stat_inner(t: NamedTensor, *, Acc_Wa_E: Axis = ax, Acc_Wa_Out: Axis = ax) -> NamedTensor:
            return t[Acc_Wa_E: Acc_Wa_Out]

        @classmethod
        @with_axes
        def cls_inner(cls, t: NamedTensor, *, Acc_Wa_E: Axis = ax, Acc_Wa_Out: Axis = ax) -> tuple[type, NamedTensor]:
            return cls, t[Acc_Wa_E: Acc_Wa_Out]

        @with_axes
        @_passthrough
        def wrapped_inst(self, t: NamedTensor, *, Acc_Wa_E: Axis = ax, Acc_Wa_Out: Axis = ax) -> NamedTensor:
            return t[Acc_Wa_E: Acc_Wa_Out]

    ops = Ops()
    assert ops.inst(x).shape == {B: 2, Out: 12}
    assert Ops.stat_direct(x).shape == {B: 2, Out: 12}
    assert Ops.stat_inner(x).shape == {B: 2, Out: 12}
    assert Ops.cls_direct(x)[0] is Ops and Ops.cls_direct(x)[1].shape == {B: 2, Out: 12}
    assert Ops.cls_inner(x)[0] is Ops and Ops.cls_inner(x)[1].shape == {B: 2, Out: 12}
    assert ops.wrapped_inst(x).shape == {B: 2, Out: 12}  # type: ignore[operator]


def test_with_axes_validation_and_atomicity() -> None:
    """Requirement: @with_axes rejects positional/positional-only `ax` defaults with ValueError without mutating kwdefaults, and rejects non-functions with TypeError."""
    def bad_pos(x: NamedTensor, E: Axis = ax, *, H: Axis = ax) -> NamedTensor:
        return x

    with pytest.raises(ValueError):
        with_axes(bad_pos)
    # Atomicity: kwdefaults must remain untouched on validation failure.
    assert bad_pos.__kwdefaults__ is not None and bad_pos.__kwdefaults__["H"] is ax

    def bad_posonly(x: NamedTensor, E: Axis = ax, /) -> NamedTensor:
        return x

    with pytest.raises(ValueError):
        with_axes(bad_posonly)

    for bad_target in (123, ax, len, object()):
        with pytest.raises(TypeError):
            with_axes(bad_target)  # type: ignore[arg-type]


def test_forgotten_with_axes_ax_sentinel_fails_immediately() -> None:
    """Requirement: Omitting @with_axes and passing the `ax` sentinel into operators raises immediately."""
    B, E, Out = Axes("Acc_Fg_B Acc_Fg_E Acc_Fg_Out")
    raw = torch.randn(2, 4)
    x = bind(raw, B, E)

    def forgot(t: torch.Tensor, *, E: Axis = ax) -> NamedTensor:
        return bind(t, B, E)

    with pytest.raises(TypeError):
        forgot(raw)
    with pytest.raises(TypeError):
        NamedTensor(raw, [B, ax])
    with pytest.raises(TypeError):
        x.tensor(B, ax)
    with pytest.raises(TypeError):
        _ = ax[0]  # type: ignore[index]
    with pytest.raises(TypeError):
        _ = x[ax: Out]
    with pytest.raises(TypeError):
        _ = x[E: ax]
    with pytest.raises(TypeError):
        _ = x[E: {ax: 2, Out: -1}]
    with pytest.raises(TypeError):
        _ = ax & E
    with pytest.raises(TypeError):
        AxisPair(B, ax)
    with pytest.raises((TypeError, ValueError)):
        contract(x, x, over=ax)
    with pytest.raises((TypeError, ValueError)):
        cat(x, x, on=ax)
    with pytest.raises(TypeError):
        cat(x, x, on=E, to=ax)
    with pytest.raises(TypeError):
        stack(x, x, to=ax)
    with pytest.raises((TypeError, ValueError)):
        unbind(x, ax)
    with pytest.raises((TypeError, ValueError)):
        x.apply(F.softmax, on=ax)
    with pytest.raises(TypeError):
        x.apply(F.softmax, on=E, to=ax)
    with pytest.raises((TypeError, ValueError)):
        x.via(nn.Linear(4, 4), by=ax)
    with pytest.raises((TypeError, ValueError)):
        x.via(nn.Linear(4, 4), by=E, to=ax)
