"""Acceptance tests for Axis, AxisIndex, AxisPair, skip, Axes, ax, NamedTensor boundaries, and public API.

Requirement reference: design/named-tensor-design.md
- Section: 维度对象与命名空间 (Axis, AxisIndex, AxisPair & skip, Axes, ax)
- Section: 带轴张量与进出边界 (bind & NamedTensor construction, metadata, scalar interface, .tensor(*axes))
"""

import pickle
from collections.abc import Iterable, Sequence

import pytest
import torch

import simpler_torch
from simpler_torch import Axes, Axis, AxisIndex, AxisPair, NamedTensor, ax, bind, skip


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


def test_ax_singleton_interning_immutability_and_usage() -> None:
    """Requirement: ax returns globally interned Axis for valid identifiers, rejects dunder/invalid names, is immutable, and works in expressions and default args."""
    B, L, E, C_in = Axes("Acc_Ax_B Acc_Ax_L Acc_Ax_E Acc_Ax_C_in")
    assert ax.Acc_Ax_B is B is Axis("Acc_Ax_B")
    assert ax.Acc_Ax_L is L is Axis("Acc_Ax_L")
    assert ax.Acc_Ax_E is E is Axis("Acc_Ax_E")
    assert ax.Acc_Ax_C_in is C_in is Axis("Acc_Ax_C_in")
    assert repr(ax) == "ax"
    assert pickle.loads(pickle.dumps(ax)) is ax

    # Dunder and non-identifier attributes must raise AttributeError.
    with pytest.raises(AttributeError):
        _ = ax.__not_a_real_dunder__
    with pytest.raises(AttributeError):
        getattr(ax, "__custom__")
    with pytest.raises(AttributeError):
        getattr(ax, "1invalid")
    with pytest.raises(AttributeError):
        getattr(ax, "a b")

    # Immutability.
    with pytest.raises(AttributeError):
        ax.Acc_Ax_B = B
    with pytest.raises(AttributeError):
        del ax.Acc_Ax_B

    # Direct usage in tensor expressions (design doc example) and native function default arguments.
    def split_heads(
        raw: torch.Tensor,
        *,
        b_ax: Axis = ax.Acc_Ax_B,
        l_ax: Axis = ax.Acc_Ax_L,
        e_ax: Axis = ax.Acc_Ax_E,
    ) -> NamedTensor:
        x = bind(raw, b_ax, l_ax, e_ax)
        return x[e_ax: {ax.Acc_Ax_H: 4, ax.Acc_Ax_D: -1}]

    raw = torch.randn(2, 5, 12)
    heads = split_heads(raw)
    assert heads.shape == {B: 2, L: 5, ax.Acc_Ax_H: 4, ax.Acc_Ax_D: 3}
    assert torch.equal(heads.tensor(B, L, ax.Acc_Ax_H, ax.Acc_Ax_D), raw.reshape(2, 5, 4, 3))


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
