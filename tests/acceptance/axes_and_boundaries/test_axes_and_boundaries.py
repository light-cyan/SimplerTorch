"""Acceptance tests for Axis, AxisIndex, Axes, TensorWithAxes boundaries, and public API.

Requirement reference: design/named-tensor-design.md
- Section: 维度对象与命名空间 (Axis, AxisIndex, Axes)
- Section: 带轴张量与进出边界 (Construction, metadata, scalar interface, .tensor(*axes))
"""

import pytest
import torch

import simpler_torch
from simpler_torch import Axes, Axis, AxisIndex, TensorWithAxes


def _make_axis_in_other_scope(name: str) -> Axis:
    return Axis(name)


def test_public_exports():
    """Verify top-level public API symbols exported by simpler_torch."""
    expected = {"Axis", "Axes", "AxisIndex", "TensorWithAxes", "contract", "cat", "stack", "unbind", "where"}
    assert set(simpler_torch.__all__) == expected
    for name in expected:
        assert hasattr(simpler_torch, name)


def test_axis_interning_and_identity_equality():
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


def test_axis_non_string_name_rejected():
    """Requirement: Axis(name: str) accepts string axis names and rejects non-string names."""
    with pytest.raises(TypeError):
        Axis(12345)


def test_axis_index_descriptor():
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


def test_axes_namespace_attributes_unpacking_and_uniqueness():
    """Requirement: Axes(*names) exposes Axis attributes, supports ordered unpacking, and rejects duplicates."""
    ns = Axes("Acc_N1", "Acc_N2", "Acc_N3")
    a, b, c = ns
    assert a is ns.Acc_N1 is Axis("Acc_N1")
    assert b is ns.Acc_N2 is Axis("Acc_N2")
    assert c is ns.Acc_N3 is Axis("Acc_N3")
    assert list(Axes()) == []
    assert list(Axes("Acc_Single")) == [Axis("Acc_Single")]
    with pytest.raises(ValueError):
        Axes("Acc_Dup", "Acc_Other", "Acc_Dup")


def test_construction_valid_containers_and_zero_dim():
    """Requirement: TensorWithAxes accepts list, tuple, or Axes; 0D tensor binds to empty sequence."""
    B, L, E = Axes("Acc_C_B", "Acc_C_L", "Acc_C_E")
    t = torch.randn(2, 3, 4)
    assert TensorWithAxes(t, [B, L, E]).axes == frozenset({B, L, E})
    assert TensorWithAxes(t, (B, L, E)).axes == frozenset({B, L, E})
    assert TensorWithAxes(t, Axes("Acc_C_B", "Acc_C_L", "Acc_C_E")).axes == frozenset({B, L, E})

    scalar = TensorWithAxes(torch.tensor(3.25), [])
    assert scalar.ndim == 0
    assert scalar.axes == frozenset()
    assert scalar.shape == {}
    assert TensorWithAxes(torch.tensor(3.25), ()).ndim == 0
    assert TensorWithAxes(torch.tensor(3.25), Axes()).ndim == 0


def test_construction_validation_errors():
    """Requirement: Construction validates container type, element type, ndim match, and axis uniqueness."""
    B, L = Axes("Acc_V_B", "Acc_V_L")
    t = torch.randn(2, 3)

    with pytest.raises(ValueError, match=r"\(2, 3\).*Acc_V_B"):
        TensorWithAxes(t, [B])
    with pytest.raises(ValueError, match=r"Acc_V_B.*\(2, 3\)|\(2, 3\).*Acc_V_B"):
        TensorWithAxes(t, [B, B])
    with pytest.raises(TypeError):
        TensorWithAxes(t, {B, L})
    with pytest.raises(TypeError):
        TensorWithAxes(t, (a for a in (B, L)))
    with pytest.raises(TypeError):
        TensorWithAxes(t, [B, "Acc_V_L"])


def test_metadata_properties_and_shape_independence():
    """Requirement: .axes is frozenset, .shape is dict[Axis, int] independent of physical order, .ndim/.dtype/.device are read-only."""
    B, L, E = Axes("Acc_M_B", "Acc_M_L", "Acc_M_E")
    x = TensorWithAxes(torch.randn(2, 5, 7, dtype=torch.float64), [B, L, E])
    y = TensorWithAxes(torch.randn(7, 2, 5, dtype=torch.float32), [E, B, L])

    assert isinstance(x.axes, frozenset)
    assert x.axes == frozenset({B, L, E})
    assert isinstance(x.shape, dict)
    assert x.shape == {B: 2, L: 5, E: 7}
    assert x.shape[E] == 7
    assert x.shape == y.shape
    assert x.ndim == 3
    assert x.dtype == torch.float64
    assert x.device == torch.device("cpu")
    assert repr(x) == "TensorWithAxes({Acc_M_B: 2, Acc_M_L: 5, Acc_M_E: 7}, dtype=torch.float64)"

    # Mutating returned shape dict must not corrupt internal state.
    s = x.shape
    s[B] = 999
    assert x.shape[B] == 2

    # Metadata properties must be read-only.
    for attr in ("axes", "shape", "ndim", "dtype", "device"):
        with pytest.raises(AttributeError):
            setattr(x, attr, None)


def test_scalar_interface_item_bool_repr():
    """Requirement: .item() and __bool__() delegate to underlying tensor; 0D repr displays scalar value and dtype."""
    B = Axis("Acc_S_B")
    s0 = TensorWithAxes(torch.tensor(2.5), [])
    assert s0.item() == 2.5
    assert bool(s0) is True
    assert bool(TensorWithAxes(torch.tensor(0.0), [])) is False
    assert repr(s0) == "TensorWithAxes(2.5, dtype=torch.float32)"

    # Single-element 1D tensor supports .item() and bool(), while repr shows axis-length mapping.
    s1 = TensorWithAxes(torch.tensor([4.0]), [B])
    assert s1.item() == 4.0
    assert bool(s1) is True
    assert repr(s1) == "TensorWithAxes({Acc_S_B: 1}, dtype=torch.float32)"

    # Multi-element tensor raises RuntimeError on bool(), matching torch.Tensor.
    with pytest.raises(RuntimeError):
        bool(TensorWithAxes(torch.ones(2), [B]))
    # Zero-element tensor raises RuntimeError on bool().
    with pytest.raises(RuntimeError):
        bool(TensorWithAxes(torch.zeros(0), [B]))


def test_tensor_export_ordering_and_validation():
    """Requirement: .tensor(*axes) exports ordered torch.Tensor (variadic or list/tuple/Axes) and enforces bijection."""
    B, L, E, Extra = Axes("Acc_E_B", "Acc_E_L", "Acc_E_E", "Acc_E_Extra")
    raw = torch.randn(2, 3, 4)
    x = TensorWithAxes(raw, [B, L, E])

    assert torch.equal(x.tensor(B, L, E), raw)
    assert torch.equal(x.tensor(E, B, L), raw.permute(2, 0, 1))
    assert torch.equal(x.tensor([L, E, B]), raw.permute(1, 2, 0))
    assert torch.equal(x.tensor((E, L, B)), raw.permute(2, 1, 0))
    assert torch.equal(x.tensor(Axes("Acc_E_L", "Acc_E_B", "Acc_E_E")), raw.permute(1, 0, 2))
    # Export is a view (zero-copy permute).
    assert x.tensor(E, B, L).data_ptr() == raw.data_ptr()

    # 0D export supports empty call and empty sequence.
    s = TensorWithAxes(torch.tensor(7.0), [])
    assert s.tensor().shape == ()
    assert s.tensor([]).shape == ()
    assert s.tensor(()).shape == ()
    assert s.tensor(Axes()).shape == ()

    # Validation errors on mismatch / duplicates / invalid container or elements.
    with pytest.raises(ValueError, match="Acc_E_E"):
        x.tensor(B, L)
    with pytest.raises(ValueError, match="Acc_E_Extra"):
        x.tensor(B, L, Extra)
    with pytest.raises(ValueError):
        x.tensor(B, B, L)
    with pytest.raises(ValueError):
        x.tensor(B, L, E, E)
    with pytest.raises(TypeError):
        x.tensor({B, L, E})
    with pytest.raises(TypeError):
        x.tensor("Acc_E_B")
    with pytest.raises(TypeError):
        x.tensor((B, L), E)
