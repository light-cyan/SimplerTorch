import pytest
import torch

from simpler_torch import Axes, Axis, AxisIndex, TensorWithAxes


def _declare_b():
    return Axis("B")


def _expected_slice(t, dim, s):
    return t.index_select(dim, torch.tensor(list(range(t.shape[dim]))[s], dtype=torch.long))


def test_axis_interning_across_scopes():
    B, L = Axes("B", "L")
    assert _declare_b() is B
    assert Axis("L") is L
    assert Axes("B").B is B
    assert B is not L


def test_axis_index_descriptor():
    L = Axis("L")
    idx = L[:10]
    assert isinstance(idx, AxisIndex)
    assert idx.axis is L
    assert idx.index == slice(None, 10)
    assert L[-1].index == -1


def test_axes_attributes_and_unpacking():
    Ax = Axes("B", "L", "E")
    B, L, E = Ax
    assert (Ax.B, Ax.L, Ax.E) == (B, L, E)
    assert B.name == "B"
    assert list(Ax) == [Axis("B"), Axis("L"), Axis("E")]


def test_axes_duplicate_names():
    with pytest.raises(ValueError):
        Axes("B", "L", "B")


def test_construction_validation():
    B, L, E = Axes("B", "L", "E")
    with pytest.raises(ValueError, match=r"\(2, 3\).*B"):
        TensorWithAxes(torch.randn(2, 3), [B])
    with pytest.raises(ValueError, match="B"):
        TensorWithAxes(torch.randn(2, 3), [B, B])
    with pytest.raises(TypeError):
        TensorWithAxes(torch.randn(2, 3), {B, L})
    with pytest.raises(TypeError):
        TensorWithAxes(torch.randn(2, 3), [B, "L"])
    assert TensorWithAxes(torch.randn(2, 3, 4), Axes("B", "L", "E")).axes == {B, L, E}
    assert TensorWithAxes(torch.randn(2, 3), (B, L)).axes == {B, L}
    assert TensorWithAxes(torch.tensor(1.5), []).ndim == 0


def test_metadata_properties():
    B, L, E = Axes("B", "L", "E")
    x = TensorWithAxes(torch.randn(8, 16, 4, dtype=torch.float64), [B, L, E])
    assert x.axes == frozenset({B, L, E})
    assert x.shape == {B: 8, L: 16, E: 4}
    assert x.shape[E] == 4
    assert x.shape == TensorWithAxes(torch.randn(4, 8, 16), [E, B, L]).shape
    assert x.ndim == 3
    assert x.dtype == torch.float64
    assert x.device == torch.device("cpu")
    assert repr(x) == "TensorWithAxes({B: 8, L: 16, E: 4}, dtype=torch.float64)"


def test_scalar_item_bool_repr():
    s = TensorWithAxes(torch.tensor(2.5), [])
    assert s.item() == 2.5
    assert bool(s)
    assert not TensorWithAxes(torch.tensor(0.0), [])
    assert repr(s) == "TensorWithAxes(2.5, dtype=torch.float32)"
    assert s.tensor().shape == ()
    B = Axis("B")
    with pytest.raises(RuntimeError):
        bool(TensorWithAxes(torch.ones(3), [B]))


def test_tensor_export_order():
    B, L, E = Axes("B", "L", "E")
    raw = torch.randn(2, 3, 4)
    x = TensorWithAxes(raw, [B, L, E])
    assert torch.equal(x.tensor(B, L, E), raw)
    assert torch.equal(x.tensor(E, B, L), raw.permute(2, 0, 1))
    assert torch.equal(x.tensor([L, E, B]), raw.permute(1, 2, 0))
    assert torch.equal(x.tensor((B, E, L)), raw.permute(0, 2, 1))
    assert torch.equal(x.tensor(Axes("B", "L", "E")), raw)


def test_tensor_export_validation():
    B, L, E, D = Axes("B", "L", "E", "D")
    x = TensorWithAxes(torch.randn(2, 3, 4), [B, L, E])
    with pytest.raises(ValueError, match="E"):
        x.tensor(B, L)
    with pytest.raises(ValueError, match="D"):
        x.tensor(B, L, D)
    with pytest.raises(ValueError):
        x.tensor(B, B, L)
    with pytest.raises(TypeError):
        x.tensor({B, L, E})


def test_getitem_rename():
    B, L, S, H, D, In, Out = Axes("B", "L", "S", "H", "D", "In", "Out")
    raw = torch.randn(8, 16, 4, 6)
    x = TensorWithAxes(raw, [B, L, H, D])
    x_kv = x[L:S]
    assert x_kv.shape == {B: 8, S: 16, H: 4, D: 6}
    assert torch.equal(x_kv.tensor(B, S, H, D), raw)
    w = TensorWithAxes(torch.randn(5, 7), [In, Out])
    assert w[In:D, Out:H].shape == {D: 5, H: 7}


def test_getitem_symmetric_swap():
    B, H, L, S = Axes("B", "H", "L", "S")
    raw = torch.randn(2, 3, 4, 5)
    attn = TensorWithAxes(raw, [B, H, L, S])
    swapped = attn[L:S, S:L]
    assert swapped.shape == {B: 2, H: 3, S: 4, L: 5}
    assert torch.equal(swapped.tensor(B, H, S, L), raw)


def test_getitem_positive_slices_and_int_index():
    B, L, H, D = Axes("B", "L", "H", "D")
    raw = torch.randn(8, 16, 4, 6)
    x = TensorWithAxes(raw, [B, L, H, D])
    sub = x[L[:10], B[0]]
    assert sub.shape == {L: 10, H: 4, D: 6}
    assert torch.equal(sub.tensor(L, H, D), raw[0, :10])
    assert torch.equal(x[B[0], L[:10]].tensor(L, H, D), sub.tensor(L, H, D))
    assert torch.equal(x[L[-1]].tensor(B, H, D), raw[:, -1])
    assert torch.equal(x[L[1:12:3]].tensor(B, L, H, D), raw[:, 1:12:3])


@pytest.mark.parametrize(
    "s",
    [slice(None, None, -1), slice(8, 2, -2), slice(None, 3, -1), slice(-2, None, -3), slice(2, 8, -1), slice(100, -100, -4)],
)
def test_getitem_negative_step(s):
    B, S, D = Axes("B", "S", "D")
    raw = torch.randn(3, 16, 5)
    x = TensorWithAxes(raw, [B, S, D])
    out = x[S[s]]
    expected = _expected_slice(raw, 1, s)
    assert out.shape == {B: 3, S: expected.shape[1], D: 5}
    assert torch.equal(out.tensor(B, S, D), expected)


def test_getitem_multiple_negative_steps():
    B, S, D = Axes("B", "S", "D")
    raw = torch.randn(4, 16, 5)
    out = TensorWithAxes(raw, [B, S, D])[S[::-2], B[0], D[3:0:-1]]
    expected = _expected_slice(_expected_slice(raw[0], 0, slice(None, None, -2)), 1, slice(3, 0, -1))
    assert torch.equal(out.tensor(S, D), expected)


def test_getitem_slice_with_rename():
    B, L, H, L_pred = Axes("B", "L", "H", "L_pred")
    raw = torch.randn(8, 16, 4)
    x = TensorWithAxes(raw, [B, L, H])
    shifted = x[L[:-1]:L_pred]
    assert shifted.shape == {B: 8, L_pred: 15, H: 4}
    assert torch.equal(shifted.tensor(B, L_pred, H), raw[:, :-1])
    rev = x[L[::-1]:L_pred]
    assert torch.equal(rev.tensor(B, L_pred, H), raw.flip(1))


def test_getitem_errors():
    B, L, H, L_pred = Axes("B", "L", "H", "L_pred")
    x = TensorWithAxes(torch.randn(8, 16, 4), [B, L, H])
    with pytest.raises(ValueError):
        x[L[0]:L_pred]
    with pytest.raises(ValueError):
        x[L[:2], L[3:]]
    with pytest.raises(ValueError):
        x[L:B]
    with pytest.raises(TypeError):
        x[B[True]]
