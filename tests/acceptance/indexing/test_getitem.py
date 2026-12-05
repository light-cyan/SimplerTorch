"""Acceptance tests for per-axis subscripting TensorWithAxes.__getitem__.

Requirement reference: design/named-tensor-design.md
- Section: 按轴下标变换 `[]` (rename, slice, int index, slice+rename, order independence, error handling)
"""

import pytest
import torch

from simpler_torch import Axes, TensorWithAxes

B, L, S, H, D, K, L_pred = Axes("Idx_B", "Idx_L", "Idx_S", "Idx_H", "Idx_D", "Idx_K", "Idx_L_pred")


def _reference_slice(t: torch.Tensor, dim: int, s: slice) -> torch.Tensor:
    indices = list(range(t.shape[dim]))[s]
    return t.index_select(dim, torch.tensor(indices, dtype=torch.long))


def test_getitem_rename_zero_copy_and_symmetric_swap():
    """Requirement: old_ax: new_ax performs zero-copy rename; multiple renames and symmetric swaps work simultaneously."""
    raw = torch.randn(2, 3, 4, 5)
    attn = TensorWithAxes(raw, [B, H, L, S])

    renamed = attn[L:K]
    assert renamed.shape == {B: 2, H: 3, K: 4, S: 5}
    assert torch.equal(renamed.tensor(B, H, K, S), raw)
    assert renamed.tensor(B, H, K, S).data_ptr() == raw.data_ptr()

    swapped = attn[L:S, S:L]
    assert swapped.shape == {B: 2, H: 3, S: 4, L: 5}
    assert torch.equal(swapped.tensor(B, H, S, L), raw)
    assert swapped.tensor(B, H, S, L).data_ptr() == raw.data_ptr()

    # Self-rename is valid and preserves data.
    same = attn[L:L]
    assert same.shape == attn.shape
    assert torch.equal(same.tensor(B, H, L, S), raw)


def test_getitem_order_independence_and_combined_operations():
    """Requirement: Item order inside [] is irrelevant; rename, slice, int index, and slice+rename compose."""
    raw = torch.randn(4, 10, 8, 5)
    x = TensorWithAxes(raw, [B, L, S, D])

    out1 = x[B[1], L[8:2:-2]:K, S[::-1], D[-1]]
    out2 = x[D[-1], S[::-1], L[8:2:-2]:K, B[1]]
    assert out1.shape == out2.shape == {K: 3, S: 8}
    assert torch.equal(out1.tensor(K, S), out2.tensor(K, S))

    expected = _reference_slice(_reference_slice(raw[1, :, :, -1], 0, slice(8, 2, -2)), 1, slice(None, None, -1))
    assert torch.equal(out1.tensor(K, S), expected)

    # Eliminating axis L via integer index allows simultaneously renaming S to L without collision.
    rebound = x[L[0], S:L]
    assert rebound.shape == {B: 4, L: 8, D: 5}
    assert torch.equal(rebound.tensor(B, L, D), raw[:, 0, :, :])


def test_getitem_int_index_reduces_1d_to_scalar():
    """Requirement: Single-point integer indexing eliminates the axis, including reducing 1D to 0D."""
    raw = torch.tensor([10.0, 20.0, 30.0])
    x = TensorWithAxes(raw, [B])
    elem = x[B[-1]]
    assert elem.ndim == 0
    assert elem.axes == frozenset()
    assert elem.item() == 30.0


@pytest.mark.parametrize("n", [0, 1, 2, 7, 8])
def test_getitem_negative_step_exhaustive_matrix(n):
    """Requirement: Arbitrary negative-step slices match Python slice semantics, including empty and 0-length dimensions."""
    raw = torch.arange(2 * n * 3, dtype=torch.float32).reshape(2, n, 3)
    x = TensorWithAxes(raw, [B, S, D])

    bounds = [None, -n - 2, -2, -1, 0, 1, 2, n - 1, n, n + 2]
    steps = [-1, -2, -3, -5]
    for start in bounds:
        for stop in bounds:
            for step in steps:
                s = slice(start, stop, step)
                out = x[S[s]]
                expected = _reference_slice(raw, 1, s)
                assert out.shape == {B: 2, S: expected.shape[1], D: 3}
                assert torch.equal(out.tensor(B, S, D), expected)


def test_getitem_slice_with_rename():
    """Requirement: ax[s]: new_ax slices and renames atomically, for both positive and negative steps."""
    raw = torch.randn(3, 9, 4)
    x = TensorWithAxes(raw, [B, L, D])

    pos = x[L[:-1]:L_pred]
    assert pos.shape == {B: 3, L_pred: 8, D: 4}
    assert torch.equal(pos.tensor(B, L_pred, D), raw[:, :-1])

    neg = x[L[7:1:-2]:L_pred]
    assert neg.shape == {B: 3, L_pred: 3, D: 4}
    assert torch.equal(neg.tensor(B, L_pred, D), _reference_slice(raw, 1, slice(7, 1, -2)))

    empty = x[L[1:5:-1]:L_pred]
    assert empty.shape == {B: 3, L_pred: 0, D: 4}


def test_getitem_standard_validation_errors():
    """Requirement: Reject int-index rename, duplicate source axis, name collision, missing axis, and bool/non-int index."""
    x = TensorWithAxes(torch.randn(3, 6, 4), [B, L, D])

    with pytest.raises(ValueError):
        x[L[0]:L_pred]
    with pytest.raises(ValueError):
        x[L[:2], L[2:]]
    with pytest.raises(ValueError):
        x[L:B]
    with pytest.raises(ValueError):
        x[S[:2]]
    with pytest.raises(ValueError):
        x[L[0:5:0]]
    with pytest.raises(TypeError):
        x[B[True]]
    with pytest.raises(TypeError):
        x[B[False]]
    with pytest.raises(TypeError):
        x[B[1.5]]
    with pytest.raises(TypeError):
        x[B[[0, 1]]]
    with pytest.raises(TypeError):
        x[L:"not_an_axis"]


def test_getitem_rejects_slice_step_in_rename():
    """Requirement: Rename syntax is old_ax: new_ax or ax[s]: new_ax; 3-part slice step must not be silently ignored."""
    x = TensorWithAxes(torch.randn(2, 6, 4), [B, L, D])
    with pytest.raises((ValueError, TypeError)):
        x[L:K:2]
    with pytest.raises((ValueError, TypeError)):
        x[L[:3]:L_pred:2]


def test_getitem_rejects_missing_rename_target():
    """Requirement: Rename syntax requires a target Axis; omitting stop (x[L:] or x[L[:3]:]) must not silently succeed."""
    x = TensorWithAxes(torch.randn(2, 6, 4), [B, L, D])
    with pytest.raises((ValueError, TypeError)):
        x[L:]
    with pytest.raises((ValueError, TypeError)):
        x[L[:3]:]


def test_getitem_rejects_invalid_item_types_with_type_error():
    """Requirement: Passing bare Axis, int, or empty subscript should raise TypeError/ValueError, not AttributeError."""
    x = TensorWithAxes(torch.randn(2, 6, 4), [B, L, D])
    with pytest.raises(TypeError):
        x[L]
    with pytest.raises(TypeError):
        x[0]
    with pytest.raises((ValueError, TypeError)):
        x[()]
