"""Acceptance tests for per-axis subscripting NamedTensor.__getitem__.

Requirement reference: design/named-tensor-design.md
- Section: 按轴下标变换 `[]` (slice, int index, unified `src: dst` structural mapping: rename, slice+rename, split, merge, local merge-split, 0-length axes, order independence, error handling)
"""

from collections import OrderedDict
from types import MappingProxyType

import pytest
import torch

from simpler_torch import Axes, bind

B, L, S, H, D, E, G, D_out, K, M, L_pred = Axes(
    "Idx_B Idx_L Idx_S Idx_H Idx_D Idx_E Idx_G Idx_D_out Idx_K Idx_M Idx_L_pred"
)


def _reference_slice(t: torch.Tensor, dim: int, s: slice) -> torch.Tensor:
    indices = list(range(t.shape[dim]))[s]
    return t.index_select(dim, torch.tensor(indices, dtype=torch.long))


def test_getitem_rename_zero_copy_and_symmetric_swap() -> None:
    """Requirement: old_ax: new_ax performs zero-copy rename; multiple renames and symmetric swaps work simultaneously."""
    raw = torch.randn(2, 3, 4, 5)
    attn = bind(raw, B, H, L, S)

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


def test_getitem_order_independence_and_combined_operations() -> None:
    """Requirement: Item order inside [] is irrelevant; rename, slice, int index, and slice+rename compose."""
    raw = torch.randn(4, 10, 8, 5)
    x = bind(raw, B, L, S, D)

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


def test_getitem_int_index_reduces_1d_to_scalar() -> None:
    """Requirement: Single-point integer indexing eliminates the axis, including reducing 1D to 0D."""
    raw = torch.tensor([10.0, 20.0, 30.0])
    x = bind(raw, B)
    elem = x[B[-1]]
    assert elem.ndim == 0
    assert elem.axes == frozenset()
    assert elem.item() == 30.0


@pytest.mark.parametrize("n", [0, 1, 2, 7, 8])
def test_getitem_negative_step_exhaustive_matrix(n: int) -> None:
    """Requirement: Arbitrary negative-step slices match Python slice semantics, including empty and 0-length dimensions."""
    raw = torch.arange(2 * n * 3, dtype=torch.float32).reshape(2, n, 3)
    x = bind(raw, B, S, D)

    bounds: list[int | None] = [None, -n - 2, -2, -1, 0, 1, 2, n - 1, n, n + 2]
    steps = [-1, -2, -3, -5]
    for start in bounds:
        for stop in bounds:
            for step in steps:
                s = slice(start, stop, step)
                out = x[S[s]]
                expected = _reference_slice(raw, 1, s)
                assert out.shape == {B: 2, S: expected.shape[1], D: 3}
                assert torch.equal(out.tensor(B, S, D), expected)


def test_getitem_slice_with_rename() -> None:
    """Requirement: ax[s]: new_ax slices and renames atomically, for both positive and negative steps."""
    raw = torch.randn(3, 9, 4)
    x = bind(raw, B, L, D)

    pos = x[L[:-1]:L_pred]
    assert pos.shape == {B: 3, L_pred: 8, D: 4}
    assert torch.equal(pos.tensor(B, L_pred, D), raw[:, :-1])

    neg = x[L[7:1:-2]:L_pred]
    assert neg.shape == {B: 3, L_pred: 3, D: 4}
    assert torch.equal(neg.tensor(B, L_pred, D), _reference_slice(raw, 1, slice(7, 1, -2)))

    empty = x[L[1:5:-1]:L_pred]
    assert empty.shape == {B: 3, L_pred: 0, D: 4}


def test_getitem_standard_validation_errors() -> None:
    """Requirement: Reject int-index rename, duplicate source axis, name collision, missing axis, and bool index."""
    x = bind(torch.randn(3, 6, 4), B, L, D)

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


def test_getitem_rejects_slice_step_in_rename() -> None:
    """Requirement: Rename syntax is old_ax: new_ax or ax[s]: new_ax; 3-part slice step must not be silently ignored."""
    x = bind(torch.randn(2, 6, 4), B, L, D)
    with pytest.raises(ValueError):
        x[L:K:2]
    with pytest.raises(ValueError):
        x[L[:3]:L_pred:2]


def test_getitem_rejects_missing_rename_target() -> None:
    """Requirement: Structural mapping requires both source and target around ':'; omitting either raises ValueError."""
    x = bind(torch.randn(2, 6, 4), B, L, D)
    with pytest.raises(ValueError):
        x[L:]
    with pytest.raises(ValueError):
        x[L[:3]:]
    with pytest.raises(ValueError):
        x[:K]
    with pytest.raises(ValueError):
        x[:]


def test_getitem_single_axis_split_and_slice_split() -> None:
    """Requirement: ax: {H: 4, D: -1} and ax[s]: {H: 4, D: -1} split in mapping key order, supporting any Mapping and zero-copy 1-key mapping."""
    raw = torch.randn(2, 3, 20)
    x = bind(raw, B, L, E)

    # Split follows mapping key insertion order.
    s1 = x[E: {H: 4, D: -1}]
    assert s1.shape == {B: 2, L: 3, H: 4, D: 5}
    assert torch.equal(s1.tensor(B, L, H, D), raw.reshape(2, 3, 4, 5))

    s2 = x[E: {D: 5, H: 4}]
    assert s2.shape == {B: 2, L: 3, D: 5, H: 4}
    assert torch.equal(s2.tensor(B, L, D, H), raw.reshape(2, 3, 5, 4))

    # Reusing source axis name in target mapping is valid.
    reused = x[E: {E: 4, K: -1}]
    assert reused.shape == {B: 2, L: 3, E: 4, K: 5}
    assert torch.equal(reused.tensor(B, L, E, K), raw.reshape(2, 3, 4, 5))

    # Non-dict Mapping implementations (OrderedDict, MappingProxyType) are accepted.
    od_split = x[E: OrderedDict([(H, 4), (D, -1)])]
    mp_split = x[E: MappingProxyType({H: 4, D: 5})]
    assert torch.equal(od_split.tensor(B, L, H, D), raw.reshape(2, 3, 4, 5))
    assert torch.equal(mp_split.tensor(B, L, H, D), raw.reshape(2, 3, 4, 5))

    # Single-key mapping degenerates to zero-copy rename.
    one_exact = x[E: {K: 20}]
    one_infer = x[E: {K: -1}]
    assert one_exact.shape == one_infer.shape == {B: 2, L: 3, K: 20}
    assert one_exact.tensor(B, L, K).data_ptr() == raw.data_ptr()
    assert one_infer.tensor(B, L, K).data_ptr() == raw.data_ptr()

    # Slice + split for both positive and negative steps.
    pos = x[E[4:16]: {H: 3, D: -1}]
    assert pos.shape == {B: 2, L: 3, H: 3, D: 4}
    assert torch.equal(pos.tensor(B, L, H, D), raw[:, :, 4:16].reshape(2, 3, 3, 4))

    neg = x[E[::-2]: {H: 2, D: -1}]
    assert neg.shape == {B: 2, L: 3, H: 2, D: 5}
    assert torch.equal(neg.tensor(B, L, H, D), _reference_slice(raw, 2, slice(None, None, -2)).reshape(2, 3, 2, 5))


def test_getitem_multi_axis_merge_and_slice_merge() -> None:
    """Requirement: (H, D): E merges in src sequence order (tuple/list/Axes), supports sliced sources, name reuse, and 1-element zero-copy rename."""
    raw = torch.randn(2, 4, 3, 5)
    x = bind(raw, B, H, L, D)

    m_hd = x[(H, D): E]
    m_dh = x[(D, H): E]
    m_list = x[[H, D]: E]
    m_axes = x[Axes("Idx_D Idx_H"): E]
    assert m_hd.shape == m_dh.shape == m_list.shape == m_axes.shape == {B: 2, L: 3, E: 20}
    assert torch.equal(m_hd.tensor(B, L, E), raw.permute(0, 2, 1, 3).reshape(2, 3, 20))
    assert torch.equal(m_list.tensor(B, L, E), m_hd.tensor(B, L, E))
    assert torch.equal(m_dh.tensor(B, L, E), raw.permute(0, 2, 3, 1).reshape(2, 3, 20))
    assert torch.equal(m_axes.tensor(B, L, E), m_dh.tensor(B, L, E))

    # Reusing one of merged axes as target is valid.
    reused = x[(H, D): H]
    assert reused.shape == {B: 2, L: 3, H: 20}
    assert torch.equal(reused.tensor(B, L, H), raw.permute(0, 2, 1, 3).reshape(2, 3, 20))

    # Single-element sequence degenerates to zero-copy rename.
    deg_t = x[(H,): K]
    deg_l = x[[H]: K]
    assert deg_t.shape == deg_l.shape == {B: 2, K: 4, L: 3, D: 5}
    assert deg_t.tensor(B, K, L, D).data_ptr() == raw.data_ptr()
    assert deg_l.tensor(B, K, L, D).data_ptr() == raw.data_ptr()

    # Sliced sources in multi-axis merge.
    sliced = x[(H[1:3], D[::-1]): E]
    assert sliced.shape == {B: 2, L: 3, E: 10}
    assert torch.equal(sliced.tensor(B, L, E), raw[:, 1:3, :, :].flip(3).permute(0, 2, 1, 3).reshape(2, 3, 10))


def test_getitem_local_merge_split_and_multi_block_order_independence() -> None:
    """Requirement: (H, D): {G: 2, D_out: -1} merges then splits locally; multiple subscript items are order-independent and allow cross-block axis swaps."""
    raw = torch.randn(2, 4, 3, 6)
    x = bind(raw, B, H, L, D)

    ms1 = x[(H, D): {G: 2, D_out: -1}]
    ms2 = x[(D, H): {G: 2, D_out: -1}]
    assert ms1.shape == ms2.shape == {B: 2, L: 3, G: 2, D_out: 12}
    assert torch.equal(ms1.tensor(B, L, G, D_out), raw.permute(0, 2, 1, 3).reshape(2, 3, 2, 12))
    assert torch.equal(ms2.tensor(B, L, G, D_out), raw.permute(0, 2, 3, 1).reshape(2, 3, 2, 12))

    # Order independence across int index, slice+rename, and sliced merge-split.
    a = x[B[1], L[::-1]: S, (D[::-1], H[:2]): {G: 2, D_out: -1}]
    b = x[(D[::-1], H[:2]): {G: 2, D_out: -1}, L[::-1]: S, B[1]]
    assert a.shape == b.shape == {S: 3, G: 2, D_out: 6}
    assert torch.equal(a.tensor(S, G, D_out), b.tensor(S, G, D_out))
    expected = raw[1, :2, :, :].flip(1).flip(2).permute(1, 2, 0).reshape(3, 2, 6)
    assert torch.equal(a.tensor(S, G, D_out), expected)

    # Cross-block name reuse / swap: eliminating or renaming B frees B for another block.
    swapped_merge = x[B: K, (H, D): B]
    assert swapped_merge.shape == {K: 2, L: 3, B: 24}
    assert torch.equal(swapped_merge.tensor(K, L, B), raw.permute(0, 2, 1, 3).reshape(2, 3, 24))

    elim_merge = x[B[0], (H, D): B]
    assert elim_merge.shape == {L: 3, B: 24}
    assert torch.equal(elim_merge.tensor(L, B), raw[0].permute(1, 0, 2).reshape(3, 24))

    # Swapping names inside a merge-split block.
    in_block_swap = x[(H, D): {D: 2, H: -1}]
    assert in_block_swap.shape == {B: 2, L: 3, D: 2, H: 12}
    assert torch.equal(in_block_swap.tensor(B, L, D, H), raw.permute(0, 2, 1, 3).reshape(2, 3, 2, 12))


def test_getitem_structural_mapping_zero_length_axes() -> None:
    """Requirement: Structural mapping supports 0-length axes in merge, split, merge-split, and free dims; ambiguous 0//-1 fails."""
    z_hd = bind(torch.empty(2, 0, 5), B, H, D)
    assert z_hd[(H, D): E].shape == {B: 2, E: 0}
    assert z_hd[(H, D): {G: 4, D_out: -1}].shape == {B: 2, G: 4, D_out: 0}

    z_e = bind(torch.empty(2, 0), B, E)
    assert z_e[E: {H: 4, D: -1}].shape == {B: 2, H: 4, D: 0}
    assert z_e[E: {H: 4, D: 0}].shape == {B: 2, H: 4, D: 0}
    assert z_e[E: {H: 0, D: 0}].shape == {B: 2, H: 0, D: 0}
    assert z_e[E: {H: -1}].shape == {B: 2, H: 0}
    with pytest.raises(ValueError):
        z_e[E: {H: 0, D: -1}]

    # 0-length free axis with non-zero split still validates split product strictly.
    z_free = bind(torch.empty(0, 12), B, E)
    assert z_free[E: {H: 3, D: -1}].shape == {B: 0, H: 3, D: 4}
    with pytest.raises(ValueError):
        z_free[E: {H: 3, D: 5}]


def test_getitem_structural_mapping_validation_errors() -> None:
    """Requirement: Reject invalid structural mapping syntax, types, duplicates, collisions, and incompatible sizes."""
    x = bind(torch.randn(2, 4, 12), B, H, E)

    for bad_value in (
        slice((H, E), D, 1),
        slice(E, {G: 3, D_out: -1}, 1),
        slice((), D),
        slice([], D),
        slice((H[0], E), D),
        slice((H, H), D),
        (slice((H, E), D), H[:2]),
        (H[0], slice((H, E), D)),
        slice(S, D),
        slice(E, {}),
        slice(E, {G: -1, D_out: -1}),
        slice(E, {G: -2, D_out: 6}),
        slice(E, {G: 5, D_out: -1}),
        slice(E, {G: 3, D_out: 5}),
        slice(E, {G: 10}),
        slice((H, E), B),
        slice(E, {B: 3, D_out: -1}),
        (slice(H, {K: 2, G: -1}), slice(E, {K: 3, M: -1})),
    ):
        with pytest.raises(ValueError):
            x[bad_value]  # type: ignore[index]

    for bad_type in (
        slice({H, E}, D),
        slice(frozenset({H, E}), D),
        slice("HE", D),
        slice(b"HE", D),
        slice((H, 1), D),
        slice(E, [G, D_out]),
        slice(E, (G, D_out)),
        slice(E, 12),
        slice(E, {"G": 3, D_out: -1}),
        slice(E, {G: True, D_out: -1}),
        slice(E, {G: False, D_out: 12}),
    ):
        with pytest.raises(TypeError):
            x[bad_type]  # type: ignore[index]
