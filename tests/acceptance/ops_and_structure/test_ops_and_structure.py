"""Acceptance tests for contract, cat, stack, unbind, merge, split, where, and apply.

Requirement reference: design/named-tensor-design.md
- Section: 维度收缩、结构变换与条件选择算子
- Section: 通用算子桥接（apply）
"""

import math

import pytest
import torch
import torch.nn.functional as F

from simpler_torch import Axes, TensorWithAxes, cat, contract, stack, unbind, where

B, L, S, H, D, D_v, E, In, Out, T, L_a, L_b, S_all, S_top, K = Axes(
    "Op_B", "Op_L", "Op_S", "Op_H", "Op_D", "Op_D_v", "Op_E", "Op_In", "Op_Out", "Op_T",
    "Op_L_a", "Op_L_b", "Op_S_all", "Op_S_top", "Op_K",
)


def _close(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.allclose(a, b, atol=1e-5, rtol=1e-5)


# --- contract ---

def test_contract_shared_paired_list_outer_and_single():
    """Requirement: contract supports shared axis, paired tuple, mixed list (order-independent), outer product, and single operand."""
    q, k, v = torch.randn(2, 5, 3, 4), torch.randn(2, 3, 6, 4), torch.randn(2, 3, 6, 7)
    out = contract((q, [B, L, H, D]), (k, [B, H, S, D]), (v, [B, H, S, D_v]), on=[D, S])
    assert out.shape == {B: 2, L: 5, H: 3, D_v: 7}
    assert _close(out.tensor(B, L, H, D_v), torch.einsum("blhd,bhsd,bhsv->blhv", q, k, v))

    # Mixed list order independence: paired tuples are consumed before shared single axes.
    a = torch.randn(2, 4)
    b = torch.randn(2, 4)
    c = torch.randn(2, 4, 4)
    r1 = contract((a, [B, D]), (b, [B, D]), (c, [B, D, S]), on=[D, (D, None, S)])
    r2 = contract((a, [B, D]), (b, [B, D]), (c, [B, D, S]), on=[(D, None, S), D])
    assert r1.shape == r2.shape == {B: 2}
    assert _close(r1.tensor(B), r2.tensor(B))
    assert _close(r1.tensor(B), torch.einsum("bi,bj,bji->b", a, b, c))

    # Dot product to 0D scalar, 0D*1D scaling, 0-length contraction.
    u, w = torch.randn(4), torch.randn(4)
    dot = contract((u, [D]), (w, [D]), on=D)
    assert dot.ndim == 0
    assert _close(dot.tensor(), (u * w).sum())

    scaled = contract((torch.tensor(3.0), []), (u, [D]))
    assert scaled.shape == {D: 4}
    assert _close(scaled.tensor(D), 3.0 * u)

    z = contract((torch.randn(2, 0), [B, D]), (torch.randn(0, 3), [D, S]), on=D)
    assert z.shape == {B: 2, S: 3}
    assert torch.equal(z.tensor(B, S), torch.zeros(2, 3))

    # Single-operand multi-axis reduction to 0D scalar.
    s_all = contract((a, [B, D]), on=[B, D])
    assert s_all.ndim == 0
    assert _close(s_all.tensor(), a.sum())


def test_contract_strict_length_and_structural_errors():
    """Requirement: Strict equality (including length 1 vs N), min(2, len(ops)) holders, tuple checks, and informative ValueError."""
    # Length 1 vs length 3 must fail strictly on both free and contracted axes.
    with pytest.raises(ValueError, match=r"Op_B.*1.*3|Op_B.*3.*1"):
        contract((torch.randn(1, 4), [B, D]), (torch.randn(3, 4), [B, D]), on=D)
    with pytest.raises(ValueError, match=r"Op_D.*1.*3|Op_D.*3.*1"):
        contract((torch.randn(2, 1), [B, D]), (torch.randn(2, 3), [B, D]), on=D)

    a = TensorWithAxes(torch.randn(2, 4), [B, D])
    b = TensorWithAxes(torch.randn(2, 4), [B, S])
    with pytest.raises(ValueError):
        contract()
    with pytest.raises(ValueError):
        contract(a, b, on=D)
    with pytest.raises(ValueError):
        contract(a, on=S)
    with pytest.raises(ValueError):
        contract(a, on=(D,))
    with pytest.raises(ValueError):
        contract(a, a, on=[D, D])
    with pytest.raises(ValueError):
        contract(a, a, on=[(D, D), (D, D)])


@pytest.mark.parametrize("bad_on", ["Op_D", None, {D}, Axes("Op_D"), [D, "Op_S"], [D, None], [[D]]])
def test_contract_rejects_invalid_on_entries(bad_on):
    """Requirement: Invalid `on` specifications must raise TypeError/ValueError instead of being silently ignored."""
    a = TensorWithAxes(torch.randn(2, 3), [B, D])
    b = TensorWithAxes(torch.randn(3, 4), [D, S])
    with pytest.raises((TypeError, ValueError)):
        contract(a, b, on=bad_on)


# --- cat ---

def test_cat_same_paired_single_and_1d():
    """Requirement: cat concatenates along shared or paired axes, supports optional/required to, single operand, and 1D."""
    a, b = torch.randn(2, 3), torch.randn(4, 2)
    same = cat((a, [B, S]), (b, [S, B]), on=S)
    assert same.shape == {B: 2, S: 7}
    assert torch.equal(same.tensor(B, S), torch.cat([a, b.T], dim=1))

    renamed = cat((a, [B, S]), (b, [S, B]), on=S, to=S_all)
    assert renamed.shape == {B: 2, S_all: 7}

    paired = cat((a, [B, L_a]), (b, [L_b, B]), on=(L_a, L_b), to=L)
    assert paired.shape == {B: 2, L: 7}
    assert torch.equal(paired.tensor(B, L), torch.cat([a, b.T], dim=1))

    # Reusing one of the paired source names as `to` is valid.
    reused = cat((a, [B, L_a]), (b, [L_b, B]), on=(L_a, L_b), to=L_a)
    assert reused.shape == {B: 2, L_a: 7}

    # 1D concatenation (no non-concatenated axes).
    v1, v2 = torch.randn(3), torch.randn(5)
    c1d = cat((v1, [L_a]), (v2, [L_b]), on=(L_a, L_b), to=L)
    assert c1d.shape == {L: 8}
    assert torch.equal(c1d.tensor(L), torch.cat([v1, v2], dim=0))

    # Single operand degenerates to preserve or rebind.
    assert cat((a, [B, L_a]), on=L_a).shape == {B: 2, L_a: 3}
    assert cat((a, [B, L_a]), on=L_a, to=L).shape == {B: 2, L: 3}


def test_cat_validation_errors():
    """Requirement: cat validates non-empty operands, required to for tuple on, strict non-concat axis match, and valid on."""
    a = (torch.randn(2, 3), [B, L_a])
    b = (torch.randn(2, 4), [B, L_b])
    with pytest.raises(ValueError):
        cat(on=S)
    with pytest.raises(ValueError):
        cat(a, b, on=(L_a, L_b))
    with pytest.raises(ValueError):
        cat((torch.randn(1, 3), [B, S]), (torch.randn(2, 3), [B, S]), on=S)
    with pytest.raises(ValueError):
        cat(a, b, on=(L_a, L_b), to=B)
    with pytest.raises(TypeError):
        cat(a, b, on=(L_a, L_b), to="Op_L")


def test_cat_empty_tuple_on_raises_value_error():
    """Requirement: Empty `on=()` tuple in cat should raise ValueError, not IndexError."""
    a = (torch.randn(2, 3), [B, L_a])
    b = (torch.randn(2, 4), [B, L_b])
    with pytest.raises(ValueError):
        cat(a, b, on=(), to=L)


def test_cat_missing_axis_raises_value_error():
    """Requirement: Missing axis in cat should raise ValueError (consistent with other ops), not KeyError."""
    a = (torch.randn(2, 3), [B, L_a])
    b = (torch.randn(2, 4), [B, L_b])
    with pytest.raises(ValueError):
        cat(a, b, on=S)
    with pytest.raises(ValueError):
        cat((torch.randn(2, 3), [B, S]), b, on=S)


# --- stack & unbind ---

def test_stack_and_unbind_edge_cases():
    """Requirement: stack aligns identical shapes across operands (including 0D and single operand); unbind splits along on."""
    s = stack((torch.tensor(1.0), []), (torch.tensor(2.0), []), to=T)
    assert s.shape == {T: 2}
    assert torch.equal(s.tensor(T), torch.tensor([1.0, 2.0]))

    parts = unbind(s, on=T)
    assert len(parts) == 2
    assert all(p.ndim == 0 for p in parts)
    assert parts[0].item() == 1.0 and parts[1].item() == 2.0

    # Zero-length axis unbind returns empty tuple.
    empty_parts = TensorWithAxes(torch.zeros(0, 3), [T, B]).unbind(on=T)
    assert empty_parts == ()

    # Validation: empty, shape/length-1 mismatch, collision with existing axis, non-Axis to.
    with pytest.raises(ValueError):
        stack(to=T)
    with pytest.raises(ValueError):
        stack((torch.randn(1, 3), [B, L]), (torch.randn(2, 3), [B, L]), to=T)
    with pytest.raises(ValueError):
        stack((torch.randn(2, 3), [B, L]), (torch.randn(2, 3), [B, L]), to=B)
    with pytest.raises(TypeError):
        stack((torch.randn(2, 3), [B, L]), to="Op_T")
    with pytest.raises(ValueError):
        TensorWithAxes(torch.randn(2, 3), [B, L]).unbind(S)


# --- merge & split ---

def test_merge_and_split_semantics():
    """Requirement: merge flattens ordered sequence (supporting 0-length and Axes); split expands dict order with -1 inference."""
    raw = torch.randn(2, 4, 3, 5)
    x = TensorWithAxes(raw, [B, H, L, D])

    merged = x.merge(on=Axes("Op_D", "Op_H"), to=E)
    assert merged.shape == {B: 2, E: 20, L: 3}
    assert torch.equal(merged.tensor(B, L, E), raw.permute(0, 2, 3, 1).reshape(2, 3, 20))

    # Reusing one of merged axes as `to` is valid.
    reused = x.merge(on=[H, D], to=H)
    assert reused.shape == {B: 2, H: 20, L: 3}

    # 0-length axis merge and split with -1 inference.
    z = TensorWithAxes(torch.zeros(2, 0, 5), [B, H, D]).merge(on=[H, D], to=E)
    assert z.shape == {B: 2, E: 0}
    z_split = z.split(on=E, to={H: 4, D: -1})
    assert z_split.shape == {B: 2, H: 4, D: 0}

    # Split reusing `on` name is valid.
    sp = merged.split(on=E, to={E: 4, K: -1})
    assert sp.shape == {B: 2, E: 4, K: 5, L: 3}

    # Collisions and empty validation.
    with pytest.raises(ValueError):
        x.merge(on=[], to=E)
    with pytest.raises(ValueError):
        x.merge(on=[H, D], to=B)
    with pytest.raises(TypeError):
        x.merge(on={H, D}, to=E)
    with pytest.raises(ValueError):
        merged.split(on=E, to={})
    with pytest.raises(ValueError):
        merged.split(on=E, to={B: 4, K: -1})
    with pytest.raises(TypeError):
        merged.split(on=E, to={"Op_H": 4, "Op_D": -1})


def test_merge_rejects_duplicate_axes_with_value_error():
    """Requirement: Duplicate axes in merge(on=...) should be rejected with ValueError."""
    x = TensorWithAxes(torch.randn(2, 4, 3), [B, H, L])
    with pytest.raises(ValueError):
        x.merge(on=[H, H], to=E)


def test_split_rejects_non_dict_to_with_type_error():
    """Requirement: split(on=..., to=...) expects a dict mapping; non-dict `to` should raise TypeError."""
    x = TensorWithAxes(torch.randn(2, 20), [B, E])
    with pytest.raises(TypeError):
        x.split(on=E, to=[H, D])


# --- where ---

def test_where_broadcast_scalars_and_errors():
    """Requirement: where requires boolean TensorWithAxes/(tensor, axes) cond, supports scalar/tensor x and y, strict equality."""
    cond_0d = (torch.tensor(True), [])
    assert where(cond_0d, 1.0, 0.0).item() == 1.0

    cond = (torch.tensor([True, False]), [B])
    assert torch.equal(where(cond, 1, 2).tensor(B), torch.tensor([1, 2]))
    assert torch.equal(where(cond, True, False).tensor(B), torch.tensor([True, False]))

    # Strict length-1 vs length-N mismatch must fail.
    with pytest.raises(ValueError, match="Op_B"):
        where(cond, (torch.randn(1), [B]), 0.0)
    with pytest.raises(ValueError, match="Op_B"):
        where(cond, (torch.randn(2), [B]), (torch.randn(1), [B]))

    # Non-bool cond tensor fails.
    with pytest.raises((TypeError, RuntimeError, ValueError)):
        where((torch.tensor([1, 0]), [B]), 1.0, 0.0)


# --- apply ---

def test_apply_valid_modes():
    """Requirement: apply supports elementwise, single-axis (same or to), multi-axis reduction, and tuple outputs."""
    raw = torch.randn(2, 3, 5)
    x = TensorWithAxes(raw, [B, L, S])

    assert torch.equal(x.apply(torch.exp).tensor(B, L, S), torch.exp(raw))
    assert TensorWithAxes(torch.tensor(0.0), []).apply(torch.exp).item() == pytest.approx(1.0)
    assert _close(x.apply(F.softmax, on=S).tensor(B, L, S), F.softmax(raw, dim=2))
    assert _close(x.apply(F.softmax, on=S, to=K).tensor(B, L, K), F.softmax(raw, dim=2))
    assert _close(x.apply(torch.sum, on=S, keepdim=True).tensor(B, L, S), raw.sum(dim=2, keepdim=True))
    assert _close(x.apply(torch.sum, on=[B, L, S]).tensor(), raw.sum())

    vals, idxs = x.apply(torch.sort, on=S, to=S_top)
    ref = torch.sort(raw, dim=2)
    assert vals.shape == idxs.shape == {B: 2, L: 3, S_top: 5}
    assert torch.equal(vals.tensor(B, L, S_top), ref.values)
    assert torch.equal(idxs.tensor(B, L, S_top), ref.indices)

    with pytest.raises(ValueError):
        x.apply(torch.sum, on=S, to=K)
    with pytest.raises(ValueError):
        x.apply(F.softmax, on=S, to=B)


def test_apply_rejects_to_when_on_is_none():
    """Requirement: Elementwise mode is (on=None, to=None); passing `to` without `on` must not be silently ignored."""
    x = TensorWithAxes(torch.randn(2, 3, 5), [B, L, S])
    with pytest.raises(ValueError):
        x.apply(F.gelu, to=K)


def test_apply_rejects_to_with_multi_axis_on():
    """Requirement: `to` is only defined for single-axis `on`; multi-axis `on` with `to` must not silently rebind dims[0]."""
    x = TensorWithAxes(torch.randn(2, 3, 5), [B, L, S])
    with pytest.raises(ValueError):
        x.apply(torch.sum, on=[B, S], to=K, keepdim=True)


def test_apply_rejects_empty_on():
    """Requirement: Empty `on=[]` must raise ValueError, not IndexError or silent pass."""
    unit = TensorWithAxes(torch.randn(1, 1), [B, L])
    with pytest.raises(ValueError):
        unit.apply(torch.sum, on=[], keepdim=True)
    with pytest.raises(ValueError):
        unit.apply(torch.sum, on=[], to=K, keepdim=True)


def test_apply_rejects_unordered_set_on():
    """Requirement: `on` accepts a single Axis or list[Axis]; unordered set should raise TypeError."""
    x = TensorWithAxes(torch.randn(2, 3, 5), [B, L, S])
    with pytest.raises(TypeError):
        x.apply(torch.sum, on={B, S})
