"""Acceptance tests for contract, cat, stack, unbind, merge, split, where, apply, and via.

Requirement reference: design/named-tensor-design.md
- Section: 维度收缩、结构变换与条件选择算子
- Section: 原生函数与神经网络模块桥接（apply 与 via）
"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from simpler_torch import Axes, AxisPair, bind, cat, contract, skip, stack, unbind, where

B, L, S, H, D, D_v, E, In, Out, T, L_a, L_b, S_all, S_top, K, C_in, C_out, H_sp, W_sp = Axes(
    "Op_B", "Op_L", "Op_S", "Op_H", "Op_D", "Op_D_v", "Op_E", "Op_In", "Op_Out", "Op_T",
    "Op_L_a", "Op_L_b", "Op_S_all", "Op_S_top", "Op_K", "Op_C_in", "Op_C_out", "Op_H_sp", "Op_W_sp",
)


def _close(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.allclose(a, b, atol=1e-5, rtol=1e-5)


# --- contract ---

def test_contract_shared_paired_sets_outer_and_single() -> None:
    """Requirement: contract supports shared axis, AxisPair (&/skip), unordered Iterable/sets, outer product, and single operand."""
    q, k, v = torch.randn(2, 5, 3, 4), torch.randn(2, 3, 6, 4), torch.randn(2, 3, 6, 7)
    out = contract((q, [B, L, H, D]), (k, [B, H, S, D]), (v, [B, H, S, D_v]), on={D, S})
    assert out.shape == {B: 2, L: 5, H: 3, D_v: 7}
    assert _close(out.tensor(B, L, H, D_v), torch.einsum("blhd,bhsd,bhsv->blhv", q, k, v))

    # Mixed collection order independence: AxisPairs are consumed before shared single axes.
    a = torch.randn(2, 4)
    b = torch.randn(2, 4)
    c = torch.randn(2, 4, 4)
    r1 = contract((a, [B, D]), (b, [B, D]), (c, [B, D, S]), on=[D, D & skip & S])
    r2 = contract((a, [B, D]), (b, [B, D]), (c, [B, D, S]), on=[D & skip & S, D])
    r3 = contract((a, [B, D]), (b, [B, D]), (c, [B, D, S]), on={D, D & skip & S})
    r4 = contract((a, [B, D]), (b, [B, D]), (c, [B, D, S]), on=frozenset({D & skip & S, D}))
    assert r1.shape == r2.shape == r3.shape == r4.shape == {B: 2}
    assert _close(r1.tensor(B), r2.tensor(B))
    assert _close(r1.tensor(B), r3.tensor(B))
    assert _close(r1.tensor(B), r4.tensor(B))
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
    s_all = contract((a, [B, D]), on={B, D})
    assert s_all.ndim == 0
    assert _close(s_all.tensor(), a.sum())

    # 4-operand contraction with leading skips (`skip & skip & S & L`), generator Iterable, Axes, and empty set.
    t0 = torch.randn(2, 3)
    t1 = torch.randn(2, 4)
    t2 = torch.randn(2, 5)
    t3 = torch.randn(5, 6)
    out4 = contract((t0, [B, H]), (t1, [B, D]), (t2, [B, S]), (t3, [L, E]), on=skip & skip & S & L)
    assert out4.shape == {B: 2, H: 3, D: 4, E: 6}
    assert _close(out4.tensor(B, H, D, E), torch.einsum("bh,bd,bs,se->bhde", t0, t1, t2, t3))

    gen_out = contract((q, [B, L, H, D]), (k, [B, H, S, D]), (v, [B, H, S, D_v]), on=(ax for ax in (D, S)))
    assert _close(gen_out.tensor(B, L, H, D_v), torch.einsum("blhd,bhsd,bhsv->blhv", q, k, v))

    axes_on_out = contract((q, [B, L, H, D]), (k, [B, H, S, D]), (v, [B, H, S, D_v]), on=Axes("Op_D", "Op_S"))
    assert _close(axes_on_out.tensor(B, L, H, D_v), torch.einsum("blhd,bhsd,bhsv->blhv", q, k, v))

    outer_empty_set = contract((u, [D]), (w, [S]), on=frozenset())
    assert _close(outer_empty_set.tensor(D, S), torch.outer(u, w))


def test_contract_strict_length_and_structural_errors() -> None:
    """Requirement: Strict equality (including length 1 vs N), min(2, len(ops)) holders, AxisPair checks, and informative ValueError."""
    # Length 1 vs length 3 must fail strictly on both free and contracted axes.
    with pytest.raises(ValueError, match=r"Op_B.*1.*3|Op_B.*3.*1"):
        contract((torch.randn(1, 4), [B, D]), (torch.randn(3, 4), [B, D]), on=D)
    with pytest.raises(ValueError, match=r"Op_D.*1.*3|Op_D.*3.*1"):
        contract((torch.randn(2, 1), [B, D]), (torch.randn(2, 3), [B, D]), on=D)

    a = bind(torch.randn(2, 4), B, D)
    b = bind(torch.randn(2, 4), B, S)
    with pytest.raises(ValueError):
        contract()
    with pytest.raises(ValueError):
        contract(a, b, on=D)
    with pytest.raises(ValueError):
        contract(a, on=S)
    with pytest.raises(ValueError):
        contract(a, on=AxisPair(D))
    with pytest.raises(ValueError):
        contract(a, a, on=[D, D])
    with pytest.raises(ValueError):
        contract(a, a, on=[D & D, D & D])
    with pytest.raises(ValueError):
        contract(a, b, on=skip & skip)


@pytest.mark.parametrize("bad_on", ["Op_D", [D, "Op_S"], [D, None], [D, skip], [D, (D, S)]])
def test_contract_rejects_invalid_on_entries(bad_on: object) -> None:
    """Requirement: Non-Axis/non-AxisPair entries in `on` must raise TypeError/ValueError, not be silently dropped."""
    a = bind(torch.randn(2, 3), B, D)
    b = bind(torch.randn(3, 4), D, S)
    with pytest.raises((TypeError, ValueError)):
        contract(a, b, on=bad_on)  # type: ignore[arg-type]


# --- cat ---

def test_cat_same_paired_single_and_1d() -> None:
    """Requirement: cat concatenates along shared Axis or AxisPair, supports optional/required to, single operand, and 1D."""
    a, b = torch.randn(2, 3), torch.randn(4, 2)
    same = cat((a, [B, S]), (b, [S, B]), on=S)
    assert same.shape == {B: 2, S: 7}
    assert torch.equal(same.tensor(B, S), torch.cat([a, b.T], dim=1))

    renamed = cat((a, [B, S]), (b, [S, B]), on=S, to=S_all)
    assert renamed.shape == {B: 2, S_all: 7}

    paired = cat((a, [B, L_a]), (b, [L_b, B]), on=L_a & L_b, to=L)
    assert paired.shape == {B: 2, L: 7}
    assert torch.equal(paired.tensor(B, L), torch.cat([a, b.T], dim=1))

    # Reusing one of the paired source names as `to` is valid.
    reused = cat((a, [B, L_a]), (b, [L_b, B]), on=L_a & L_b, to=L_a)
    assert reused.shape == {B: 2, L_a: 7}

    # 1D concatenation (no non-concatenated axes).
    v1, v2 = torch.randn(3), torch.randn(5)
    c1d = cat((v1, [L_a]), (v2, [L_b]), on=L_a & L_b, to=L)
    assert c1d.shape == {L: 8}
    assert torch.equal(c1d.tensor(L), torch.cat([v1, v2], dim=0))

    # Single operand degenerates to preserve or rebind.
    assert cat((a, [B, L_a]), on=L_a).shape == {B: 2, L_a: 3}
    assert cat((a, [B, L_a]), on=L_a, to=L).shape == {B: 2, L: 3}
    assert cat((a, [B, L_a]), on=AxisPair(L_a), to=L).shape == {B: 2, L: 3}

    # 3-operand AxisPair concatenation.
    c = torch.randn(2, 5)
    c3 = cat((a, [B, L_a]), (b, [L_b, B]), (c, [B, S]), on=L_a & L_b & S, to=L)
    assert c3.shape == {B: 2, L: 12}
    assert torch.equal(c3.tensor(B, L), torch.cat([a, b.T, c], dim=1))


def test_cat_validation_errors() -> None:
    """Requirement: cat validates non-empty operands, required to for AxisPair, no skip in AxisPair, and strict non-concat axis match."""
    a = (torch.randn(2, 3), [B, L_a])
    b = (torch.randn(2, 4), [B, L_b])
    with pytest.raises(ValueError):
        cat(on=S)
    with pytest.raises(ValueError):
        cat(a, b, on=L_a & L_b)  # type: ignore[call-overload]
    with pytest.raises(ValueError):
        cat(a, b, on=L_a & skip, to=L)
    with pytest.raises(ValueError):
        cat(a, b, on=L_a & L_b & S, to=L)
    with pytest.raises(ValueError):
        cat((torch.randn(1, 3), [B, S]), (torch.randn(2, 3), [B, S]), on=S)
    with pytest.raises(ValueError):
        cat(a, b, on=L_a & L_b, to=B)


def test_cat_missing_axis_raises_value_error() -> None:
    """Requirement: Missing axis in cat raises ValueError."""
    a = (torch.randn(2, 3), [B, L_a])
    b = (torch.randn(2, 4), [B, L_b])
    with pytest.raises(ValueError):
        cat(a, b, on=S)
    with pytest.raises(ValueError):
        cat((torch.randn(2, 3), [B, S]), b, on=S)


# --- stack & unbind ---

def test_stack_and_unbind_edge_cases() -> None:
    """Requirement: stack aligns identical shapes across operands (including 0D and single operand); unbind splits along on."""
    s = stack((torch.tensor(1.0), []), (torch.tensor(2.0), []), to=T)
    assert s.shape == {T: 2}
    assert torch.equal(s.tensor(T), torch.tensor([1.0, 2.0]))

    parts = unbind(s, on=T)
    assert len(parts) == 2
    assert all(p.ndim == 0 for p in parts)
    assert parts[0].item() == 1.0 and parts[1].item() == 2.0

    # Zero-length axis unbind returns empty tuple.
    empty_parts = bind(torch.zeros(0, 3), T, B).unbind(on=T)
    assert empty_parts == ()

    # Validation: empty, shape/length-1 mismatch, collision with existing axis, missing axis.
    with pytest.raises(ValueError):
        stack(to=T)
    with pytest.raises(ValueError):
        stack((torch.randn(1, 3), [B, L]), (torch.randn(2, 3), [B, L]), to=T)
    with pytest.raises(ValueError):
        stack((torch.randn(2, 3), [B, L]), (torch.randn(2, 3), [B, L]), to=B)
    with pytest.raises(ValueError):
        bind(torch.randn(2, 3), B, L).unbind(S)


# --- merge & split ---

def test_merge_and_split_semantics() -> None:
    """Requirement: merge flattens ordered `by` sequence or single Axis (supporting 0-length and Axes); split expands mapping order."""
    raw = torch.randn(2, 4, 3, 5)
    x = bind(raw, B, H, L, D)

    merged = x.merge(by=Axes("Op_D", "Op_H"), to=E)
    assert merged.shape == {B: 2, E: 20, L: 3}
    assert torch.equal(merged.tensor(B, L, E), raw.permute(0, 2, 3, 1).reshape(2, 3, 20))

    # Single Axis `by` degenerates to axis rename.
    assert x.merge(by=H, to=K).shape == {B: 2, K: 4, L: 3, D: 5}

    # Reusing one of merged axes as `to` is valid.
    reused = x.merge(by=[H, D], to=H)
    assert reused.shape == {B: 2, H: 20, L: 3}

    # 0-length axis merge and split with -1 inference.
    z = bind(torch.zeros(2, 0, 5), B, H, D).merge(by=[H, D], to=E)
    assert z.shape == {B: 2, E: 0}
    z_split = z.split(on=E, to={H: 4, D: -1})
    assert z_split.shape == {B: 2, H: 4, D: 0}

    # Split reusing `on` name is valid.
    sp = merged.split(on=E, to={E: 4, K: -1})
    assert sp.shape == {B: 2, E: 4, K: 5, L: 3}

    # Collisions and empty validation.
    with pytest.raises(ValueError):
        x.merge(by=[], to=E)
    with pytest.raises(ValueError):
        x.merge(by=[H, D], to=B)
    with pytest.raises(ValueError):
        merged.split(on=E, to={})
    with pytest.raises(ValueError):
        merged.split(on=E, to={B: 4, K: -1})


def test_merge_rejects_duplicate_axes_with_value_error() -> None:
    """Requirement: Duplicate axes in merge(by=...) are rejected with ValueError."""
    x = bind(torch.randn(2, 4, 3), B, H, L)
    with pytest.raises(ValueError):
        x.merge(by=[H, H], to=E)


# --- where ---

def test_where_broadcast_scalars_and_errors() -> None:
    """Requirement: where requires boolean NamedTensor/(tensor, axes) cond, supports scalar/tensor x and y, strict equality."""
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


# --- apply & via ---

def test_apply_valid_modes_including_sets() -> None:
    """Requirement: apply supports elementwise, single-axis (same or to), Iterable/set multi-axis reduction, and tuple outputs."""
    raw = torch.randn(2, 3, 5)
    x = bind(raw, B, L, S)

    assert torch.equal(x.apply(torch.exp).tensor(B, L, S), torch.exp(raw))
    assert bind(torch.tensor(0.0)).apply(torch.exp).item() == pytest.approx(1.0)
    assert _close(x.apply(F.softmax, on=S).tensor(B, L, S), F.softmax(raw, dim=2))
    assert _close(x.apply(F.softmax, on=S, to=K).tensor(B, L, K), F.softmax(raw, dim=2))
    assert _close(x.apply(torch.sum, on=S, keepdim=True).tensor(B, L, S), raw.sum(dim=2, keepdim=True))
    assert _close(x.apply(torch.sum, on=[B, L, S]).tensor(), raw.sum())
    assert _close(x.apply(torch.sum, on={B, S}).tensor(L), raw.sum(dim=(0, 2)))
    assert _close(x.apply(torch.mean, on=x.axes - {B}).tensor(B), raw.mean(dim=(1, 2)))
    assert _close(x.apply(torch.sum, on=(ax for ax in (B, S))).tensor(L), raw.sum(dim=(0, 2)))
    assert _close(x.apply(torch.sum, on=Axes("Op_B", "Op_S")).tensor(L), raw.sum(dim=(0, 2)))
    assert _close(x.apply(torch.sum, on=x.axes).tensor(), raw.sum())
    assert _close(x.apply(torch.sum, on=S, to=K, keepdim=True).tensor(B, L, K), raw.sum(dim=2, keepdim=True))
    assert _close(x.apply(torch.sum, on={B, S}, keepdim=True).tensor(B, L, S), raw.sum(dim=(0, 2), keepdim=True))

    vals, idxs = x.apply(torch.sort, on=S, to=S_top)
    ref = torch.sort(raw, dim=2)
    assert vals.shape == idxs.shape == {B: 2, L: 3, S_top: 5}
    assert torch.equal(vals.tensor(B, L, S_top), ref.values)
    assert torch.equal(idxs.tensor(B, L, S_top), ref.indices)

    with pytest.raises(ValueError):
        x.apply(torch.sum, on=S, to=K)
    with pytest.raises(ValueError):
        x.apply(F.softmax, on=S, to=B)


def test_apply_rejects_to_when_on_is_none_or_iterable_and_empty_or_duplicate() -> None:
    """Requirement: Elementwise mode and Iterable `on` reject `to`; empty or duplicate `on` raises ValueError."""
    x = bind(torch.randn(2, 3, 5), B, L, S)
    with pytest.raises(ValueError):
        x.apply(F.gelu, to=K)
    with pytest.raises(ValueError):
        x.apply(torch.sum, on=[B, S], to=K, keepdim=True)
    with pytest.raises(ValueError):
        x.apply(torch.sum, on=[], keepdim=True)
    with pytest.raises(ValueError):
        x.apply(torch.sum, on=set(), keepdim=True)
    with pytest.raises(ValueError):
        x.apply(torch.sum, on=[B, B])


def test_via_bridging_semantics() -> None:
    """Requirement: via bridges trailing-dimension modules/functions via (*free, *by) -> (*free, *to) with exact values."""
    torch.manual_seed(7)
    emb = nn.Embedding(16, 8)
    ln = nn.LayerNorm(8)
    rms = nn.RMSNorm(8)
    fc = nn.Linear(8, 12)
    conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
    gn = nn.GroupNorm(2, 4)

    # Zero-intrusion check: module state_dict keys stay untouched.
    fc_keys_before = list(fc.state_dict().keys())

    tok_raw = torch.randint(0, 16, (2, 5))
    tok = bind(tok_raw, B, L)
    h = tok.via(emb, to=E).via(ln, by=E).via(rms, by=E).via(fc, by=E, to=Out)
    assert h.shape == {B: 2, L: 5, Out: 12}
    assert _close(h.tensor(B, L, Out), fc(rms(ln(emb(tok_raw)))))
    assert list(fc.state_dict().keys()) == fc_keys_before

    # Non-trailing physical axis and non-contiguous input.
    h_perm = bind(h.tensor(Out, B, L), Out, B, L)
    w_lin, b_lin = torch.randn(6, 12), torch.randn(6)
    lin_out = h_perm[Out[::-1]].via(F.linear, w_lin, b_lin, by=Out, to=K)
    assert lin_out.shape == {B: 2, L: 5, K: 6}
    assert _close(lin_out.tensor(B, L, K), F.linear(h.tensor(B, L, Out).flip(-1), w_lin, b_lin))

    # Functional positional *args forwarding (F.layer_norm).
    fn_ln = h.via(F.layer_norm, (12,), by=Out)
    assert _close(fn_ln.tensor(B, L, Out), F.layer_norm(h.tensor(B, L, Out), (12,)))

    # Multi-axis Conv2d + GroupNorm with channels-last input and multiple free dims.
    frames_raw = torch.randn(2, 3, 6, 6, 3)
    frames = bind(frames_raw, B, T, H_sp, W_sp, C_in)
    feat = frames.via(conv, by=(C_in, H_sp, W_sp), to=(C_out, H_sp, W_sp)).via(gn, by=(C_out, H_sp, W_sp))
    expected_feat = gn(conv(frames_raw.permute(0, 1, 4, 2, 3).reshape(6, 3, 6, 6))).reshape(2, 3, 4, 6, 6)
    assert feat.shape == {B: 2, T: 3, C_out: 4, H_sp: 6, W_sp: 6}
    assert _close(feat.tensor(B, T, C_out, H_sp, W_sp), expected_feat)


def test_via_edge_cases_and_validation() -> None:
    """Requirement: via handles 0 free dims, 0D scalar, 0-length free dims, to=(), tuple outputs, and validates shapes/axes."""
    torch.manual_seed(11)
    emb = nn.Embedding(16, 4)
    fc = nn.Linear(6, 5)

    # 0D scalar with by=() -> 1D embedding.
    s_emb = bind(torch.tensor(3)).via(emb, to=E)
    assert s_emb.shape == {E: 4}
    assert _close(s_emb.tensor(E), emb(torch.tensor(3)))

    # 0 free dims (1D input -> 0D output via to=()).
    v_raw = torch.randn(6)
    s_red = bind(v_raw, E).via(lambda t: t.sum(dim=-1), by=E, to=())
    assert s_red.ndim == 0
    assert _close(s_red.tensor(), v_raw.sum())

    # 0-length multi-free dims.
    z_out = bind(torch.randn(0, 3, 6), B, L, E).via(fc, by=E, to=Out)
    assert z_out.shape == {B: 0, L: 3, Out: 5}

    # by=() with to=None passthrough and tuple output.
    x = bind(torch.randn(2, 3, 6), B, L, E)
    assert torch.equal(x.via(lambda t: t * 2.0).tensor(B, L, E), x.tensor(B, L, E) * 2.0)
    vals, idxs = x.via(lambda t: torch.topk(t, 2, dim=-1), by=E, to=S_top)
    assert vals.shape == idxs.shape == {B: 2, L: 3, S_top: 2}

    # Validation errors: duplicate by, missing by, wrong ndim, wrong batch N, to collision with free, duplicate to.
    with pytest.raises(ValueError):
        x.via(fc, by=(E, E))
    with pytest.raises(ValueError):
        x.via(fc, by=S)
    with pytest.raises(ValueError):
        x.via(fc, by=E, to=(Out, K))
    with pytest.raises(ValueError):
        x.via(lambda t: t[:1], by=E)
    with pytest.raises(ValueError):
        x.via(fc, by=E, to=B)
    with pytest.raises(ValueError):
        x.via(lambda t: t.reshape(t.shape[0], 2, 3), by=E, to=(H, H))
