import math

import pytest
import torch
import torch.nn.functional as F

from simpler_torch import Axes, TensorWithAxes, cat, contract, stack, unbind, where

B, L, S, H, D, D_v, E, In, Out, T, L_a, L_b, S_all, S_top, K = Axes(
    "B", "L", "S", "H", "D", "D_v", "E", "In", "Out", "T", "L_a", "L_b", "S_all", "S_top", "K"
)


def close(a, b):
    return torch.allclose(a, b, atol=1e-5, rtol=1e-5)


def test_contract_shared_axis():
    q, k = torch.randn(2, 5, 3, 4), torch.randn(2, 3, 6, 4)
    scores = contract(TensorWithAxes(q, [B, L, H, D]), TensorWithAxes(k, [B, H, S, D]), on=D)
    assert scores.shape == {B: 2, L: 5, H: 3, S: 6}
    assert close(scores.tensor(B, L, H, S), torch.einsum("blhd,bhsd->blhs", q, k))


def test_contract_three_operands_list():
    q, k, v = torch.randn(2, 5, 3, 4), torch.randn(2, 3, 6, 4), torch.randn(2, 3, 6, 7)
    out = contract((q, [B, L, H, D]), (k, [B, H, S, D]), (v, [B, H, S, D_v]), on=[D, S])
    assert out.shape == {B: 2, L: 5, H: 3, D_v: 7}
    assert close(out.tensor(B, L, H, D_v), torch.einsum("blhd,bhsd,bhsv->blhv", q, k, v))


def test_contract_paired_axes():
    x, w = torch.randn(2, 5, 8), torch.randn(8, 9)
    proj = contract(TensorWithAxes(x, [B, L, E]), (w, [In, Out]), on=(E, In))
    assert proj.shape == {B: 2, L: 5, Out: 9}
    assert close(proj.tensor(B, L, Out), x @ w)


def test_contract_pair_keeps_query_axis():
    attn, v = torch.randn(2, 3, 4, 4), torch.randn(2, 4, 3, 6)
    out = contract(TensorWithAxes(attn, [B, H, L, S]), TensorWithAxes(v, [B, L, H, D]), on=(S, L))
    assert out.axes == {B, H, L, D}
    assert close(out.tensor(B, H, L, D), torch.einsum("bhls,bshd->bhld", attn, v))


def test_contract_mixed_list_and_none_padding():
    a, b, c = torch.randn(3, 4, 5), torch.randn(3, 5, 6), torch.randn(6, 7)
    out = contract((a, [H, L, S]), (b, [H, L, D]), (c, [In, Out]), on=[H, (S, L, None), (None, D, In)])
    assert out.axes == {L, Out}
    assert close(out.tensor(L, Out), torch.einsum("hls,hsd,do->lo", a, b, c))


def test_contract_outer_and_elementwise():
    a, b = torch.randn(5), torch.randn(6)
    outer = contract(TensorWithAxes(a, [L]), TensorWithAxes(b, [S]))
    assert close(outer.tensor(L, S), torch.outer(a, b))
    c = torch.randn(5, 6)
    prod = contract((c, [L, S]), (a, [L]))
    assert close(prod.tensor(L, S), c * a[:, None])


def test_contract_single_operand():
    a = torch.randn(3, 4)
    assert close(contract((a, [L, D]), on=D).tensor(L), a.sum(1))
    assert torch.equal(contract((a, [L, D])).tensor(D, L), a.T)


def test_contract_errors():
    a = TensorWithAxes(torch.randn(3, 4), [L, D])
    b = TensorWithAxes(torch.randn(5, 4), [L, D])
    c = TensorWithAxes(torch.randn(3, 6), [L, S])
    with pytest.raises(ValueError):
        contract()
    with pytest.raises(ValueError, match=r"L.*3.*5|L.*5.*3"):
        contract(a, b, on=D)
    with pytest.raises(ValueError, match=r"D.*operand 1.*6|S.*operand 1.*6"):
        contract(a, c, on=(D, S))
    with pytest.raises(ValueError):
        contract(a, c, on=D)
    with pytest.raises(ValueError):
        contract(a, a, on=(D,))
    with pytest.raises(ValueError):
        contract(a, c, on=(D, None))
    with pytest.raises(ValueError):
        contract(a, a, on=[(D, D), D])


def test_cat_same_axis():
    k_cache, k_new = torch.randn(2, 3, 10, 4), torch.randn(2, 4, 3, 6)
    out = cat((k_cache, [B, H, S, D]), TensorWithAxes(k_new, [B, D, H, S]), on=S)
    assert out.shape == {B: 2, H: 3, S: 16, D: 4}
    assert torch.equal(out.tensor(B, H, S, D), torch.cat([k_cache, k_new.permute(0, 2, 3, 1)], dim=2))
    renamed = cat((k_cache, [B, H, S, D]), (k_new, [B, D, H, S]), on=S, to=S_all)
    assert renamed.shape == {B: 2, H: 3, S_all: 16, D: 4}


def test_cat_paired_axes_and_single_operand():
    a, b = torch.randn(2, 3), torch.randn(4, 2)
    out = cat((a, [B, L_a]), (b, [L_b, B]), on=(L_a, L_b), to=L)
    assert out.shape == {B: 2, L: 7}
    assert torch.equal(out.tensor(B, L), torch.cat([a, b.T], dim=1))
    with pytest.raises(ValueError):
        cat((a, [B, L_a]), (b, [L_b, B]), on=(L_a, L_b))
    assert cat((a, [B, L_a]), on=L_a).shape == {B: 2, L_a: 3}
    assert cat((a, [B, L_a]), on=L_a, to=L).shape == {B: 2, L: 3}


def test_cat_errors():
    with pytest.raises(ValueError):
        cat(on=S)
    with pytest.raises(ValueError, match="B"):
        cat((torch.randn(2, 3), [B, S]), (torch.randn(3, 3), [B, S]), on=S)
    with pytest.raises(ValueError):
        cat((torch.randn(2, 3), [B, S]), (torch.randn(2, 3), [H, S]), on=S)


def test_stack():
    a, b = torch.randn(2, 3), torch.randn(3, 2)
    out = stack((a, [B, L]), (b, [L, B]), to=T)
    assert out.shape == {T: 2, B: 2, L: 3}
    assert torch.equal(out.tensor(T, B, L), torch.stack([a, b.T]))
    with pytest.raises(ValueError):
        stack(to=T)
    with pytest.raises(ValueError):
        stack((a, [B, L]), (torch.randn(2, 4), [B, L]), to=T)


def test_unbind():
    raw = torch.randn(3, 4, 5)
    x = TensorWithAxes(raw, [B, L, D])
    parts = unbind(x, L)
    assert len(parts) == 4
    assert all(p.shape == {B: 3, D: 5} for p in parts)
    assert torch.equal(parts[2].tensor(B, D), raw[:, 2])
    assert torch.equal(x.unbind(L)[1].tensor(B, D), raw[:, 1])
    assert torch.equal(unbind((raw, [B, L, D]), B)[0].tensor(L, D), raw[0])


def test_merge():
    raw = torch.randn(2, 4, 3, 5)
    x = TensorWithAxes(raw, [B, H, L, D])
    out = x.merge(on=[H, D], to=E)
    assert out.shape == {B: 2, E: 20, L: 3}
    assert torch.equal(out.tensor(B, L, E), raw.permute(0, 2, 1, 3).reshape(2, 3, 20))
    rev = x.merge(on=(D, H), to=E)
    assert torch.equal(rev.tensor(B, L, E), raw.permute(0, 2, 3, 1).reshape(2, 3, 20))
    assert torch.equal(x.merge(on=[L], to=S).tensor(B, H, S, D), raw)
    with pytest.raises(ValueError):
        x.merge(on=[], to=E)
    with pytest.raises(TypeError):
        x.merge(on={H, D}, to=E)
    empty = TensorWithAxes(torch.randn(2, 0, 3), [B, H, D]).merge(on=[H, D], to=E)
    assert empty.shape == {B: 2, E: 0}


def test_split():
    raw = torch.randn(2, 3, 20)
    x = TensorWithAxes(raw, [B, L, E])
    out = x.split(on=E, to={H: 4, D: -1})
    assert out.shape == {B: 2, L: 3, H: 4, D: 5}
    assert torch.equal(out.tensor(B, L, H, D), raw.reshape(2, 3, 4, 5))
    swapped = x.split(on=E, to={D: 5, H: 4})
    assert torch.equal(swapped.tensor(B, L, D, H), raw.reshape(2, 3, 5, 4))
    with pytest.raises(ValueError):
        x.split(on=E, to={})


def test_where():
    q_pos = TensorWithAxes(torch.arange(3), [L])
    k_pos = TensorWithAxes(torch.arange(4), [S])
    scores = torch.randn(2, 3, 4)
    out = where(q_pos >= k_pos, (scores, [B, L, S]), -math.inf)
    mask = torch.arange(3)[:, None] >= torch.arange(4)[None, :]
    assert out.shape == {B: 2, L: 3, S: 4}
    assert torch.equal(out.tensor(B, L, S), torch.where(mask, scores, -math.inf))
    both = where(((mask, [L, S])), 1.0, 0.0)
    assert torch.equal(both.tensor(L, S), mask.float())
    other = torch.randn(4)
    mixed = where(q_pos >= k_pos, (scores, [B, L, S]), (other, [S]))
    assert torch.equal(mixed.tensor(B, L, S), torch.where(mask, scores, other))
    with pytest.raises(ValueError, match="S"):
        where(q_pos >= k_pos, (torch.randn(5), [S]), 0.0)


def test_apply_elementwise():
    raw = torch.randn(2, 3)
    x = TensorWithAxes(raw, [B, L])
    assert torch.equal(x.apply(F.gelu).tensor(B, L), F.gelu(raw))
    assert torch.equal(x.apply(F.dropout, p=0.5, training=False).tensor(B, L), raw)
    with pytest.raises(ValueError):
        x.apply(torch.flatten)


def test_apply_on_axis():
    raw = torch.randn(2, 3, 6)
    x = TensorWithAxes(raw, [B, L, S])
    assert close(x.apply(F.softmax, on=S).tensor(B, L, S), F.softmax(raw, dim=2))
    assert close(x.apply(torch.cumsum, on=L).tensor(B, L, S), torch.cumsum(raw, dim=1))
    vals, idxs = x.apply(torch.topk, 2, on=S)
    ref = torch.topk(raw, 2, dim=2)
    assert vals.shape == {B: 2, L: 3, S: 2}
    assert torch.equal(vals.tensor(B, L, S), ref.values)
    assert torch.equal(idxs.tensor(B, L, S), ref.indices)
    vals_k, idxs_k = x.apply(torch.topk, 2, on=S, to=S_top)
    assert vals_k.shape == {B: 2, L: 3, S_top: 2}
    assert idxs_k.axes == {B, L, S_top}
    renamed = x.apply(F.softmax, on=S, to=K)
    assert renamed.shape == {B: 2, L: 3, K: 6}


def test_apply_reduction():
    raw = torch.randn(2, 3, 6)
    x = TensorWithAxes(raw, [B, L, S])
    assert close(x.apply(torch.sum, on=S).tensor(B, L), raw.sum(2))
    assert close(x.apply(torch.mean, on=[B, S]).tensor(L), raw.mean((0, 2)))
    s_max, s_arg = x.apply(torch.max, on=S)
    assert torch.equal(s_max.tensor(B, L), raw.max(2).values)
    assert torch.equal(s_arg.tensor(B, L), raw.max(2).indices)
    centered = x - s_max
    assert torch.equal(centered.tensor(B, L, S), raw - raw.max(2, keepdim=True).values)
    with pytest.raises(ValueError):
        x.apply(lambda t, dim: t.sum(dim).flatten(), on=S)


def test_arithmetic_with_scalars():
    raw = torch.rand(2, 3) + 1.0
    x = TensorWithAxes(raw, [B, L])
    cases = [
        (x + 2, raw + 2), (2 + x, 2 + raw), (x - 1.5, raw - 1.5), (1.0 - x, 1.0 - raw),
        (x * 0.5, raw * 0.5), (3 * x, 3 * raw), (x / 2, raw / 2), (2 / x, 2 / raw),
        (x // 0.3, raw // 0.3), (5 // x, 5 // raw), (x % 0.7, raw % 0.7), (5 % x, 5 % raw),
        (x ** 2, raw ** 2), (2 ** x, 2 ** raw), (-x, -raw), (+x, raw), (abs(-x), raw),
    ]
    for out, expected in cases:
        assert out.axes == {B, L}
        assert close(out.tensor(B, L), expected)


def test_arithmetic_alignment_and_broadcast():
    a, b = torch.rand(2, 3) + 1.0, torch.rand(3, 2) + 1.0
    x, y = TensorWithAxes(a, [B, L]), TensorWithAxes(b, [L, B])
    for op in ["__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__", "__mod__", "__pow__"]:
        assert close(getattr(x, op)(y).tensor(B, L), getattr(a, op)(b.T))
    assert close((x - (b, [L, B])).tensor(B, L), a - b.T)
    assert close(((b, [L, B]) - x).tensor(B, L), b.T - a)
    v = torch.randn(4)
    outer = x * TensorWithAxes(v, [S])
    assert outer.shape == {B: 2, L: 3, S: 4}
    assert close(outer.tensor(B, L, S), a[:, :, None] * v)


def test_arithmetic_length_mismatch_message():
    x = TensorWithAxes(torch.randn(2, 3), [B, L])
    y = TensorWithAxes(torch.randn(2, 4), [B, L])
    with pytest.raises(ValueError, match=r"L.*3.*4"):
        x + y


def test_comparisons():
    a, b = torch.randn(2, 3), torch.randn(3)
    x, y = TensorWithAxes(a, [B, L]), TensorWithAxes(b, [L])
    for op in ["__lt__", "__le__", "__gt__", "__ge__", "__eq__", "__ne__"]:
        out = getattr(x, op)(y)
        assert out.dtype == torch.bool
        assert torch.equal(out.tensor(B, L), getattr(a, op)(b))
    assert torch.equal((x > 0).tensor(B, L), a > 0)
    assert torch.equal((0 < x).tensor(B, L), 0 < a)
    assert torch.equal(((b, [L]) < x).tensor(B, L), b < a)
    q_pos, k_pos = TensorWithAxes(torch.arange(3), [L]), TensorWithAxes(torch.arange(4), [S])
    mask = q_pos >= k_pos
    assert mask.shape == {L: 3, S: 4}
    assert mask.dtype == torch.bool


def test_boolean_masks():
    q_pos, k_pos = TensorWithAxes(torch.arange(3), [L]), TensorWithAxes(torch.arange(4), [S])
    pad = torch.rand(2, 4) > 0.5
    pad_mask = TensorWithAxes(pad, [B, S])
    causal = torch.arange(3)[:, None] >= torch.arange(4)
    combined = (q_pos >= k_pos) & pad_mask
    assert combined.shape == {L: 3, S: 4, B: 2}
    assert torch.equal(combined.tensor(B, L, S), causal & pad[:, None, :])
    assert torch.equal(((q_pos >= k_pos) | pad_mask).tensor(B, L, S), causal | pad[:, None, :])
    assert torch.equal(((q_pos >= k_pos) ^ pad_mask).tensor(B, L, S), causal ^ pad[:, None, :])
    assert torch.equal((~pad_mask).tensor(B, S), ~pad)
    assert torch.equal((pad_mask & True).tensor(B, S), pad)
    assert torch.equal((False | pad_mask).tensor(B, S), pad)
    assert torch.equal(((pad, [B, S]) ^ pad_mask).tensor(B, S), torch.zeros_like(pad))
