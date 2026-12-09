import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from simpler_torch import Axes, AxisPair, NamedTensor, bind, cat, contract, skip, stack, unbind, where

B, L, S, H, D, D_v, E, In, Out, T, L_a, L_b, S_all, S_top, K, C_in, C_out, H_sp, W_sp, F_ax = Axes(
    "B L S H D D_v E In Out T L_a L_b S_all S_top K C_in C_out H_sp W_sp F_ax"
)


def close(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.allclose(a, b, atol=1e-5, rtol=1e-5)


def test_contract_shared_axis() -> None:
    q, k = torch.randn(2, 5, 3, 4), torch.randn(2, 3, 6, 4)
    scores = contract(bind(q, B, L, H, D), bind(k, B, H, S, D), over=D)
    assert scores.shape == {B: 2, L: 5, H: 3, S: 6}
    assert close(scores.tensor(B, L, H, S), torch.einsum("blhd,bhsd->blhs", q, k))


def test_contract_three_operands_sets_and_iterables() -> None:
    q, k, v = torch.randn(2, 5, 3, 4), torch.randn(2, 3, 6, 4), torch.randn(2, 3, 6, 7)
    qn, kn, vn = bind(q, B, L, H, D), bind(k, B, H, S, D), bind(v, B, H, S, D_v)
    expected = torch.einsum("blhd,bhsd,bhsv->blhv", q, k, v)
    for over_spec in ([D, S], (D, S), {D, S}, frozenset({S, D}), (qn.axes & kn.axes | kn.axes & vn.axes) - {B, H}):
        out = contract(qn, kn, vn, over=over_spec)
        assert out.shape == {B: 2, L: 5, H: 3, D_v: 7}
        assert close(out.tensor(B, L, H, D_v), expected)


def test_contract_paired_axes() -> None:
    x, w = torch.randn(2, 5, 8), torch.randn(8, 9)
    proj = contract(bind(x, B, L, E), (w, [In, Out]), over=E & In)
    assert proj.shape == {B: 2, L: 5, Out: 9}
    assert close(proj.tensor(B, L, Out), x @ w)


def test_contract_pair_keeps_query_axis() -> None:
    attn, v = torch.randn(2, 3, 4, 4), torch.randn(2, 4, 3, 6)
    out = contract(bind(attn, B, H, L, S), bind(v, B, L, H, D), over=S & L)
    assert out.axes == {B, H, L, D}
    assert close(out.tensor(B, H, L, D), torch.einsum("bhls,bshd->bhld", attn, v))


def test_contract_mixed_set_and_skip_padding() -> None:
    a, b, c = torch.randn(3, 4, 5), torch.randn(3, 5, 6), torch.randn(6, 7)
    expected = torch.einsum("hls,hsd,do->lo", a, b, c)
    for over_spec in (
        [H, S & L & skip, skip & D & In],
        {H, S & L & skip, skip & D & In},
        frozenset({skip & D & In, H, S & L & skip}),
    ):
        out = contract((a, [H, L, S]), (b, [H, L, D]), (c, [In, Out]), over=over_spec)
        assert out.axes == {L, Out}
        assert close(out.tensor(L, Out), expected)


def test_contract_explicit_empty_over() -> None:
    a, b = torch.randn(5), torch.randn(6)
    outer = contract(bind(a, L), bind(b, S), over=())
    assert close(outer.tensor(L, S), torch.outer(a, b))
    assert close(contract(bind(a, L), bind(b, S), over=set()).tensor(L, S), torch.outer(a, b))
    c = torch.randn(5, 6)
    prod = contract((c, [L, S]), (a, [L]), over=())
    assert close(prod.tensor(L, S), c * a[:, None])


def test_contract_single_operand() -> None:
    a = torch.randn(3, 4)
    assert close(contract((a, [L, D]), over=D).tensor(L), a.sum(1))
    assert close(contract((a, [L, D]), over={L, D}).tensor(), a.sum())
    assert torch.equal(contract((a, [L, D]), over=()).tensor(D, L), a.T)


def test_contract_errors() -> None:
    a = bind(torch.randn(3, 4), L, D)
    b = bind(torch.randn(5, 4), L, D)
    c = bind(torch.randn(3, 6), L, S)
    with pytest.raises(ValueError):
        contract(over=())
    with pytest.raises(ValueError, match=r"L.*3.*5|L.*5.*3"):
        contract(a, b, over=D)
    with pytest.raises(ValueError, match=r"D.*operand 1.*6|S.*operand 1.*6"):
        contract(a, c, over=D & S)
    with pytest.raises(ValueError):
        contract(a, c, over=D)
    with pytest.raises(ValueError):
        contract(a, a, over=AxisPair(D))
    with pytest.raises(ValueError):
        contract(a, c, over=D & skip)
    with pytest.raises(ValueError):
        contract(a, a, over=[D & D, D])
    for bad_over in ("D", [D, (D, S)], [D, skip], [D, "S"], [D, None]):
        with pytest.raises(TypeError):
            contract(a, c, over=bad_over)  # type: ignore[arg-type]


def test_cat_same_axis() -> None:
    k_cache, k_new = torch.randn(2, 3, 10, 4), torch.randn(2, 4, 3, 6)
    out = cat((k_cache, [B, H, S, D]), bind(k_new, B, D, H, S), on=S)
    assert out.shape == {B: 2, H: 3, S: 16, D: 4}
    assert torch.equal(out.tensor(B, H, S, D), torch.cat([k_cache, k_new.permute(0, 2, 3, 1)], dim=2))
    renamed = cat((k_cache, [B, H, S, D]), (k_new, [B, D, H, S]), on=S, to=S_all)
    assert renamed.shape == {B: 2, H: 3, S_all: 16, D: 4}


def test_cat_paired_axes_and_single_operand() -> None:
    a, b = torch.randn(2, 3), torch.randn(4, 2)
    out = cat((a, [B, L_a]), (b, [L_b, B]), on=L_a & L_b, to=L)
    assert out.shape == {B: 2, L: 7}
    assert torch.equal(out.tensor(B, L), torch.cat([a, b.T], dim=1))
    with pytest.raises(ValueError):
        cat((a, [B, L_a]), (b, [L_b, B]), on=L_a & L_b)  # type: ignore[call-overload]
    with pytest.raises(ValueError):
        cat((a, [B, L_a]), (b, [L_b, B]), on=L_a & skip, to=L)
    with pytest.raises(ValueError):
        cat((a, [B, L_a]), (b, [L_b, B]), on=L_a & L_b & L, to=L)
    assert cat((a, [B, L_a]), on=L_a).shape == {B: 2, L_a: 3}
    assert cat((a, [B, L_a]), on=L_a, to=L).shape == {B: 2, L: 3}


def test_cat_errors() -> None:
    with pytest.raises(ValueError):
        cat(on=S)
    with pytest.raises(ValueError, match="B"):
        cat((torch.randn(2, 3), [B, S]), (torch.randn(3, 3), [B, S]), on=S)
    with pytest.raises(ValueError):
        cat((torch.randn(2, 3), [B, S]), (torch.randn(2, 3), [H, S]), on=S)


def test_stack() -> None:
    a, b = torch.randn(2, 3), torch.randn(3, 2)
    out = stack((a, [B, L]), (b, [L, B]), to=T)
    assert out.shape == {T: 2, B: 2, L: 3}
    assert torch.equal(out.tensor(T, B, L), torch.stack([a, b.T]))
    with pytest.raises(ValueError):
        stack(to=T)
    with pytest.raises(ValueError):
        stack((a, [B, L]), (torch.randn(2, 4), [B, L]), to=T)


def test_unbind() -> None:
    raw = torch.randn(3, 4, 5)
    x = bind(raw, B, L, D)
    parts = unbind(x, L)
    assert len(parts) == 4
    assert all(p.shape == {B: 3, D: 5} for p in parts)
    assert torch.equal(parts[2].tensor(B, D), raw[:, 2])
    assert torch.equal(x.unbind(L)[1].tensor(B, D), raw[:, 1])
    assert torch.equal(unbind((raw, [B, L, D]), B)[0].tensor(L, D), raw[0])


def test_where() -> None:
    q_pos = bind(torch.arange(3), L)
    k_pos = bind(torch.arange(4), S)
    scores = torch.randn(2, 3, 4)
    out = where(q_pos >= k_pos, (scores, [B, L, S]), -math.inf)
    mask = torch.arange(3)[:, None] >= torch.arange(4)[None, :]
    assert out.shape == {B: 2, L: 3, S: 4}
    assert torch.equal(out.tensor(B, L, S), torch.where(mask, scores, -math.inf))
    both = where((mask, [L, S]), 1.0, 0.0)
    assert torch.equal(both.tensor(L, S), mask.float())
    other = torch.randn(4)
    mixed = where(q_pos >= k_pos, (scores, [B, L, S]), (other, [S]))
    assert torch.equal(mixed.tensor(B, L, S), torch.where(mask, scores, other))
    with pytest.raises(ValueError, match="S"):
        where(q_pos >= k_pos, (torch.randn(5), [S]), 0.0)
    for bad_dtype in (torch.uint8, torch.int64, torch.float32):
        with pytest.raises(TypeError):
            where((torch.tensor([0, 2], dtype=bad_dtype), [B]), 1.0, 0.0)


def test_apply_elementwise() -> None:
    raw = torch.randn(2, 3)
    x = bind(raw, B, L)
    assert torch.equal(x.apply(F.gelu).tensor(B, L), F.gelu(raw))
    assert torch.equal(x.apply(F.dropout, p=0.5, training=False).tensor(B, L), raw)
    with pytest.raises(ValueError):
        x.apply(torch.flatten)


def test_apply_on_axis() -> None:
    raw = torch.randn(2, 3, 6)
    x = bind(raw, B, L, S)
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


def test_apply_reduction_and_sets() -> None:
    raw = torch.randn(2, 3, 6)
    x = bind(raw, B, L, S)
    assert close(x.apply(torch.sum, on=S).tensor(B, L), raw.sum(2))
    assert close(x.apply(torch.mean, on=[B, S]).tensor(L), raw.mean((0, 2)))
    assert close(x.apply(torch.mean, on={S, B}).tensor(L), raw.mean((0, 2)))
    assert close(x.apply(torch.mean, on=x.axes - {B}).tensor(B), raw.mean((1, 2)))
    assert close(x.apply(torch.sum, on=frozenset({B, L, S})).tensor(), raw.sum())
    s_max, s_arg = x.apply(torch.max, on=S)
    assert torch.equal(s_max.tensor(B, L), raw.max(2).values)
    assert torch.equal(s_arg.tensor(B, L), raw.max(2).indices)
    centered = x - s_max
    assert torch.equal(centered.tensor(B, L, S), raw - raw.max(2, keepdim=True).values)
    with pytest.raises(ValueError):
        x.apply(lambda t, dim: t.sum(dim).flatten(), on=S)
    with pytest.raises(ValueError):
        x.apply(torch.sum, on=set())
    with pytest.raises(ValueError):
        x.apply(torch.sum, on=[B, B])
    with pytest.raises(ValueError, match="keepdim"):
        x.apply(torch.sum, on=S, keepdim=True)
    with pytest.raises(ValueError, match="keepdim"):
        x.apply(torch.sum, on=S, keepdim=False)
    with pytest.raises(ValueError, match="keepdim"):
        x.apply(torch.sum, keepdim=True)
    with pytest.raises(ValueError, match="dim"):
        x.apply(torch.softmax, dim=-1)
    with pytest.raises(ValueError, match="dim"):
        x.apply(torch.softmax, on=S, dim=-1)
    with pytest.raises(ValueError, match="dims"):
        x.apply(torch.flip, dims=[0])
    with pytest.raises(ValueError, match="axis"):
        x.apply(torch.sum, axis=0)


def test_via_nn_modules_and_edge_cases() -> None:
    torch.manual_seed(0)
    # 1. nn.Embedding: by=(), to=E
    embed = nn.Embedding(32, 12)
    tokens_raw = torch.randint(0, 32, (2, 5))
    emb = bind(tokens_raw, B, L).via(embed, to=E)
    assert emb.shape == {B: 2, L: 5, E: 12}
    assert close(emb.tensor(B, L, E), embed(tokens_raw))

    # 2. nn.Linear & nn.LayerNorm on non-trailing physical axis
    fc = nn.Linear(12, 20)
    ln = nn.LayerNorm(20)
    emb_perm = bind(emb.tensor(E, B, L), E, B, L)
    projected = emb_perm.via(fc, by=E, to=F_ax).via(ln, by=F_ax)
    assert projected.shape == {B: 2, L: 5, F_ax: 20}
    assert close(projected.tensor(B, L, F_ax), ln(fc(emb.tensor(B, L, E))))

    # 3. nn.Conv2d with multiple free batch dims (B, T) and channels-last input layout
    conv = nn.Conv2d(3, 6, kernel_size=3, padding=1)
    video_raw = torch.randn(2, 4, 8, 10, 3)  # (B, T, H_sp, W_sp, C_in)
    video = bind(video_raw, B, T, H_sp, W_sp, C_in)
    feat = video.via(conv, by=(C_in, H_sp, W_sp), to=(C_out, H_sp, W_sp))
    assert feat.shape == {B: 2, T: 4, C_out: 6, H_sp: 8, W_sp: 10}
    expected_conv = conv(video_raw.permute(0, 1, 4, 2, 3).reshape(8, 3, 8, 10)).reshape(2, 4, 6, 8, 10)
    assert close(feat.tensor(B, T, C_out, H_sp, W_sp), expected_conv)

    # 4. nn.GroupNorm with 0 free dims (unbatched) and multi-free dims
    gn = nn.GroupNorm(2, 6)
    normed = feat.via(gn, by=(C_out, H_sp, W_sp))
    assert normed.shape == {B: 2, T: 4, C_out: 6, H_sp: 8, W_sp: 10}
    expected_gn = gn(expected_conv.reshape(8, 6, 8, 10)).reshape(2, 4, 6, 8, 10)
    assert close(normed.tensor(B, T, C_out, H_sp, W_sp), expected_gn)

    single_img = bind(torch.randn(6, 8, 10), C_out, H_sp, W_sp)
    single_gn = single_img.via(gn, by=(C_out, H_sp, W_sp))
    assert single_gn.shape == {C_out: 6, H_sp: 8, W_sp: 10}
    assert close(single_gn.tensor(C_out, H_sp, W_sp), gn(single_img.tensor(C_out, H_sp, W_sp).unsqueeze(0)).squeeze(0))

    # 5. 0-length batch dimension, to=() reduction, and tuple output
    empty_batch = bind(torch.randn(0, 5, 12), B, L, E).via(fc, by=E, to=F_ax)
    assert empty_batch.shape == {B: 0, L: 5, F_ax: 20}

    reduced = projected.via(lambda t: t.sum(dim=-1), by=F_ax, to=())
    assert reduced.shape == {B: 2, L: 5}
    assert close(reduced.tensor(B, L), projected.tensor(B, L, F_ax).sum(dim=-1))

    v_out, i_out = projected.via(lambda t: torch.topk(t, 4, dim=-1), by=F_ax, to=S_top)
    assert v_out.shape == i_out.shape == {B: 2, L: 5, S_top: 4}

    # 6. Validation errors
    with pytest.raises(ValueError):
        projected.via(ln, by=(F_ax, F_ax))
    with pytest.raises(ValueError):
        projected.via(lambda t: t[:1], by=F_ax)
    with pytest.raises(ValueError):
        projected.via(ln, by=F_ax, to=(F_ax, E))
    with pytest.raises(ValueError):
        projected.via(fc, by=E)

    # 7. Output axis collision must fail before invoking stateful modules or functions
    bn = nn.BatchNorm1d(6)
    bn.train()
    mean_before = bn.running_mean.clone()  # type: ignore[union-attr]
    bx = bind(torch.randn(4, 6), B, E)
    with pytest.raises(ValueError):
        bx.via(bn, by=E, to=B)
    with pytest.raises(ValueError):
        bx.via(bn, by=E, to=(H, H))
    assert bn.num_batches_tracked.item() == 0  # type: ignore[union-attr]
    assert torch.equal(bn.running_mean, mean_before)  # type: ignore[arg-type]

    called = False

    def stateful_fn(t: torch.Tensor, dim: int) -> torch.Tensor:
        nonlocal called
        called = True
        return F.softmax(t, dim=dim)

    with pytest.raises(ValueError):
        bx.apply(stateful_fn, on=E, to=B)
    assert not called


def test_arithmetic_with_scalars() -> None:
    raw = torch.rand(2, 3) + 1.0
    x = bind(raw, B, L)
    cases = [
        (x + 2, raw + 2), (2 + x, 2 + raw), (x - 1.5, raw - 1.5), (1.0 - x, 1.0 - raw),
        (x * 0.5, raw * 0.5), (3 * x, 3 * raw), (x / 2, raw / 2), (2 / x, 2 / raw),
        (x // 0.3, raw // 0.3), (5 // x, 5 // raw), (x % 0.7, raw % 0.7), (5 % x, 5 % raw),
        (x**2, raw**2), (2**x, 2**raw), (-x, -raw), (+x, raw), (abs(-x), raw),
    ]
    for out, expected in cases:
        assert out.axes == {B, L}
        assert close(out.tensor(B, L), expected)


def test_arithmetic_alignment_and_broadcast() -> None:
    a, b = torch.rand(2, 3) + 1.0, torch.rand(3, 2) + 1.0
    x, y = bind(a, B, L), bind(b, L, B)
    for op in ["__add__", "__sub__", "__mul__", "__truediv__", "__floordiv__", "__mod__", "__pow__"]:
        assert close(getattr(x, op)(y).tensor(B, L), getattr(a, op)(b.T))
    assert close((x - (b, [L, B])).tensor(B, L), a - b.T)
    assert close(((b, [L, B]) - x).tensor(B, L), b.T - a)
    v = torch.randn(4)
    outer = x * bind(v, S)
    assert outer.shape == {B: 2, L: 3, S: 4}
    assert close(outer.tensor(B, L, S), a[:, :, None] * v)
    q_vec, k_vec = torch.randn(5), torch.randn(6)
    vec_outer = bind(q_vec, L) * bind(k_vec, S)
    assert vec_outer.shape == {L: 5, S: 6}
    assert close(vec_outer.tensor(L, S), torch.outer(q_vec, k_vec))


def test_arithmetic_length_mismatch_message() -> None:
    x = bind(torch.randn(2, 3), B, L)
    y = bind(torch.randn(2, 4), B, L)
    with pytest.raises(ValueError, match=r"L.*3.*4"):
        _ = x + y


def test_comparisons() -> None:
    a, b = torch.randn(2, 3), torch.randn(3)
    x, y = bind(a, B, L), bind(b, L)
    for op in ["__lt__", "__le__", "__gt__", "__ge__", "__eq__", "__ne__"]:
        out = getattr(x, op)(y)
        assert isinstance(out, NamedTensor)
        assert out.dtype == torch.bool
        assert torch.equal(out.tensor(B, L), getattr(a, op)(b))
    assert torch.equal((x > 0).tensor(B, L), a > 0)
    assert torch.equal((0 < x).tensor(B, L), 0 < a)
    assert torch.equal(((b, [L]) < x).tensor(B, L), b < a)
    q_pos, k_pos = bind(torch.arange(3), L), bind(torch.arange(4), S)
    mask = q_pos >= k_pos
    assert mask.shape == {L: 3, S: 4}
    assert mask.dtype == torch.bool


def test_boolean_masks() -> None:
    q_pos, k_pos = bind(torch.arange(3), L), bind(torch.arange(4), S)
    pad = torch.rand(2, 4) > 0.5
    pad_mask = bind(pad, B, S)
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


def test_zero_dim_broadcast_preserves_pytorch_type_promotion() -> None:
    vec_raw = torch.tensor([1.0], dtype=torch.float32)
    scalar_raw = torch.tensor(1.0 + 2**-30, dtype=torch.float64)
    vec = bind(vec_raw, B)
    scalar = bind(scalar_raw)

    assert torch.equal((vec == scalar).tensor(B), vec_raw == scalar_raw)
    assert torch.equal((scalar == vec).tensor(B), scalar_raw == vec_raw)
    added = vec + scalar
    expected_add = vec_raw + scalar_raw
    assert added.dtype == expected_add.dtype == torch.float32
    assert torch.equal(added.tensor(B), expected_add)

    cond = bind(torch.tensor([True]), B)
    selected = where(cond, vec, scalar)
    expected_where = torch.where(torch.tensor([True]), vec_raw, scalar_raw)
    assert selected.dtype == expected_where.dtype
    assert torch.equal(selected.tensor(B), expected_where)


def test_apply_multi_axis_rank_preserving_and_overload_typing() -> None:
    raw = torch.randn(2, 3, 6)
    x = bind(raw, B, L, S)

    preserved: NamedTensor = x.apply(lambda t, dim: t * 2.0, on=(L, S))
    assert preserved.shape == {B: 2, L: 3, S: 6}
    assert torch.equal(preserved.tensor(B, L, S), raw * 2.0)

    with pytest.raises(ValueError):
        x.apply(lambda t, dim: t.transpose(dim[0], dim[1]), on=(L, S))
    with pytest.raises(ValueError):
        x.apply(lambda t, dim: t.repeat(1, 2, 2), on=(L, S))

    scalar_max: NamedTensor = bind(torch.tensor(2.5)).apply(torch.max)
    assert scalar_max.item() == 2.5
    mant, exp = x.apply(torch.frexp)
    assert mant.shape == exp.shape == {B: 2, L: 3, S: 6}
    min_v, min_i = x.apply(torch.min, on=S)
    med_v, med_i = x.apply(torch.median, on=S)
    sort_v, sort_i = x.apply(torch.sort, on=S, descending=True)
    dropped: NamedTensor = x.apply(F.dropout, p=0.5, training=False)
    assert min_v.shape == min_i.shape == med_v.shape == med_i.shape == {B: 2, L: 3}
    assert sort_v.shape == sort_i.shape == dropped.shape == {B: 2, L: 3, S: 6}

    def kw_only_scale(t: torch.Tensor, *, dim: int) -> torch.Tensor:
        return t.softmax(dim=dim)

    kw_out: NamedTensor = x.apply(kw_only_scale, on=S)
    assert close(kw_out.tensor(B, L, S), F.softmax(raw, dim=2))


def test_ops_and_operators_runtime_type_guards() -> None:
    raw = torch.randn(2, 3)
    x = bind(raw, B, L)
    bm = bind(torch.tensor([[True, False, True], [False, True, False]]), B, L)
    raw_2x1 = torch.tensor([[10.0], [20.0]])
    bool_2x1 = torch.tensor([[True], [False]])

    for bad_rhs in (raw_2x1, raw, "BL", (raw, "BL"), (raw, {B, L}), (raw, B)):
        with pytest.raises(TypeError):
            _ = x + bad_rhs  # type: ignore[operator]
        with pytest.raises(TypeError):
            _ = bad_rhs + x  # type: ignore[operator]
        with pytest.raises(TypeError):
            _ = x < bad_rhs  # type: ignore[operator]
        with pytest.raises(TypeError):
            _ = bad_rhs < x  # type: ignore[operator]
        assert (x == bad_rhs) is False
        assert (x != bad_rhs) is True

    with pytest.raises(TypeError):
        _ = bm & bool_2x1  # type: ignore[operator]
    with pytest.raises(TypeError):
        _ = bool_2x1 & bm  # type: ignore[operator]

    class _RightHandled:
        def __radd__(self, other: object) -> str:
            return "handled"

    assert (x + _RightHandled()) == "handled"  # type: ignore[operator]

    for bad_tl in (raw_2x1, (raw, "BL"), (raw, {B, L}), (raw, B), [raw, [B, L]]):
        with pytest.raises(TypeError):
            contract(bad_tl, over=B)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            cat(bad_tl, on=B)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            stack(bad_tl, to=K)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            unbind(bad_tl, on=B)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            where(bm, bad_tl, 0.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        where(bool_2x1, x, 0.0)  # type: ignore[arg-type]

    for bad_over in ("B", b"B", 123):
        with pytest.raises(TypeError):
            contract(x, over=bad_over)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        cat(x, on="B")  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        cat(x, on=B, to="K")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        stack(x, to="K")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        x.unbind("B")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        unbind(x, on="B")  # type: ignore[arg-type]

    for bad_on in ("B", b"B", 123, [B, "L"]):
        with pytest.raises(TypeError):
            x.apply(torch.sum, on=bad_on)  # type: ignore[call-overload]
    with pytest.raises(TypeError):
        x.apply(F.softmax, on=L, to="K")  # type: ignore[call-overload]

    for bad_via_axes in ("L", b"L", {B, L}, 123, [L, "B"]):
        with pytest.raises(TypeError):
            x.via(lambda t: t, by=bad_via_axes)  # type: ignore[call-overload]
        with pytest.raises(TypeError):
            x.via(lambda t: t, by=L, to=bad_via_axes)  # type: ignore[call-overload]


def test_cat_stack_to_collision_precheck_and_align_to_fast_path(monkeypatch: pytest.MonkeyPatch) -> None:
    a = bind(torch.randn(2, 3), B, L_a)
    b = bind(torch.randn(4, 2), L_b, B)

    # Reusing a consumed concatenated axis as `to` remains valid.
    assert cat(a, on=L_a, to=L_a).shape == {B: 2, L_a: 3}
    assert cat(a, b, on=L_a & L_b, to=L_a).shape == {B: 2, L_a: 7}

    # Colliding `to` with a retained axis fails before calling torch.cat or torch.stack.
    def fail_cat(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("torch.cat should not be called on duplicate output axis")

    def fail_stack(*args: object, **kwargs: object) -> torch.Tensor:
        raise AssertionError("torch.stack should not be called on duplicate output axis")

    monkeypatch.setattr(torch, "cat", fail_cat)
    monkeypatch.setattr(torch, "stack", fail_stack)
    with pytest.raises(ValueError, match="B"):
        cat(a, a, on=L_a, to=B)
    with pytest.raises(ValueError, match="B"):
        cat(a, b, on=L_a & L_b, to=B)
    with pytest.raises(ValueError, match="B"):
        stack(a, (torch.randn(3, 2), [L_a, B]), to=B)

    # _align_to returns the underlying tensor directly when target axis order already matches.
    x = bind(torch.randn(2, 3), B, L)
    assert x._align_to([B, L]) is x._tensor
    assert x._align_to((B, L)) is x._tensor
    reordered = x._align_to([L, B])
    assert reordered is not x._tensor
    assert torch.equal(reordered, x.tensor(L, B))
    expanded = x._align_to([B, S, L])
    assert expanded.shape == (2, 1, 3)

