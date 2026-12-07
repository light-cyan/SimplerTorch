from collections.abc import Callable, Sequence
import math

import torch
from torch._dynamo.testing import CompileCounterWithBackend
import torch.nn as nn
import torch.nn.functional as F

from simpler_torch import Axes, Axis, NamedTensor, ax, bind, cat, contract, skip, where, with_axes
from simpler_torch.axis import _AXIS_POOL

N_BATCH, N_NEW, N_CACHE, N_EMBED, N_HEADS = 2, 5, 3, 16, 4


def named_attention(
    x_raw: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    k_cache_raw: torch.Tensor,
    v_cache_raw: torch.Tensor,
) -> torch.Tensor:
    B, L, S, H, D, E, In, Out = Axes("B L S H D E In Out")
    x = bind(x_raw, B, L, E)
    x_kv = x[L:S]
    Q = contract(x, (w_q, [In, Out]), over=E & In)[Out: {H: N_HEADS, D: -1}]
    K_new = contract(x_kv, (w_k, [In, Out]), over=E & In)[Out: {H: N_HEADS, D: -1}]
    V_new = contract(x_kv, (w_v, [In, Out]), over=E & In)[Out: {H: N_HEADS, D: -1}]
    K = cat((k_cache_raw, [B, H, S, D]), K_new, on=S)
    V = cat((v_cache_raw, [B, H, S, D]), V_new, on=S)
    n_total = K.shape[S]
    q_pos = bind(torch.arange(n_total - x.shape[L], n_total, device=x_raw.device), L)
    k_pos = bind(torch.arange(n_total, device=x_raw.device), S)
    raw_scores = contract(Q, K, over=D) / math.sqrt(Q.shape[D])
    scores = where(q_pos >= k_pos, raw_scores, -math.inf)
    attn = scores.apply(F.softmax, on=S)
    out = contract(attn, V, over=S)[(H, D): E]
    return out.tensor(B, L, E)


def native_attention(
    x_raw: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    k_cache_raw: torch.Tensor,
    v_cache_raw: torch.Tensor,
) -> torch.Tensor:
    b, l, e = x_raw.shape
    d = e // N_HEADS

    def heads(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(b, l, N_HEADS, d).transpose(1, 2)

    q = heads(x_raw @ w_q)
    k = torch.cat([k_cache_raw, heads(x_raw @ w_k)], dim=2)
    v = torch.cat([v_cache_raw, heads(x_raw @ w_v)], dim=2)
    s = k.shape[2]
    mask = torch.arange(s - l, s, device=x_raw.device)[:, None] >= torch.arange(s, device=x_raw.device)[None, :]
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(d)
    attn = F.softmax(scores.masked_fill(~mask, -math.inf), dim=-1)
    return (attn @ v).transpose(1, 2).reshape(b, l, e)


def make_inputs() -> list[torch.Tensor]:
    torch.manual_seed(0)
    d = N_EMBED // N_HEADS
    shapes = [
        (N_BATCH, N_NEW, N_EMBED),
        (N_EMBED, N_EMBED),
        (N_EMBED, N_EMBED),
        (N_EMBED, N_EMBED),
        (N_BATCH, N_HEADS, N_CACHE, d),
        (N_BATCH, N_HEADS, N_CACHE, d),
    ]
    return [torch.randn(*s, dtype=torch.float64, requires_grad=True) for s in shapes]


def forward_and_grads(
    fn: Callable[..., torch.Tensor], inputs: Sequence[torch.Tensor]
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    out = fn(*inputs)
    weights = torch.linspace(-1, 1, out.numel(), dtype=out.dtype, device=out.device).reshape(out.shape)
    grads = torch.autograd.grad((out * weights).sum(), inputs)
    return out, grads


def test_attention_matches_native_forward_and_backward() -> None:
    inputs = make_inputs()
    out_named, grads_named = forward_and_grads(named_attention, inputs)
    out_native, grads_native = forward_and_grads(native_attention, inputs)
    assert out_named.shape == (N_BATCH, N_NEW, N_EMBED)
    assert torch.allclose(out_named, out_native, atol=1e-10)
    for g_named, g_native in zip(grads_named, grads_native):
        assert torch.allclose(g_named, g_native, atol=1e-10)


def test_attention_gradcheck() -> None:
    inputs = make_inputs()
    assert torch.autograd.gradcheck(named_attention, inputs)


class NamedMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model, dtype=torch.float64)
        self.fc1 = nn.Linear(d_model, d_ff, dtype=torch.float64)
        self.fc2 = nn.Linear(d_ff, d_model, dtype=torch.float64)

    def forward(self, x: NamedTensor) -> NamedTensor:
        E, F_ax = Axes("E F")
        return x + x.via(self.ln, by=E).via(self.fc1, by=E, to=F_ax).apply(F.gelu).via(self.fc2, by=F_ax, to=E)


def test_via_module_forward_and_backward_matches_native() -> None:
    torch.manual_seed(1)
    B, L, E = Axes("B L E")
    mlp = NamedMLP(12, 24)
    x_named_in = torch.randn(3, 5, 12, dtype=torch.float64, requires_grad=True)
    x_native_in = x_named_in.detach().clone().requires_grad_(True)

    out_named = mlp(bind(x_named_in, B, L, E)).tensor(B, L, E)
    params = list(mlp.parameters())
    grads_named = torch.autograd.grad(out_named.square().sum(), [x_named_in, *params])

    out_native = x_native_in + mlp.fc2(F.gelu(mlp.fc1(mlp.ln(x_native_in))))
    grads_native = torch.autograd.grad(out_native.square().sum(), [x_native_in, *params])

    assert torch.allclose(out_named, out_native, atol=1e-12)
    for g_named, g_native in zip(grads_named, grads_native):
        assert torch.allclose(g_named, g_native, atol=1e-12)


def compiled_block(x_raw: torch.Tensor, w_raw: torch.Tensor, bias_raw: torch.Tensor) -> torch.Tensor:
    Bc, Lc, Sc, Hc, Dc, Ec, Inc, Outc = Axes("Bc Lc Sc Hc Dc Ec Inc Outc")
    x = bind(x_raw, Bc, Lc, Ec)
    q = contract(x, (w_raw, [Inc, Outc]), over=Ec & Inc)[Outc: {Hc: 4, Dc: -1}][(Hc, Dc): {Hc: 2, Dc: -1}]
    k = q[Lc[::-1]:Sc]
    scores = contract(q, k, over=Dc) + bind(bias_raw, Lc, Sc)[Lc[:6], Sc[8:2:-1]]
    q_pos = bind(torch.arange(6, device=x_raw.device), Lc)
    k_pos = bind(torch.arange(6, device=x_raw.device), Sc)
    masked = where(q_pos >= k_pos, scores, -math.inf)
    attn = masked.apply(F.softmax, on=Sc)
    v_alt = k[Sc:Lc]
    out = contract(attn, v_alt, over={Hc, Sc & Lc})
    pooled = out.apply(torch.mean, on=out.axes - {Bc, Lc})
    return (out + pooled).tensor(Lc, Bc, Dc)


def test_compile_fullgraph_matches_eager() -> None:
    torch._dynamo.reset()
    torch.manual_seed(0)
    x = torch.randn(3, 6, 8, requires_grad=True)
    w = torch.randn(8, 8, requires_grad=True)
    bias = torch.randn(10, 10, requires_grad=True)
    compiled = torch.compile(compiled_block, fullgraph=True, backend="aot_eager")
    out_eager, grads_eager = forward_and_grads(compiled_block, [x, w, bias])
    out_comp, grads_comp = forward_and_grads(compiled, [x, w, bias])
    assert out_comp.shape == (6, 3, 4)
    assert torch.allclose(out_comp, out_eager, atol=1e-6)
    for g_comp, g_eager in zip(grads_comp, grads_eager):
        assert torch.allclose(g_comp, g_eager, atol=1e-6)


def test_compile_fullgraph_attention() -> None:
    torch._dynamo.reset()
    inputs = make_inputs()
    compiled = torch.compile(named_attention, fullgraph=True, backend="aot_eager")
    out_comp, grads_comp = forward_and_grads(compiled, inputs)
    out_native, grads_native = forward_and_grads(native_attention, inputs)
    assert torch.allclose(out_comp, out_native, atol=1e-10)
    for g_comp, g_native in zip(grads_comp, grads_native):
        assert torch.allclose(g_comp, g_native, atol=1e-10)


class DynamicNamedModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(8)
        self.fc = nn.Linear(8, 8)

    def forward(self, x_raw: torch.Tensor, scale_raw: torch.Tensor) -> torch.Tensor:
        Bd, Ld, Sd, Hd, Dd, Ed = Axes("Bd Ld Sd Hd Dd Ed")
        x = bind(x_raw, Bd, Ld, Ed)
        h = x.via(self.ln, by=Ed).via(self.fc, by=Ed)
        q = h[Ed: {Hd: 2, Dd: -1}]
        k = q[Ld[::-1]:Sd]
        v = q
        # 3-operand contraction combining shared axis, skip-padded AxisPair, and set `over=`
        scores = contract(q, k, (scale_raw, [Hd]), over={Dd})
        probs = scores.apply(F.softmax, on=Sd)
        mixed = contract(probs, v, (scale_raw, [Hd]), over={Hd, Sd & Ld & skip})
        centered = mixed - mixed.apply(torch.mean, on=mixed.axes - {Bd})
        return centered.tensor(Bd, Ld, Dd)


def test_compile_fullgraph_dynamic_shapes() -> None:
    torch._dynamo.reset()
    torch.manual_seed(2)
    model = DynamicNamedModel()
    compiled = torch.compile(model, fullgraph=True, dynamic=True, backend="aot_eager")

    for b_len, l_len in [(2, 5), (4, 9), (1, 7)]:
        x = torch.randn(b_len, l_len, 8, requires_grad=True)
        scale = torch.randn(2, requires_grad=True)
        out_eager, grads_eager = forward_and_grads(model, [x, scale])
        out_comp, grads_comp = forward_and_grads(compiled, [x, scale])
        assert out_comp.shape == (b_len, l_len, 4)
        assert torch.allclose(out_comp, out_eager, atol=1e-6)
        for g_comp, g_eager in zip(grads_comp, grads_eager):
            assert torch.allclose(g_comp, g_eager, atol=1e-6)


def test_compile_fullgraph_axes_attribute_access() -> None:
    torch._dynamo.reset()

    def fn(x_raw: torch.Tensor, w_raw: torch.Tensor) -> torch.Tensor:
        ns = Axes("Ba La Ea Outa")
        x = bind(x_raw, ns.Ba, ns.La, ns.Ea)
        y = contract(x, (w_raw, [ns.Ea, ns.Outa]), over=ns.Ea)
        return y.tensor(ns.Ba, ns.La, ns.Outa)

    compiled = torch.compile(fn, fullgraph=True, dynamic=True, backend="aot_eager")
    x = torch.randn(3, 5, 8, requires_grad=True)
    w = torch.randn(8, 4, requires_grad=True)
    out_eager, grads_eager = forward_and_grads(fn, [x, w])
    out_comp, grads_comp = forward_and_grads(compiled, [x, w])
    assert out_comp.shape == (3, 5, 4)
    assert torch.allclose(out_comp, out_eager, atol=1e-6)
    for g_comp, g_eager in zip(grads_comp, grads_eager):
        assert torch.allclose(g_comp, g_eager, atol=1e-6)


def test_compile_fullgraph_dynamic_bounded_negative_slice() -> None:
    torch._dynamo.reset()

    def fn(x_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        Ls = Axis("Ls")
        x = bind(x_raw, Ls)
        return (
            x[Ls[8:2:-2]].tensor(Ls),
            x[Ls[:2:-2]].tensor(Ls),
            x[Ls[-1:-5:-2]].tensor(Ls),
        )

    counter = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(fn, fullgraph=True, dynamic=True, backend=counter)
    for length in range(12, 24):
        raw = torch.arange(length, dtype=torch.float32)
        eager = fn(raw)
        comp = compiled(raw)
        for c, e in zip(comp, eager, strict=True):
            assert torch.equal(c, e)
    assert counter.frame_count == 1


def test_compile_fullgraph_dynamic_multi_axis_crossing_negative_slice_bounds() -> None:
    torch._dynamo.reset()

    def fn(x_raw: torch.Tensor) -> torch.Tensor:
        L, S = Axes("L S")
        x = bind(x_raw, L, S)
        return x[L[8:2:-2], S[8:2:-2]].tensor(L, S)

    counter = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(fn, fullgraph=True, dynamic=True, backend=counter)
    for n_l in (3, 6, 12):
        for n_s in (3, 7, 13):
            raw = torch.arange(n_l * n_s, dtype=torch.float32).reshape(n_l, n_s)
            comp = compiled(raw)
            expected_rows = [row[8:2:-2] for row in raw.tolist()[8:2:-2]]
            expected_shape = (len(range(n_l)[8:2:-2]), len(range(n_s)[8:2:-2]))
            assert comp.shape == expected_shape
            if comp.numel() > 0:
                assert comp.tolist() == expected_rows


def test_compile_fullgraph_with_axes_function_and_module() -> None:
    torch._dynamo.reset()

    @with_axes
    def split_and_project(
        x_raw: torch.Tensor,
        w_raw: torch.Tensor,
        *,
        B: Axis = ax,
        L: Axis = ax,
        E: Axis = ax,
        H: Axis = ax,
        D: Axis = ax,
        Out: Axis = ax,
    ) -> torch.Tensor:
        x = bind(x_raw, B, L, E)[E: {H: 2, D: -1}]
        y = contract(x, (w_raw, [D, Out]), over=D)
        return y.tensor(B, L, H, Out)

    counter_fn = CompileCounterWithBackend("aot_eager")
    compiled_fn = torch.compile(split_and_project, fullgraph=True, dynamic=True, backend=counter_fn)
    for b_len, l_len in ((2, 5), (4, 7)):
        x = torch.randn(b_len, l_len, 8, requires_grad=True)
        w = torch.randn(4, 6, requires_grad=True)
        out_eager, grads_eager = forward_and_grads(split_and_project, [x, w])
        out_comp, grads_comp = forward_and_grads(compiled_fn, [x, w])
        assert out_comp.shape == (b_len, l_len, 2, 6)
        assert torch.allclose(out_comp, out_eager, atol=1e-6)
        for g_comp, g_eager in zip(grads_comp, grads_eager):
            assert torch.allclose(g_comp, g_eager, atol=1e-6)
    assert counter_fn.frame_count == 1

    class WithAxesModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ln = nn.LayerNorm(8)
            self.fc = nn.Linear(8, 8)

        @with_axes
        def forward(
            self,
            x_raw: torch.Tensor,
            *,
            B: Axis = ax,
            L: Axis = ax,
            E: Axis = ax,
            H: Axis = ax,
            D: Axis = ax,
        ) -> torch.Tensor:
            x = bind(x_raw, B, L, E).via(self.ln, by=E).via(self.fc, by=E)
            return x[E: {H: 2, D: -1}].tensor(B, H, L, D)

    torch._dynamo.reset()
    model = WithAxesModule()
    counter_mod = CompileCounterWithBackend("aot_eager")
    compiled_mod = torch.compile(model, fullgraph=True, dynamic=True, backend=counter_mod)
    first_frames: int | None = None
    for b_len, l_len in ((3, 5), (5, 9), (7, 11)):
        x = torch.randn(b_len, l_len, 8, requires_grad=True)
        out_eager, grads_eager = forward_and_grads(model, [x])
        out_comp, grads_comp = forward_and_grads(compiled_mod, [x])
        if first_frames is None:
            first_frames = counter_mod.frame_count
        assert out_comp.shape == (b_len, 2, l_len, 4)
        assert torch.allclose(out_comp, out_eager, atol=1e-6)
        for g_comp, g_eager in zip(grads_comp, grads_eager):
            assert torch.allclose(g_comp, g_eager, atol=1e-6)
    assert counter_mod.frame_count == first_frames

    torch._dynamo.reset()
    counter_outer = CompileCounterWithBackend("aot_eager")

    @with_axes
    @torch.compile(fullgraph=True, dynamic=True, backend=counter_outer)
    def outer_compiled(x_raw: torch.Tensor, *, B: Axis = ax, L: Axis = ax, E: Axis = ax) -> torch.Tensor:
        return bind(x_raw, B, L, E).tensor(B, E, L)

    for b_len, l_len in ((2, 5), (3, 6)):
        x = torch.randn(b_len, l_len, 8)
        assert torch.equal(outer_compiled(x), x.permute(0, 2, 1))
    assert counter_outer.frame_count == 1


def test_compile_fullgraph_ax_dynamic_attribute_access() -> None:
    torch._dynamo.reset()
    assert "DynAxE" not in _AXIS_POOL
    assert "DynAxH" not in _AXIS_POOL
    assert "DynAxD" not in _AXIS_POOL

    def fn(x_raw: torch.Tensor, w_raw: torch.Tensor) -> torch.Tensor:
        x = bind(x_raw, ax.DynAxB, ax.DynAxL, ax.DynAxE)
        heads = x[ax.DynAxE: {ax.DynAxH: 4, ax.DynAxD: -1}]
        y = contract(heads, (w_raw, [ax.DynAxD, ax.DynAxOut]), over=ax.DynAxD)
        return y.tensor(ax.DynAxB, ax.DynAxL, ax.DynAxH, ax.DynAxOut)

    counter = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(fn, fullgraph=True, dynamic=True, backend=counter)
    for b_len, l_len in ((2, 7), (4, 11)):
        x = torch.randn(b_len, l_len, 12, requires_grad=True)
        w = torch.randn(3, 5, requires_grad=True)
        out_eager, grads_eager = forward_and_grads(fn, [x, w])
        out_comp, grads_comp = forward_and_grads(compiled, [x, w])
        assert out_comp.shape == (b_len, l_len, 4, 5)
        assert torch.allclose(out_comp, out_eager, atol=1e-6)
        for g_comp, g_eager in zip(grads_comp, grads_eager):
            assert torch.allclose(g_comp, g_eager, atol=1e-6)
    assert counter.frame_count == 1


@with_axes
def _helper_split_and_scale(
    x: NamedTensor,
    *,
    Cmp_E: Axis = ax,
    Cmp_H: Axis = ax,
    Cmp_D: Axis = ax,
) -> NamedTensor:
    return x[Cmp_E: {Cmp_H: 2, Cmp_D: -1}] * 0.5


_GLOBAL_PAIR = Axis("Cmp_D") & Axis("Cmp_In")


def test_compile_fullgraph_ax_before_with_axes_and_global_pair() -> None:
    torch._dynamo.reset()

    def fn(x_raw: torch.Tensor, w_raw: torch.Tensor) -> torch.Tensor:
        x = bind(x_raw, ax.Cmp_B, ax.Cmp_L, ax.Cmp_E)
        h = _helper_split_and_scale(x)
        # Access pair via ax first, then use pre-existing global AxisPair in the same frame.
        _ = ax.Cmp_D & ax.Cmp_In
        y = contract(h, (w_raw, [ax.Cmp_In, ax.Cmp_Out]), over=_GLOBAL_PAIR)
        return y.tensor(ax.Cmp_B, ax.Cmp_L, ax.Cmp_H, ax.Cmp_Out)

    counter = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(fn, fullgraph=True, dynamic=True, backend=counter)
    for b_len, l_len in ((2, 7), (4, 11)):
        x = torch.randn(b_len, l_len, 8, requires_grad=True)
        w = torch.randn(4, 5, requires_grad=True)
        out_eager, grads_eager = forward_and_grads(fn, [x, w])
        out_comp, grads_comp = forward_and_grads(compiled, [x, w])
        assert out_comp.shape == (b_len, l_len, 2, 5)
        assert torch.allclose(out_comp, out_eager, atol=1e-6)
        for g_comp, g_eager in zip(grads_comp, grads_eager):
            assert torch.allclose(g_comp, g_eager, atol=1e-6)
    assert counter.frame_count == 1

    # Fresh axes created and paired inside compiled frame must not invalidate guards
    # and must keep identity with subsequent eager Axis calls.
    torch._dynamo.reset()
    assert "FreshPairA" not in _AXIS_POOL
    assert "FreshPairB" not in _AXIS_POOL

    def fresh_pair_fn(x_raw: torch.Tensor, w_raw: torch.Tensor) -> torch.Tensor:
        x = bind(x_raw, ax.FreshPairBatch, ax.FreshPairA)
        y = contract(x, (w_raw, [ax.FreshPairB, ax.FreshPairOut]), over=ax.FreshPairA & ax.FreshPairB)
        return y.tensor(ax.FreshPairBatch, ax.FreshPairOut)

    counter_fresh = CompileCounterWithBackend("aot_eager")
    compiled_fresh = torch.compile(fresh_pair_fn, fullgraph=True, dynamic=True, backend=counter_fresh)
    for b_len in (2, 5):
        x = torch.randn(b_len, 4)
        w = torch.randn(4, 3)
        assert torch.allclose(compiled_fresh(x, w), x @ w, atol=1e-6)
    assert counter_fresh.frame_count == 1
    assert Axis("FreshPairA") is ax.FreshPairA
    assert (Axis("FreshPairA") & Axis("FreshPairB")) is (ax.FreshPairA & ax.FreshPairB)
