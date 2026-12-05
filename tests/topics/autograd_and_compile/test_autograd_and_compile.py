import math

import torch
import torch.nn.functional as F

from simpler_torch import Axes, TensorWithAxes, cat, contract, where

N_BATCH, N_NEW, N_CACHE, N_EMBED, N_HEADS = 2, 5, 3, 16, 4


def named_attention(x_raw, w_q, w_k, w_v, k_cache_raw, v_cache_raw):
    B, L, S, H, D, E, In, Out = Axes("B", "L", "S", "H", "D", "E", "In", "Out")
    x = TensorWithAxes(x_raw, [B, L, E])
    x_kv = x[L:S]
    Q = contract(x, (w_q, [In, Out]), on=(E, In))[Out:E].split(on=E, to={H: N_HEADS, D: -1})
    K_new = contract(x_kv, (w_k, [In, Out]), on=(E, In))[Out:E].split(on=E, to={H: N_HEADS, D: -1})
    V_new = contract(x_kv, (w_v, [In, Out]), on=(E, In))[Out:E].split(on=E, to={H: N_HEADS, D: -1})
    K = cat((k_cache_raw, [B, H, S, D]), K_new, on=S)
    V = cat((v_cache_raw, [B, H, S, D]), V_new, on=S)
    n_total = K.shape[S]
    q_pos = TensorWithAxes(torch.arange(n_total - x.shape[L], n_total), [L])
    k_pos = TensorWithAxes(torch.arange(n_total), [S])
    raw_scores = contract(Q, K, on=D) / math.sqrt(Q.shape[D])
    scores = where(q_pos >= k_pos, raw_scores, -math.inf)
    attn = scores.apply(F.softmax, on=S)
    out = contract(attn, V, on=S).merge(on=[H, D], to=E)
    return out.tensor(B, L, E)


def native_attention(x_raw, w_q, w_k, w_v, k_cache_raw, v_cache_raw):
    b, l, e = x_raw.shape
    d = e // N_HEADS

    def heads(t):
        return t.reshape(b, l, N_HEADS, d).transpose(1, 2)

    q = heads(x_raw @ w_q)
    k = torch.cat([k_cache_raw, heads(x_raw @ w_k)], dim=2)
    v = torch.cat([v_cache_raw, heads(x_raw @ w_v)], dim=2)
    s = k.shape[2]
    mask = torch.arange(s - l, s)[:, None] >= torch.arange(s)[None, :]
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(d)
    attn = F.softmax(scores.masked_fill(~mask, -math.inf), dim=-1)
    return (attn @ v).transpose(1, 2).reshape(b, l, e)


def make_inputs():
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


def forward_and_grads(fn, inputs):
    out = fn(*inputs)
    grads = torch.autograd.grad((out * torch.linspace(-1, 1, out.numel(), dtype=out.dtype).reshape(out.shape)).sum(), inputs)
    return out, grads


def test_attention_matches_native_forward_and_backward():
    inputs = make_inputs()
    out_named, grads_named = forward_and_grads(named_attention, inputs)
    out_native, grads_native = forward_and_grads(native_attention, inputs)
    assert out_named.shape == (N_BATCH, N_NEW, N_EMBED)
    assert torch.allclose(out_named, out_native, atol=1e-10)
    for g_named, g_native in zip(grads_named, grads_native):
        assert torch.allclose(g_named, g_native, atol=1e-10)


def test_attention_gradcheck():
    inputs = make_inputs()
    assert torch.autograd.gradcheck(named_attention, inputs)


def compiled_block(x_raw, w_raw, bias_raw):
    Bc, Lc, Sc, Hc, Dc, Ec, Inc, Outc = Axes("Bc", "Lc", "Sc", "Hc", "Dc", "Ec", "Inc", "Outc")
    x = TensorWithAxes(x_raw, [Bc, Lc, Ec])
    q = contract(x, (w_raw, [Inc, Outc]), on=(Ec, Inc))[Outc:Ec].split(on=Ec, to={Hc: 2, Dc: -1})
    k = q[Lc[::-1]:Sc]
    scores = contract(q, k, on=Dc) + TensorWithAxes(bias_raw, [Lc, Sc])[Lc[:6], Sc[8:2:-1]]
    q_pos = TensorWithAxes(torch.arange(6), [Lc])
    k_pos = TensorWithAxes(torch.arange(6), [Sc])
    masked = where(q_pos >= k_pos, scores, -math.inf)
    attn = masked.apply(F.softmax, on=Sc)
    out = contract(attn, k, on=Sc).merge(on=[Hc, Dc], to=Ec)
    return out.tensor(Lc, Bc, Ec)


def test_compile_fullgraph_matches_eager():
    torch._dynamo.reset()
    torch.manual_seed(0)
    x = torch.randn(3, 6, 8, requires_grad=True)
    w = torch.randn(8, 8, requires_grad=True)
    bias = torch.randn(10, 10, requires_grad=True)
    compiled = torch.compile(compiled_block, fullgraph=True, backend="aot_eager")
    out_eager, grads_eager = forward_and_grads(compiled_block, [x, w, bias])
    out_comp, grads_comp = forward_and_grads(compiled, [x, w, bias])
    assert out_comp.shape == (6, 3, 8)
    assert torch.allclose(out_comp, out_eager, atol=1e-6)
    for g_comp, g_eager in zip(grads_comp, grads_eager):
        assert torch.allclose(g_comp, g_eager, atol=1e-6)


def test_compile_fullgraph_attention():
    torch._dynamo.reset()
    inputs = make_inputs()
    compiled = torch.compile(named_attention, fullgraph=True, backend="aot_eager")
    out_comp, grads_comp = forward_and_grads(compiled, inputs)
    out_native, grads_native = forward_and_grads(native_attention, inputs)
    assert torch.allclose(out_comp, out_native, atol=1e-10)
    for g_comp, g_native in zip(grads_comp, grads_native):
        assert torch.allclose(g_comp, g_native, atol=1e-10)
