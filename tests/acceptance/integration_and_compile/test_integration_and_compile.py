"""Acceptance tests for end-to-end design example, autograd across all ops, and torch.compile(fullgraph=True, dynamic=True).

Requirement reference: design/named-tensor-design.md
- Section: 核心思想 (autograd & torch.compile fullgraph compatibility)
- Section: 综合使用示例 (end-to-end multi-head attention with KV cache, causal mask, bias slice)
"""

import math

import torch
from torch._dynamo.testing import CompileCounterWithBackend
import torch.nn as nn
import torch.nn.functional as F

from simpler_torch import Axes, Axis, NamedTensor, ax, bind, cat, contract, stack, unbind, where, with_axes


def test_design_doc_comprehensive_example() -> None:
    """Requirement: The complete end-to-end example from design/named-tensor-design.md executes and matches native PyTorch."""
    torch.manual_seed(42)
    B, L, S, H, D, E, In, Out = Axes("Ex_B Ex_L Ex_S Ex_H Ex_D Ex_E Ex_In Ex_Out")

    x_raw = torch.randn(2, 6, 32)
    w_q_raw = torch.randn(32, 32)
    w_k_raw = torch.randn(32, 32)
    w_v_raw = torch.randn(32, 32)
    k_cache_raw = torch.randn(2, 4, 10, 8)
    v_cache_raw = torch.randn(2, 4, 10, 8)
    bias_cache_raw = torch.randn(64, 64)

    x = bind(x_raw, B, L, E)
    w_q = (w_q_raw, [In, Out])
    w_k = (w_k_raw, [In, Out])
    w_v = (w_v_raw, [In, Out])

    x_kv = x[L:S]
    Q = contract(x, w_q, over=E & In)[Out: {H: 4, D: -1}]
    K_new = contract(x_kv, w_k, over=E & In)[Out: {H: 4, D: -1}]
    V_new = contract(x_kv, w_v, over=E & In)[Out: {H: 4, D: -1}]

    k_cache = (k_cache_raw, [B, H, S, D])
    v_cache = (v_cache_raw, [B, H, S, D])
    K = cat(k_cache, K_new, on=S)
    V = cat(v_cache, V_new, on=S)

    q_pos = bind(torch.arange(10, 16), L)
    k_pos = bind(torch.arange(16), S)
    causal_mask = q_pos >= k_pos

    bias_cache = bind(bias_cache_raw, L, S)
    attn_bias = bias_cache[L[:6], S[:16]]

    raw_scores = contract(Q, K, over=D) / math.sqrt(Q.shape[D]) + attn_bias
    scores = where(causal_mask, raw_scores, -math.inf)
    attn = scores.apply(F.softmax, on=S)
    out = contract(attn, V, over=S)[(H, D): E]
    out_tensor = out.tensor(B, L, E)

    # Independent native reference.
    q_ref = (x_raw @ w_q_raw).reshape(2, 6, 4, 8).transpose(1, 2)
    k_ref = torch.cat([k_cache_raw, (x_raw @ w_k_raw).reshape(2, 6, 4, 8).transpose(1, 2)], dim=2)
    v_ref = torch.cat([v_cache_raw, (x_raw @ w_v_raw).reshape(2, 6, 4, 8).transpose(1, 2)], dim=2)
    mask_ref = torch.arange(10, 16)[:, None] >= torch.arange(16)[None, :]
    scores_ref = (q_ref @ k_ref.transpose(-1, -2)) / math.sqrt(8) + bias_cache_raw[:6, :16]
    attn_ref = F.softmax(torch.where(mask_ref, scores_ref, -math.inf), dim=-1)
    out_ref = (attn_ref @ v_ref).transpose(1, 2).reshape(2, 6, 32)

    assert out_tensor.shape == (2, 6, 32)
    assert torch.allclose(out_tensor, out_ref, atol=1e-5, rtol=1e-5)


def _all_ops_pipeline(a_raw: torch.Tensor, b_raw: torch.Tensor, mask_raw: torch.Tensor, ln: nn.LayerNorm) -> torch.Tensor:
    B1, L1, S1, K1, T1, M1, N1, G1, D1, P1 = Axes(
        "Cmp_B1 Cmp_L1 Cmp_S1 Cmp_K1 Cmp_T1 Cmp_M1 Cmp_N1 Cmp_G1 Cmp_D1 Cmp_P1"
    )
    a = bind(a_raw, B1, L1, S1).via(ln, by=S1)
    b = bind(b_raw, B1, S1, L1)
    stacked = stack(a, b, to=T1)
    u0, u1 = unbind(stacked, T1)
    c = cat(u0, u1[L1:K1], on=L1 & K1, to=M1)
    vals, _ = c.apply(torch.topk, 2, on=M1, to=N1)
    # Exercise unified [] structural mappings: split, merge-split, negative-step slice, and swap.
    split_s = vals[S1: {G1: 2, D1: -1}]
    regrouped = split_s[(N1[::-1], G1): P1, D1[::-1]]
    swapped = regrouped[P1: D1, D1: P1]
    cond = bind(mask_raw, B1)
    selected = where(cond, swapped + 1.0, -swapped)
    reduced = selected.apply(torch.sum, on={P1, D1})
    return reduced.tensor(B1)


def test_autograd_and_compile_fullgraph_across_all_ops() -> None:
    """Requirement: All operators support autograd and torch.compile(fullgraph=True, dynamic=True) without graph breaks."""
    torch._dynamo.reset()
    torch.manual_seed(0)
    ln = nn.LayerNorm(4, dtype=torch.float64)
    compiled = torch.compile(_all_ops_pipeline, fullgraph=True, dynamic=True, backend="aot_eager")

    for b_sz in (2, 3):
        a = torch.randn(b_sz, 3, 4, dtype=torch.float64, requires_grad=True)
        b = torch.randn(b_sz, 4, 3, dtype=torch.float64, requires_grad=True)
        mask = torch.arange(b_sz) % 2 == 0
        grad_w = torch.linspace(1.5, -2.0, b_sz, dtype=torch.float64)

        out_eager = _all_ops_pipeline(a, b, mask, ln)
        grads_eager = torch.autograd.grad((out_eager * grad_w).sum(), (a, b))

        out_comp = compiled(a, b, mask, ln)
        grads_comp = torch.autograd.grad((out_comp * grad_w).sum(), (a, b))

        assert torch.allclose(out_comp, out_eager, atol=1e-10)
        for g_c, g_e in zip(grads_comp, grads_eager):
            assert torch.allclose(g_c, g_e, atol=1e-10)


class _DesignDocMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model, dtype=torch.float64)
        self.fc1 = nn.Linear(d_model, d_ff, dtype=torch.float64)
        self.fc2 = nn.Linear(d_ff, d_model, dtype=torch.float64)

    def forward(self, x: NamedTensor) -> NamedTensor:
        E, F_ax = Axes("Mlp_E", "Mlp_F")
        return x + x.via(self.ln, by=E).via(self.fc1, by=E, to=F_ax).apply(F.gelu).via(self.fc2, by=F_ax, to=E)


def test_design_doc_mlp_via_autograd_and_dynamic_compile() -> None:
    """Requirement: Design doc MLP using via/apply preserves gradients and compiles fullgraph with dynamic shapes."""
    torch._dynamo.reset()
    torch.manual_seed(3)
    B, L, E = Axes("Mlp_B", "Mlp_L", "Mlp_E")
    mlp = _DesignDocMLP(8, 16)

    def run_mlp(x_raw: torch.Tensor) -> torch.Tensor:
        return mlp(bind(x_raw, B, L, E)).tensor(B, L, E)

    compiled = torch.compile(run_mlp, fullgraph=True, dynamic=True, backend="aot_eager")
    params = list(mlp.parameters())

    for b_sz, l_sz in ((2, 4), (3, 7)):
        x_in = torch.randn(b_sz, l_sz, 8, dtype=torch.float64, requires_grad=True)
        out_native = x_in + mlp.fc2(F.gelu(mlp.fc1(mlp.ln(x_in))))
        grads_native = torch.autograd.grad(out_native.square().sum(), [x_in, *params])

        out_comp = compiled(x_in)
        grads_comp = torch.autograd.grad(out_comp.square().sum(), [x_in, *params])

        assert torch.allclose(out_comp, out_native, atol=1e-11)
        for g_c, g_n in zip(grads_comp, grads_native):
            assert torch.allclose(g_c, g_n, atol=1e-11)


@with_axes
def _split_and_scale(
    x: NamedTensor,
    n_heads: int,
    *,
    Cmp_E: Axis = ax,
    Cmp_H: Axis = ax,
    Cmp_D: Axis = ax,
) -> NamedTensor:
    return x[Cmp_E: {Cmp_H: n_heads, Cmp_D: -1}] / math.sqrt(x.shape[Cmp_E] // n_heads)


class _WithAxesCompileBlock(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Linear(d_model, d_model, dtype=torch.float64)

    @with_axes
    def forward(
        self,
        x_raw: torch.Tensor,
        *,
        Cmp_B: Axis = ax,
        Cmp_L: Axis = ax,
        Cmp_H: Axis = ax,
        Cmp_D: Axis = ax,
    ) -> torch.Tensor:
        # Mix ax.<name> dynamic access with @with_axes keyword-only bound axes.
        x = bind(x_raw, Cmp_B, Cmp_L, ax.Cmp_E)
        h = x.via(self.proj, by=ax.Cmp_E)
        heads = _split_and_scale(h, 2)
        merged = heads[(Cmp_H, Cmp_D): ax.Cmp_E]
        return (x + merged).tensor(Cmp_B, Cmp_L, ax.Cmp_E)


def test_ax_and_with_axes_autograd_and_dynamic_fullgraph_compile() -> None:
    """Requirement: ax.<name> and @with_axes compile with fullgraph=True, dynamic=True (single frame) and preserve gradients."""
    torch._dynamo.reset()
    torch.manual_seed(17)
    block = _WithAxesCompileBlock(8)
    counter = CompileCounterWithBackend("aot_eager")
    compiled = torch.compile(block, fullgraph=True, dynamic=True, backend=counter)
    params = list(block.parameters())

    for b_sz, l_sz in ((2, 4), (3, 7)):
        x_in = torch.randn(b_sz, l_sz, 8, dtype=torch.float64, requires_grad=True)
        out_native = x_in + block.proj(x_in) / math.sqrt(4)
        grads_native = torch.autograd.grad(out_native.square().sum(), [x_in, *params])

        out_comp = compiled(x_in)
        grads_comp = torch.autograd.grad(out_comp.square().sum(), [x_in, *params])

        assert out_comp.shape == (b_sz, l_sz, 8)
        assert torch.allclose(out_comp, out_native, atol=1e-11)
        for g_c, g_n in zip(grads_comp, grads_native):
            assert torch.allclose(g_c, g_n, atol=1e-11)

    assert counter.frame_count == 1
