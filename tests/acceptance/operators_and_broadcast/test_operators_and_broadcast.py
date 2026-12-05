"""Acceptance tests for arithmetic, comparison, boolean/bitwise, and unary operators.

Requirement reference: design/named-tensor-design.md
- Section: 运算符与对齐广播 (Alignment, outer-product broadcast, strict length equality, full operator set)
"""

import pytest
import torch

from simpler_torch import Axes, TensorWithAxes

B, L, S = Axes("Alg_B", "Alg_L", "Alg_S")


def _close(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.allclose(a, b, atol=1e-5, rtol=1e-5)


def test_arithmetic_forward_reverse_scalars_and_tuples():
    """Requirement: +, -, *, /, //, %, ** support forward/reverse with scalars, TensorWithAxes, and (tensor, axes); unary -, +, abs."""
    a = torch.rand(2, 3) + 1.5
    b = torch.rand(3, 2) + 1.5
    x = TensorWithAxes(a, [B, L])
    y = TensorWithAxes(b, [L, B])
    y_tup = (b, [L, B])

    # Forward and reverse with TensorWithAxes and (tensor, axes) tuple.
    pairs = [
        (x + y, a + b.T),
        (x + y_tup, a + b.T),
        (y_tup + x, b.T + a),
        (x - y, a - b.T),
        (x - y_tup, a - b.T),
        (y_tup - x, b.T - a),
        (x * y, a * b.T),
        (x * y_tup, a * b.T),
        (y_tup * x, b.T * a),
        (x / y, a / b.T),
        (x / y_tup, a / b.T),
        (y_tup / x, b.T / a),
        (x // y, a // b.T),
        (x // y_tup, a // b.T),
        (y_tup // x, b.T // a),
        (x % y, a % b.T),
        (x % y_tup, a % b.T),
        (y_tup % x, b.T % a),
        (x ** y, a ** b.T),
        (x ** y_tup, a ** b.T),
        (y_tup ** x, b.T ** a),
    ]
    for out, expected in pairs:
        assert out.shape == {B: 2, L: 3}
        assert _close(out.tensor(B, L), expected)

    # Unary operators.
    assert torch.equal((-x).tensor(B, L), -a)
    assert torch.equal((+x).tensor(B, L), a)
    assert torch.equal(abs(-x).tensor(B, L), a)


def test_outer_broadcast_0d_and_zero_length():
    """Requirement: Missing axes expand as outer-product broadcast; 0D and 0-length tensors align cleanly."""
    a = torch.randn(2, 3)
    v = torch.randn(4)
    x = TensorWithAxes(a, [B, L])
    s = TensorWithAxes(torch.tensor(2.0), [])

    assert _close((s + x).tensor(B, L), 2.0 + a)
    assert _close((x + s).tensor(B, L), a + 2.0)
    assert (s + s).ndim == 0 and (s + s).item() == 4.0

    outer = x + TensorWithAxes(v, [S])
    assert outer.shape == {B: 2, L: 3, S: 4}
    assert _close(outer.tensor(B, L, S), a[:, :, None] + v[None, None, :])

    z = TensorWithAxes(torch.zeros(2, 0), [B, L]) + TensorWithAxes(v, [S])
    assert z.shape == {B: 2, L: 0, S: 4}


def test_strict_length_equality_including_length_one():
    """Requirement: Shared axes must match strictly even when one operand has length 1."""
    x1 = TensorWithAxes(torch.randn(1, 3), [B, L])
    x2 = TensorWithAxes(torch.randn(2, 3), [B, L])
    b1 = TensorWithAxes(torch.tensor([[True, False, True]]), [B, L])
    b2 = TensorWithAxes(torch.tensor([[True, False, True], [False, True, False]]), [B, L])

    for fn in [
        lambda: x1 + x2,
        lambda: x1 - x2,
        lambda: x1 * x2,
        lambda: x1 < x2,
        lambda: x1 == x2,
        lambda: x1 != x2,
        lambda: b1 & b2,
        lambda: b1 | b2,
        lambda: b1 ^ b2,
    ]:
        with pytest.raises(ValueError, match=r"Alg_B.*1.*2|Alg_B.*2.*1"):
            fn()


def test_comparison_and_boolean_reverse_operators():
    """Requirement: Comparisons (<, <=, >, >=, ==, !=) and bitwise/bool (&, |, ^, ~) work forward and reverse."""
    a = torch.tensor([[1, 2], [3, 4]])
    b = torch.tensor([2, 3])
    x = TensorWithAxes(a, [B, L])
    y_tup = (b, [L])

    assert torch.equal((y_tup < x).tensor(B, L), b < a)
    assert torch.equal((y_tup <= x).tensor(B, L), b <= a)
    assert torch.equal((y_tup > x).tensor(B, L), b > a)
    assert torch.equal((y_tup >= x).tensor(B, L), b >= a)
    assert torch.equal((y_tup == x).tensor(B, L), b == a)
    assert torch.equal((y_tup != x).tensor(B, L), b != a)

    assert torch.equal((2 == x).tensor(B, L), 2 == a)
    assert torch.equal((2 != x).tensor(B, L), 2 != a)
    assert torch.equal((2 >= x).tensor(B, L), 2 >= a)
    assert torch.equal((2 <= x).tensor(B, L), 2 <= a)

    m1 = torch.tensor([[True, False], [False, True]])
    m2 = torch.tensor([True, True])
    xm1 = TensorWithAxes(m1, [B, L])
    assert torch.equal(((m2, [L]) & xm1).tensor(B, L), m2 & m1)
    assert torch.equal(((m2, [L]) | xm1).tensor(B, L), m2 | m1)
    assert torch.equal(((m2, [L]) ^ xm1).tensor(B, L), m2 ^ m1)
    assert torch.equal((True & xm1).tensor(B, L), m1)
    assert torch.equal((False ^ xm1).tensor(B, L), m1)
    assert torch.equal((~xm1).tensor(B, L), ~m1)


def test_equality_against_none_does_not_crash():
    """Python data model: Comparing TensorWithAxes to None via == / != should return False / True, not raise TypeError."""
    x = TensorWithAxes(torch.randn(2, 3), [B, L])
    assert (x == None) is False  # noqa: E711
    assert (x != None) is True  # noqa: E711
