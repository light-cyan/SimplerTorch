from collections.abc import Sequence
import copy
import functools
import io
import pickle
import sys
import threading

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from simpler_torch import Axes, Axis, AxisIndex, AxisPair, NamedTensor, ax, bind, cat, contract, skip, stack, unbind, with_axes
from simpler_torch.axis import _AXIS_POOL, _intern_axis_trace, _intern_pair_trace


def _declare_b() -> Axis:
    return Axis("B")


def _declare_pair() -> AxisPair:
    return Axis("E") & Axis("In")


def _expected_slice(t: torch.Tensor, dim: int, s: slice) -> torch.Tensor:
    return t.index_select(dim, torch.tensor(list(range(t.shape[dim]))[s], dtype=torch.long))


def test_axis_interning_across_scopes() -> None:
    B, L = Axes("B L")
    assert _declare_b() is B
    assert Axis("L") is L
    assert Axes("B").B is B
    assert B is not L


def test_axis_name_validation() -> None:
    for bad in ("", " ", "1B", "B-1", "B L", "B.L"):
        with pytest.raises(ValueError):
            Axis(bad)


def test_axis_pair_interning_and_skip_chaining() -> None:
    E, In, S, L = Axes("E In S L")
    p1 = E & In
    p2 = _declare_pair()
    assert isinstance(p1, AxisPair)
    assert p1 is p2
    assert p1 == p2
    assert hash(p1) == hash(p2)
    assert p1.items == (E, In)
    assert len(p1) == 2
    assert repr(p1) == "E & In"

    chained = skip & skip & S & L
    right_assoc = skip & (skip & (S & L))
    assert chained is right_assoc
    assert chained.items == (skip, skip, S, L)
    assert repr(chained) == "skip & skip & S & L"
    assert {E, p1, chained} == {Axis("E"), Axis("E") & Axis("In"), skip & skip & Axis("S") & Axis("L")}


def test_axis_index_descriptor() -> None:
    L = Axis("L")
    idx = L[:10]
    assert isinstance(idx, AxisIndex)
    assert idx.axis is L
    assert idx.index == slice(None, 10)
    assert L[-1].index == -1


def test_axes_sequence_attributes_and_unpacking() -> None:
    Ax = Axes("  B   L\tE\n")
    assert isinstance(Ax, Sequence)
    B, L, E = Ax
    assert (Ax.B, Ax.L, Ax.E) == (B, L, E)
    assert B.name == "B"
    assert len(Ax) == 3
    assert Ax[0] is B and Ax[-1] is E
    assert Ax[1:] == (L, E)
    assert E in Ax
    assert Ax.index(L) == 1
    assert list(Ax) == [Axis("B"), Axis("L"), Axis("E")]
    assert repr(Ax) == "Axes('B L E')"

    grouped = Axes("B L S", "H D E")
    assert list(grouped) == [Axis("B"), Axis("L"), Axis("S"), Axis("H"), Axis("D"), Axis("E")]
    assert (grouped.B, grouped.S, grouped.H, grouped.E) == (Axis("B"), Axis("S"), Axis("H"), Axis("E"))
    assert repr(grouped) == "Axes('B L S H D E')"
    assert list(Axes("B", "L", "E")) == [B, L, E]


def test_axes_validation_errors() -> None:
    with pytest.raises(ValueError):
        Axes()
    for bad in ("", "   \t\n ", "B L B", "B 1L", "B, L", "B-1 L"):
        with pytest.raises(ValueError):
            Axes(bad)
    for bad_args in (("", "   "), ("B L", "L E"), ("B L", "1E")):
        with pytest.raises(ValueError):
            Axes(*bad_args)
    for reserved in ("_axes", "count", "index", "B count", "__len__"):
        with pytest.raises(ValueError):
            Axes(reserved)
    # Metaclass-only attributes (e.g. ABCMeta.register) are not instance conflicts.
    meta_named = Axes("register mro")
    assert meta_named.register is Axis("register")
    assert meta_named.mro is Axis("mro")
    assert len(meta_named) == 2


def test_axis_and_pair_immutability() -> None:
    a = Axis("ImmA")
    b = Axis("ImmB")
    pair = a & b
    with pytest.raises(AttributeError):
        a.name = "ImmQ"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del a.name  # type: ignore[misc]
    with pytest.raises(AttributeError):
        pair.items = (b, a)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del pair.items  # type: ignore[misc]
    assert Axis("ImmA") is a
    assert a.name == "ImmA"
    assert (a & b) is pair


def test_axis_and_pair_thread_safe_interning() -> None:
    n = 1000
    names = [f"_thr_ax_{i}" for i in range(n)]
    barrier = threading.Barrier(2)
    results: list[list[Axis]] = [[], []]
    pair_results: list[list[AxisPair]] = [[], []]
    errors: list[BaseException] = []
    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        def worker(slot: int) -> None:
            try:
                barrier.wait()
                axes = [Axis(name) for name in names]
                results[slot] = axes
                barrier.wait()
                pair_results[slot] = [axes[i] & axes[i + 1] for i in range(0, n, 2)]
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(old_interval)

    assert not errors
    assert len(results[0]) == len(results[1]) == n
    assert len(pair_results[0]) == len(pair_results[1]) == n // 2
    assert all(a is b for a, b in zip(results[0], results[1], strict=True))
    assert all(p is q for p, q in zip(pair_results[0], pair_results[1], strict=True))


def test_axis_and_pair_eager_trace_concurrent_interning() -> None:
    n = 1000
    names = [f"_thr_dual_ax_{i}" for i in range(n)]
    pair_names = [(names[i], names[i + 1]) for i in range(0, n, 2)]
    barrier = threading.Barrier(2)
    results: list[list[Axis]] = [[], []]
    pair_results: list[list[AxisPair]] = [[], []]
    errors: list[BaseException] = []
    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        def worker(use_trace: bool) -> None:
            slot = int(use_trace)
            try:
                barrier.wait()
                results[slot] = [_intern_axis_trace(name) if use_trace else Axis(name) for name in names]
                barrier.wait()
                pair_results[slot] = [
                    _intern_pair_trace(pn) if use_trace else (Axis(pn[0]) & Axis(pn[1])) for pn in pair_names
                ]
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(use_trace,)) for use_trace in (False, True)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(old_interval)

    assert not errors
    assert len(results[0]) == len(results[1]) == n
    assert len(pair_results[0]) == len(pair_results[1]) == n // 2
    assert all(a is b for a, b in zip(results[0], results[1], strict=True))
    assert all(p is q for p, q in zip(pair_results[0], pair_results[1], strict=True))


def test_pickle_deepcopy_and_torch_save_roundtrip() -> None:
    B, L = Axes("B L")
    pair = B & skip & L
    ax_ns = Axes("B L")
    raw = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    nt = bind(raw, B, L)

    assert copy.deepcopy(B) is B
    assert copy.deepcopy(pair) is pair
    assert copy.deepcopy(skip) is skip
    assert list(copy.deepcopy(ax_ns)) == [B, L]
    nt_copy = copy.deepcopy(nt)
    assert nt_copy.axes == {B, L}
    assert torch.equal(nt_copy.tensor(B, L), raw)

    assert pickle.loads(pickle.dumps(B)) is B
    assert pickle.loads(pickle.dumps(pair)) is pair
    assert pickle.loads(pickle.dumps(skip)) is skip
    assert list(pickle.loads(pickle.dumps(ax_ns))) == [B, L]
    nt_pkl = pickle.loads(pickle.dumps(nt))
    assert nt_pkl.axes == {B, L}
    assert torch.equal(nt_pkl.tensor(B, L), raw)

    buf = io.BytesIO()
    torch.save(nt, buf)
    buf.seek(0)
    nt_loaded = torch.load(buf, weights_only=False)
    assert nt_loaded.axes == {B, L}
    assert torch.equal(nt_loaded.tensor(B, L), raw)


def test_construction_and_bind_validation() -> None:
    B, L, E = Axes("B L E")
    with pytest.raises(ValueError, match=r"\(2, 3\).*B"):
        bind(torch.randn(2, 3), B)
    with pytest.raises(ValueError, match="B"):
        NamedTensor(torch.randn(2, 3), B, B)
    assert bind(torch.randn(2, 3, 4), B, L, E).axes == {B, L, E}
    assert bind(torch.randn(2, 3, 4), [B, L, E]).axes == {B, L, E}
    assert bind(torch.randn(2, 3, 4), Axes("B L E")).axes == {B, L, E}
    assert NamedTensor(torch.randn(2, 3), (B, L)).axes == {B, L}
    assert NamedTensor(torch.randn(5), L).axes == {L}
    assert bind(torch.tensor(1.5)).ndim == 0
    assert NamedTensor(torch.tensor(1.5), []).ndim == 0


def test_metadata_properties() -> None:
    B, L, E = Axes("B L E")
    x = bind(torch.randn(8, 16, 4, dtype=torch.float64), B, L, E)
    assert x.axes == frozenset({B, L, E})
    assert x.shape == {B: 8, L: 16, E: 4}
    assert x.shape[E] == 4
    assert x.shape == bind(torch.randn(4, 8, 16), E, B, L).shape
    assert x.ndim == 3
    assert x.dtype == torch.float64
    assert x.device == torch.device("cpu")
    assert repr(x) == "NamedTensor({B: 8, L: 16, E: 4}, dtype=torch.float64)"


def test_scalar_item_bool_repr() -> None:
    s = bind(torch.tensor(2.5))
    assert s.item() == 2.5
    assert bool(s)
    assert not bind(torch.tensor(0.0))
    assert repr(s) == "NamedTensor(2.5, dtype=torch.float32)"
    assert s.tensor().shape == ()
    B = Axis("B")
    with pytest.raises(RuntimeError):
        bool(bind(torch.ones(3), B))


def test_tensor_export_order() -> None:
    B, L, E = Axes("B L E")
    raw = torch.randn(2, 3, 4)
    x = bind(raw, B, L, E)
    assert torch.equal(x.tensor(B, L, E), raw)
    assert torch.equal(x.tensor(E, B, L), raw.permute(2, 0, 1))
    assert torch.equal(x.tensor([L, E, B]), raw.permute(1, 2, 0))
    assert torch.equal(x.tensor((B, E, L)), raw.permute(0, 2, 1))
    assert torch.equal(x.tensor(Axes("B L E")), raw)


def test_tensor_export_validation() -> None:
    B, L, E, D = Axes("B L E D")
    x = bind(torch.randn(2, 3, 4), B, L, E)
    with pytest.raises(ValueError, match="E"):
        x.tensor(B, L)
    with pytest.raises(ValueError, match="D"):
        x.tensor(B, L, D)
    with pytest.raises(ValueError):
        x.tensor(B, B, L)


def test_getitem_rename() -> None:
    B, L, S, H, D, In, Out = Axes("B L S H D In Out")
    raw = torch.randn(8, 16, 4, 6)
    x = bind(raw, B, L, H, D)
    x_kv = x[L:S]
    assert x_kv.shape == {B: 8, S: 16, H: 4, D: 6}
    assert torch.equal(x_kv.tensor(B, S, H, D), raw)
    w = bind(torch.randn(5, 7), In, Out)
    assert w[In:D, Out:H].shape == {D: 5, H: 7}


def test_getitem_symmetric_swap() -> None:
    B, H, L, S = Axes("B H L S")
    raw = torch.randn(2, 3, 4, 5)
    attn = bind(raw, B, H, L, S)
    swapped = attn[L:S, S:L]
    assert swapped.shape == {B: 2, H: 3, S: 4, L: 5}
    assert torch.equal(swapped.tensor(B, H, S, L), raw)


def test_getitem_positive_slices_and_int_index() -> None:
    B, L, H, D = Axes("B L H D")
    raw = torch.randn(8, 16, 4, 6)
    x = bind(raw, B, L, H, D)
    sub = x[L[:10], B[0]]
    assert sub.shape == {L: 10, H: 4, D: 6}
    assert torch.equal(sub.tensor(L, H, D), raw[0, :10])
    assert torch.equal(x[B[0], L[:10]].tensor(L, H, D), sub.tensor(L, H, D))
    assert torch.equal(x[L[-1]].tensor(B, H, D), raw[:, -1])
    assert torch.equal(x[L[1:12:3]].tensor(B, L, H, D), raw[:, 1:12:3])


def test_getitem_extreme_positive_steps() -> None:
    L, S = Axes("L S")
    extreme_slices = [
        slice(None, None, sys.maxsize),
        slice(1, None, sys.maxsize),
        slice(1, 4, sys.maxsize),
        slice(4, 1, sys.maxsize),
        slice(None, None, 10**30),
        slice(2, 5, 10**30),
    ]
    for n in (0, 1, 5):
        raw = torch.arange(n * 2, dtype=torch.int64).reshape(n, 2)
        x = bind(raw, L, S)
        for s in extreme_slices:
            assert torch.equal(x[L[s]].tensor(L, S), _expected_slice(raw, 0, s))

    non_contig = torch.arange(20, dtype=torch.int64).reshape(4, 5).transpose(0, 1)
    assert not non_contig.is_contiguous()
    x_nc = bind(non_contig, L, S)
    for s in extreme_slices:
        assert torch.equal(x_nc[L[s]].tensor(L, S), _expected_slice(non_contig, 0, s))


@pytest.mark.parametrize(
    "s",
    [slice(None, None, -1), slice(None, None, -2), slice(8, 2, -2), slice(None, 3, -1), slice(-2, None, -3), slice(2, 8, -1), slice(100, -100, -4)],
)
def test_getitem_negative_step(s: slice) -> None:
    B, S, D = Axes("B S D")
    raw = torch.randn(3, 16, 5)
    x = bind(raw, B, S, D)
    out = x[S[s]]
    expected = _expected_slice(raw, 1, s)
    assert out.shape == {B: 3, S: expected.shape[1], D: 5}
    assert torch.equal(out.tensor(B, S, D), expected)


def test_getitem_multiple_negative_steps() -> None:
    B, S, D = Axes("B S D")
    raw = torch.randn(4, 16, 5)
    out = bind(raw, B, S, D)[S[::-2], B[0], D[3:0:-1]]
    expected = _expected_slice(_expected_slice(raw[0], 0, slice(None, None, -2)), 1, slice(3, 0, -1))
    assert torch.equal(out.tensor(S, D), expected)


def test_getitem_negative_step_edge_lengths_and_storage() -> None:
    L = Axis("L")
    slices = [
        slice(None, None, -1),
        slice(None, None, -2),
        slice(8, 2, -2),
        slice(None, 0, -1),
        slice(0, None, -1),
        slice(-1, -5, -2),
        slice(-100, -100, -1),
        slice(100, -100, -3),
        slice(2, 1, -1),
    ]
    for n in (0, 1, 2, 5):
        raw = torch.arange(n, dtype=torch.int64)
        x = bind(raw, L)
        for s in slices:
            assert torch.equal(x[L[s]].tensor(L), _expected_slice(raw, 0, s))

    big = bind(torch.arange(4096, dtype=torch.int64), L)
    window = big[L[2:1:-1]].tensor(L)
    assert torch.equal(window, torch.tensor([2], dtype=torch.int64))
    assert window.untyped_storage().nbytes() == window.element_size()

    strided = big[L[::-4]].tensor(L)
    assert strided.shape == (1024,)
    assert strided.untyped_storage().nbytes() == 1024 * strided.element_size()

    extreme_slices = [
        slice(0, None, -sys.maxsize),
        slice(2, 0, -sys.maxsize),
        slice(None, None, -sys.maxsize),
        slice(2, 0, -(10**30)),
        slice(None, None, -(10**30)),
    ]
    for n in (0, 1, 5):
        raw = torch.arange(n, dtype=torch.int64)
        x = bind(raw, L)
        for s in extreme_slices:
            assert torch.equal(x[L[s]].tensor(L), _expected_slice(raw, 0, s))

    B = Axis("B")
    non_contig = torch.arange(20, dtype=torch.int64).reshape(4, 5).transpose(0, 1)
    assert not non_contig.is_contiguous()
    x_nc = bind(non_contig, L, B)
    for s in extreme_slices:
        assert torch.equal(x_nc[L[s]].tensor(L, B), _expected_slice(non_contig, 0, s))


def test_getitem_slice_with_rename() -> None:
    B, L, H, L_pred = Axes("B L H L_pred")
    raw = torch.randn(8, 16, 4)
    x = bind(raw, B, L, H)
    shifted = x[L[:-1]:L_pred]
    assert shifted.shape == {B: 8, L_pred: 15, H: 4}
    assert torch.equal(shifted.tensor(B, L_pred, H), raw[:, :-1])
    rev = x[L[::-1]:L_pred]
    assert torch.equal(rev.tensor(B, L_pred, H), raw.flip(1))


def test_getitem_dunder_index_objects() -> None:
    class Idx:
        def __init__(self, value: int) -> None:
            self.value = value

        def __index__(self) -> int:
            return self.value

    B, L, L_sub = Axes("B L L_sub")
    raw = torch.arange(24, dtype=torch.int64).reshape(2, 12)
    x = bind(raw, B, L)

    rev = x[L[Idx(8) : Idx(2) : Idx(-2)]].tensor(B, L)
    assert torch.equal(rev, torch.tensor([[8, 6, 4], [20, 18, 16]], dtype=torch.int64))

    fwd = x[L[Idx(1) : Idx(7) : Idx(2)]:L_sub, B[-1]].tensor(L_sub)
    assert torch.equal(fwd, raw[-1, 1:7:2])

    with pytest.raises(ValueError):
        x[L[Idx(1) : Idx(5) : Idx(0)]]
    with pytest.raises(TypeError):
        x[B[Idx(-1)]]  # type: ignore[index]
    with pytest.raises(TypeError):
        x[B[torch.tensor(True)]]  # type: ignore[index]


def test_getitem_structural_mappings() -> None:
    B, H, L, S, D, E, G, D_out = Axes("B H L S D E G D_out")
    raw = torch.randn(2, 4, 3, 5)
    x = bind(raw, B, H, L, D)

    assert torch.equal(x[[H, D]:E].tensor(B, L, E), raw.permute(0, 2, 1, 3).reshape(2, 3, 20))
    assert torch.equal(x[(D, H):E].tensor(B, L, E), raw.permute(0, 2, 3, 1).reshape(2, 3, 20))
    assert torch.equal(x[Axes("H D"):E].tensor(B, L, E), raw.permute(0, 2, 1, 3).reshape(2, 3, 20))
    assert torch.equal(x[(L,):S].tensor(B, H, S, D), raw)
    assert torch.equal(x[[L]:S].tensor(B, H, S, D), raw)
    assert torch.equal(x[(H, D):H].tensor(B, L, H), raw.permute(0, 2, 1, 3).reshape(2, 3, 20))
    assert torch.equal(
        x[(H[1:3], D[::-1]):E].tensor(B, L, E),
        raw[:, 1:3, :, :].flip(3).permute(0, 2, 1, 3).reshape(2, 3, 10),
    )

    raw_e = torch.randn(2, 3, 20)
    y = bind(raw_e, B, L, E)
    assert torch.equal(y[E:{S: 20}].tensor(B, L, S), raw_e)
    assert torch.equal(y[E:{S: -1}].tensor(B, L, S), raw_e)
    assert torch.equal(y[E:{H: 4, D: -1}].tensor(B, L, H, D), raw_e.reshape(2, 3, 4, 5))
    assert torch.equal(y[E:{D: 5, H: 4}].tensor(B, L, D, H), raw_e.reshape(2, 3, 5, 4))
    assert torch.equal(y[E:{E: 4, D: -1}].tensor(B, L, E, D), raw_e.reshape(2, 3, 4, 5))
    assert torch.equal(y[E[4:16]:{H: 3, D: -1}].tensor(B, L, H, D), raw_e[:, :, 4:16].reshape(2, 3, 3, 4))
    assert torch.equal(
        y[E[::-2]:{H: 2, D: -1}].tensor(B, L, H, D),
        _expected_slice(raw_e, 2, slice(None, None, -2)).reshape(2, 3, 2, 5),
    )

    assert torch.equal(x[(H, D):{G: 2, D_out: -1}].tensor(B, L, G, D_out), raw.permute(0, 2, 1, 3).reshape(2, 3, 2, 10))
    assert torch.equal(
        x[(H[:2], D[::-1]):{G: 2, D_out: -1}].tensor(B, L, G, D_out),
        raw[:, :2, :, :].flip(3).permute(0, 2, 1, 3).reshape(2, 3, 2, 5),
    )


def test_getitem_order_equivalence() -> None:
    A, B, C, D, X, Y, H, L, S, G, D_out = Axes("A B C D X Y H L S G D_out")
    raw = torch.randn(2, 4, 3, 6)
    x = bind(raw, B, H, L, D)
    a = x[B[1], L[::-1]:S, (D, H[:2]):{G: 2, D_out: -1}]
    b = x[(D, H[:2]):{G: 2, D_out: -1}, B[1], L[::-1]:S]
    assert a.shape == b.shape == {S: 3, G: 2, D_out: 6}
    assert torch.equal(a.tensor(S, G, D_out), b.tensor(S, G, D_out))
    expected = raw[1, :2, :, :].flip(1).permute(1, 2, 0).reshape(3, 2, 6)
    assert torch.equal(a.tensor(S, G, D_out), expected)

    w = bind(torch.randn(2, 3, 4, 5), A, B, C, D)
    p = w[(A, C):X, (B, D):Y]
    q = w[(B, D):Y, (A, C):X]
    assert p.shape == q.shape == {X: 8, Y: 15}
    assert torch.equal(p.tensor(X, Y), q.tensor(X, Y))


def test_getitem_zero_length_mappings() -> None:
    B, H, D, E, G, D_out = Axes("B H D E G D_out")
    assert bind(torch.empty(2, 0, 3), B, H, D)[(H, D):E].shape == {B: 2, E: 0}
    assert bind(torch.empty(2, 0, 4), B, H, D)[(H, D):{G: 2, D_out: -1}].shape == {B: 2, G: 2, D_out: 0}

    empty_batch = bind(torch.empty(0, 12), B, E)
    assert empty_batch[E:{H: 3, D: -1}].shape == {B: 0, H: 3, D: 4}
    with pytest.raises(ValueError):
        empty_batch[E:{H: 3, D: 5}]

    zero_axis = bind(torch.empty(2, 0), B, E)
    assert zero_axis[E:{H: 3, D: -1}].shape == {B: 2, H: 3, D: 0}
    assert zero_axis[E:{H: 3, D: 0}].shape == {B: 2, H: 3, D: 0}
    with pytest.raises(ValueError):
        zero_axis[E:{H: 0, D: -1}]


def test_getitem_errors() -> None:
    B, L, H, D, E, S, L_pred = Axes("B L H D E S L_pred")
    x = bind(torch.randn(8, 16, 4), B, L, H)
    for bad_val in (
        slice(L, S, 1),
        slice(None, S),
        slice(L, None),
        slice(None, None),
        slice(L[0], L_pred),
        slice((L[0], H), E),
        slice((), E),
        slice([], E),
        (L[:2], L[3:]),
        slice((H, H), E),
        (slice((H, L), E), H[:2]),
        slice(E, S),
        slice(L, {}),
        slice(L, {S: 15}),
        slice(L, {H: -1, D: -1}),
        slice(L, {H: -2, D: 8}),
        slice(L, {H: 3, D: -1}),
        slice(L, {H: 3, D: 5}),
        slice(L, B),
        slice(L, {B: 4, D: -1}),
        (slice(L, D), slice(H, D)),
    ):
        with pytest.raises(ValueError):
            x[bad_val]  # type: ignore[index]
    for bad_type in (
        B[True],
        123,
        slice({L, H}, E),
        slice("LH", E),
        slice((L, 1), E),
        slice(L, [H, D]),
        slice(L, {"H": 4}),
        slice(L, {H: True, D: 16}),
    ):
        with pytest.raises(TypeError):
            x[bad_type]  # type: ignore[index]


def test_ax_singleton_dynamic_access_immutability_and_roundtrip() -> None:
    B, L, E = Axes("B L E")
    assert ax.B is B
    assert ax.L is L
    assert ax.E is E
    assert ax.C_in is Axis("C_in")
    assert ax.L_pred is Axis("L_pred")
    assert repr(ax) == "ax"
    assert not isinstance(ax, Axis)
    assert not hasattr(ax, "__dict__")

    for bad_attr in ("__wrapped__", "__iter__", "__getitem__", "__test__", "1B", "B-1", "B L", "B.L", ""):
        assert not hasattr(ax, bad_attr)
        assert getattr(ax, bad_attr, None) is None
        with pytest.raises(AttributeError):
            getattr(ax, bad_attr)

    with pytest.raises(AttributeError):
        ax.E = B  # type: ignore[misc]
    with pytest.raises(AttributeError):
        del ax.E  # type: ignore[misc]

    assert copy.copy(ax) is ax
    assert copy.deepcopy(ax) is ax
    assert pickle.loads(pickle.dumps(ax)) is ax


def test_with_axes_inplace_binding_descriptors_and_wrapped_chains() -> None:
    B, E, H, D, Out = Axes("B E H D Out")

    def raw_split(
        x: NamedTensor,
        n_heads: int,
        *,
        E: Axis = ax,
        H: Axis = ax,
        D: Axis = ax,
        keep: Axis = Out,
        scale: float = 1.0,
    ) -> tuple[NamedTensor, Axis, float]:
        return x[E: {H: n_heads, D: -1}], keep, scale

    decorated = with_axes(raw_split)
    assert decorated is raw_split
    assert raw_split.__kwdefaults__ == {"E": E, "H": H, "D": D, "keep": Out, "scale": 1.0}

    t = bind(torch.randn(2, 8), B, E)
    out, kept, scale = decorated(t, 2)
    assert out.shape == {B: 2, H: 2, D: 4}
    assert kept is Out and scale == 1.0
    assert decorated(t, 2, H=Out)[0].shape == {B: 2, Out: 2, D: 4}

    class Block:
        @with_axes
        def inst(self, x: NamedTensor, *, E: Axis = ax, H: Axis = ax, D: Axis = ax) -> NamedTensor:
            return x[E: {H: 2, D: -1}]

        @with_axes
        @staticmethod
        def stat_outer(x: NamedTensor, *, E: Axis = ax, Out: Axis = ax) -> NamedTensor:
            return x[E:Out]

        @staticmethod
        @with_axes
        def stat_inner(x: NamedTensor, *, E: Axis = ax, Out: Axis = ax) -> NamedTensor:
            return x[E:Out]

        @with_axes
        @classmethod
        def cls_outer(cls, x: NamedTensor, *, E: Axis = ax, Out: Axis = ax) -> tuple[type, NamedTensor]:
            return cls, x[E:Out]

        @classmethod
        @with_axes
        def cls_inner(cls, x: NamedTensor, *, E: Axis = ax, Out: Axis = ax) -> tuple[type, NamedTensor]:
            return cls, x[E:Out]

        @with_axes
        @staticmethod
        @torch.no_grad()
        def stat_nograd(x: NamedTensor, *, E: Axis = ax, Out: Axis = ax) -> NamedTensor:
            return x[E:Out]

    blk = Block()
    assert blk.inst(t).shape == {B: 2, H: 2, D: 4}
    assert Block.stat_outer(t).shape == {B: 2, Out: 8}
    assert Block.stat_inner(t).shape == {B: 2, Out: 8}
    assert Block.cls_outer(t)[0] is Block and Block.cls_outer(t)[1].shape == {B: 2, Out: 8}
    assert Block.cls_inner(t)[0] is Block and Block.cls_inner(t)[1].shape == {B: 2, Out: 8}
    assert Block.stat_nograd(t).shape == {B: 2, Out: 8}

    @with_axes
    @torch.no_grad()
    def nograd_outer(x: NamedTensor, *, E: Axis = ax, Out: Axis = ax) -> NamedTensor:
        return x[E:Out]

    @torch.no_grad()
    @with_axes
    def nograd_inner(x: NamedTensor, *, E: Axis = ax, Out: Axis = ax) -> NamedTensor:
        return x[E:Out]

    class CallableWrapper:
        def __init__(self, fn: object) -> None:
            self.__wrapped__ = fn

        def __call__(self, *args: object, **kwargs: object) -> object:
            return self.__wrapped__(*args, **kwargs)  # type: ignore[operator]

    def custom_wrap(fn: object) -> CallableWrapper:
        return CallableWrapper(fn)

    @with_axes
    @custom_wrap
    def custom_wrapped(x: NamedTensor, *, E: Axis = ax, Out: Axis = ax) -> NamedTensor:
        return x[E:Out]

    def passthrough(fn: object) -> object:
        @functools.wraps(fn)  # type: ignore[arg-type]
        def inner(*args: object, **kwargs: object) -> object:
            return fn(*args, **kwargs)  # type: ignore[operator]

        return inner

    @with_axes
    @passthrough
    def wraps_outer(x: NamedTensor, *, E: Axis = ax, Out: Axis = ax) -> NamedTensor:
        return x[E:Out]

    assert nograd_outer(t).shape == {B: 2, Out: 8}
    assert nograd_inner(t).shape == {B: 2, Out: 8}
    assert custom_wrapped(t).shape == {B: 2, Out: 8}  # type: ignore[union-attr]
    assert wraps_outer(t).shape == {B: 2, Out: 8}  # type: ignore[operator]


def test_with_axes_validation_errors() -> None:
    with pytest.raises(ValueError, match="keyword-only"):
        @with_axes
        def bad_pos(x: NamedTensor, E: Axis = ax) -> NamedTensor:
            return x

    with pytest.raises(ValueError, match="keyword-only"):
        @with_axes
        @staticmethod
        def bad_static(x: NamedTensor, E: Axis = ax) -> NamedTensor:
            return x

    with pytest.raises(ValueError, match="keyword-only"):
        @with_axes
        @torch.no_grad()
        def bad_wrapped(x: NamedTensor, E: Axis = ax) -> NamedTensor:
            return x

    class NotAFunction:
        pass

    for bad_target in (NotAFunction, 123, ax, len):
        with pytest.raises(TypeError):
            with_axes(bad_target)  # type: ignore[arg-type]


def test_forgotten_with_axes_sentinel_rejected_across_apis() -> None:
    B, L, E = Axes("B L E")
    raw1 = torch.randn(4)
    raw2 = torch.randn(2, 4)
    x = bind(raw2, B, E)
    y = bind(raw2, B, E)

    def forgot_decorator(t: torch.Tensor, *, E: Axis = ax) -> NamedTensor:
        return bind(t, E)

    with pytest.raises(TypeError, match="ax"):
        forgot_decorator(raw1)
    with pytest.raises(TypeError, match="ax"):
        bind(raw2, B, ax)
    with pytest.raises(TypeError, match="ax"):
        NamedTensor(raw2, [B, ax])
    with pytest.raises(TypeError, match="ax"):
        x.tensor(ax)
    with pytest.raises(TypeError, match="ax"):
        x.tensor(B, ax)
    with pytest.raises(TypeError):
        bind(raw2, "BE")  # type: ignore[arg-type]

    pool_had_name = "name" in _AXIS_POOL
    with pytest.raises(TypeError, match="ax"):
        AxisPair(B, ax)
    assert ("name" in _AXIS_POOL) == pool_had_name
    assert all(isinstance(k, str) for k in _AXIS_POOL)

    with pytest.raises(TypeError):
        _ = ax & B
    with pytest.raises(TypeError):
        _ = B & ax
    with pytest.raises(TypeError):
        _ = ax[0]  # type: ignore[index]
    with pytest.raises(TypeError, match="ax"):
        _ = x[ax:L]
    with pytest.raises(TypeError, match="ax"):
        _ = x[E:ax]
    with pytest.raises(TypeError, match="ax"):
        _ = x[E:{ax: 2, L: -1}]

    with pytest.raises(TypeError):
        x.via(nn.Linear(4, 4), by=ax)
    with pytest.raises(TypeError):
        x.via(nn.Linear(4, 4), by=E, to=ax)
    with pytest.raises(TypeError, match="ax"):
        x.via(nn.Linear(4, 4), by=E, to=[ax])

    with pytest.raises(TypeError):
        x.apply(F.softmax, on=ax)
    with pytest.raises(TypeError, match="ax"):
        x.apply(F.softmax, on=E, to=ax)
    with pytest.raises(TypeError, match="ax"):
        cat(x, y, on=E, to=ax)
    with pytest.raises(TypeError, match="ax"):
        stack(x, y, to=ax)
    with pytest.raises(TypeError):
        contract(x, y, over=ax)
    with pytest.raises(TypeError, match="ax"):
        contract(x, y, over=[ax])
    with pytest.raises(ValueError):
        x.unbind(ax)
    with pytest.raises(ValueError):
        unbind(x, ax)
    with pytest.raises(ValueError):
        cat(x, y, on=ax)
