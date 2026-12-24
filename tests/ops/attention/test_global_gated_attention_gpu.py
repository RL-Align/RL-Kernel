# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GPU tests for Muse Glimmer global gated attention (RFC #501 F4).

Contract ``rlkernel.museglimmer.gated_attention.v1`` (docs/contracts/global-gated-attention.md):

* accuracy of the forward and of all four gradients against an FP64 reference evaluated on the
  candidate's own BF16 inputs (contract section 9);
* CUDA == Triton, byte for byte, for every output and gradient;
* batch invariance, sequence-split invariance (training == chunked prefill == decode over a
  shuffled paged cache), repeatability, edge cases and fail-closed behaviour.

Byte comparisons use integer views, so ``-0.0`` and ``+0.0`` are distinguished.
"""

from __future__ import annotations

import pytest
import torch

from rl_engine.contracts.operators import gated_attention as contract
from rl_engine.ops.attention import gated_attention as ops
from rl_engine.reference.attention import gated_attention as ref

DEV = "cuda"


def _has_triton() -> bool:
    try:
        from rl_engine.backends.shared.triton.attention import gated_attention as impl
    except Exception:  # pragma: no cover - import errors mean the backend is absent
        return False
    return bool(impl._TRITON_AVAILABLE)


def _has_cuda_ext() -> bool:
    try:
        from rl_engine.backends.extension import _C
    except Exception:  # pragma: no cover
        return False
    return _C is not None and hasattr(_C, "gated_attention_forward")


GPU = torch.cuda.is_available() and torch.version.hip is None
pytestmark = pytest.mark.skipif(not GPU, reason="needs an NVIDIA GPU")
BACKENDS = [
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not _has_cuda_ext(), reason="rl_engine._C lacks F4")
    ),
    pytest.param("triton", marks=pytest.mark.skipif(not _has_triton(), reason="no Triton")),
]
both_backends = pytest.mark.skipif(
    not (_has_cuda_ext() and _has_triton()), reason="needs both strict backends"
)


def _bits(x: torch.Tensor) -> torch.Tensor:
    return x.view(torch.int16) if x.element_size() == 2 else x.view(torch.int32)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and bool(torch.equal(_bits(a), _bits(b)))


def _inputs(lengths, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    total = sum(lengths)
    q = torch.randn(total, 32, 128, generator=g, device=DEV)
    # F2 output format: weightless RMSNorm, then Q * 3.87.
    q = (q / q.pow(2).mean(-1, keepdim=True).sqrt() * 3.87).to(torch.bfloat16)
    k = torch.randn(total, 2, 128, generator=g, device=DEV)
    k = (k / k.pow(2).mean(-1, keepdim=True).sqrt()).to(torch.bfloat16)
    v = torch.randn(total, 2, 128, generator=g, device=DEV).to(torch.bfloat16)
    gate = (torch.randn(total, 4096, generator=g, device=DEV) * 2).to(torch.bfloat16)
    dy = torch.randn(total, 4096, generator=g, device=DEV).to(torch.bfloat16)
    cu = torch.tensor(
        [0, *torch.tensor(lengths, dtype=torch.long).cumsum(0).tolist()],
        dtype=torch.int32,
        device=DEV,
    )
    return q, k, v, gate, dy, cu


def _train(backend, q, k, v, gate, dy, cu, max_len):
    leaves = [t.clone().requires_grad_() for t in (q, k, v, gate)]
    y = ops.global_gated_attention(*leaves, cu, max_len, backend=backend)
    y.backward(dy)
    fwd = ops.global_gated_attention_forward(
        q, k, v, gate, cu, max_len, backend=backend, save_aux=True
    )
    return {
        "y": y.detach(),
        "ob": fwd.ob,
        "lse2": fwd.lse2,
        "dq": leaves[0].grad,
        "dk": leaves[1].grad,
        "dv": leaves[2].grad,
        "dgate": leaves[3].grad,
    }


def _reference(q, k, v, gate, dy, cu):
    leaves = [t.double().requires_grad_() for t in (q, k, v, gate)]
    y = ref.gated_attention_fp64(*leaves, cu)
    y.backward(dy.double())
    return {
        "y": y.detach(),
        "dq": leaves[0].grad,
        "dk": leaves[1].grad,
        "dv": leaves[2].grad,
        "dgate": leaves[3].grad,
    }


def _eager(q, k, v, gate, dy, cu):
    leaves = [t.clone().requires_grad_() for t in (q, k, v, gate)]
    y = ref.gated_attention_eager_bf16(*leaves, cu)
    y.backward(dy)
    return {
        "y": y.detach(),
        "dq": leaves[0].grad,
        "dk": leaves[1].grad,
        "dv": leaves[2].grad,
        "dgate": leaves[3].grad,
    }


HEADS = {"y": 32, "dq": 32, "dk": 2, "dv": 2, "dgate": 32}
ACCURACY_SHAPES = [[1], [2, 3], [64], [65, 127, 1], [513, 40], [1100], [2048]]


def _elementwise_failures(c, r):
    err = (c.double() - r).abs()
    return int((err > ref.ATTENTION_BF16_ATOL + ref.ATTENTION_BF16_RTOL * r.abs()).sum())


def _worst(c, r, cu, heads, floor_fraction):
    values = ref.normalized_errors(c, r, cu, heads, floor_fraction=floor_fraction)
    return max((v for *_, v in values if v is not None), default=0.0)


# ------------------------------------------------------------------ accuracy


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("lengths", ACCURACY_SHAPES, ids=str)
def test_accuracy_against_fp64(backend, lengths):
    """Check the raw and floored criteria in contract sections 9.1 and 9.3."""

    q, k, v, gate, dy, cu = _inputs(lengths, seed=sum(lengths))
    got = _train(backend, q, k, v, gate, dy, cu, max(lengths))
    want = _reference(q, k, v, gate, dy, cu)
    eager = _eager(q, k, v, gate, dy, cu)
    failures, detail = set(), {}
    for name in ("y", "dq", "dk", "dv", "dgate"):
        assert torch.isfinite(got[name].float()).all(), name
        fails = _elementwise_failures(got[name], want[name])
        raw = _worst(got[name], want[name], cu, HEADS[name], 0.0)
        floored = _worst(got[name], want[name], cu, HEADS[name], contract.FLOOR_FRACTION)
        detail[name] = dict(elementwise_failures=fails, raw=raw, floored=floored)
        if fails:
            failures.add((name, "elementwise"))
        if raw > contract.TAU[name]:
            failures.add((name, "normalized"))
        # Section 9.3 also gates dQ with a floor on the denominator.
        assert fails <= _elementwise_failures(eager[name], want[name]), (name, detail[name])
        if floored > contract.TAU_FLOORED[name]:
            failures.add((name, "floored"))
    assert not failures, (sorted(failures), detail)


# ------------------------------------------------------------------ CUDA == Triton


@both_backends
@pytest.mark.parametrize(
    "lengths", [[1], [2, 3], [64], [65, 127, 1], [513, 40], [1100], [2048], [7, 0, 300]], ids=str
)
def test_cuda_equals_triton(lengths):
    q, k, v, gate, dy, cu = _inputs(lengths, seed=7 + len(lengths))
    a = _train("cuda", q, k, v, gate, dy, cu, max(lengths))
    b = _train("triton", q, k, v, gate, dy, cu, max(lengths))
    for name in a:
        assert _same(a[name], b[name]), name


@pytest.mark.parametrize("backend", BACKENDS)
def test_kv_gradient_reduction_order(backend):
    """Exercise the tree through both public backward paths without using either as oracle."""
    # Uniform causal probabilities, gate = 1/2. At key 0 each active row contributes
    # dy / (2 * (i + 1)) to dV and, before scaling, dK: V0 = -V1 makes the mean dP zero.
    # L=24 gives chunks of three rows. All large terms have power-of-two denominators.
    large = 2**28
    tiny = 2**-8
    cases = [
        # (row, Q head, contribution). Combining groups first would give 2.
        [(1, 0, large), (3, 0, 1), (1, 4, -large), (3, 4, 1)],
        # A left fold over groups would give 1.
        [(1, 0, large), (1, 4, 1), (1, 8, -large), (1, 12, 1)],
        # A left fold over chunks would retain the last small contribution.
        [(1, 0, large), (15, 0, -large), (23, 0, 1)],
        # Rounding the group root to BF16 would lose the residual.
        [(1, 0, 1), (1, 1, tiny), (1, 4, -1)],
    ]
    length = 24
    q, k, v, gate, dy, cu = _inputs([length] * len(cases))
    for x in (q, k, v, gate, dy):
        x.zero_()
    q[:, :, 0] = 1
    v[::length, 0, 0] = 1
    v[1::length, 0, 0] = -1
    for seq, terms in enumerate(cases):
        for row, head, value in terms:
            dy[seq * length + row, head * 128] = 2 * (row + 1) * value
    got = _train(backend, q, k, v, gate, dy, cu, length)
    roots = torch.tensor([0, 0, 0, tiny], device=DEV, dtype=torch.float32)
    assert _same(got["dv"][::length, 0, 0], roots.bfloat16())
    assert _same(got["dk"][::length, 0, 0], (roots * contract.SM_SCALE).bfloat16())


# ------------------------------------------------------------------ invariance


@pytest.mark.parametrize("backend", BACKENDS)
def test_batch_invariance(backend):
    length = 777
    q, k, v, gate, dy, cu = _inputs([length], seed=3)
    alone = _train(backend, q, k, v, gate, dy, cu, length)
    for others, slot in (([5], 1), ([64, 1, 300], 2), ([3] * 15, 7)):
        oq, ok, ov, og, ody, _ = _inputs(others, seed=len(others))
        pieces = list(range(len(others) + 1))
        lengths, starts, cat = [], [], {n: [] for n in ("q", "k", "v", "g", "dy")}
        off_other = 0
        for i in pieces:
            if i == slot:
                src = (q, k, v, gate, dy)
                n = length
                a = 0
            else:
                n = others[off_other]
                a = sum(others[:off_other])
                off_other += 1
                src = (oq, ok, ov, og, ody)
            starts.append(sum(lengths))
            lengths.append(n)
            for key, t in zip(("q", "k", "v", "g", "dy"), src, strict=True):
                cat[key].append(t[a : a + n] if t is not q else t)
        packed = [torch.cat(cat[key]) for key in ("q", "k", "v", "g", "dy")]
        cup = torch.tensor(
            [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device=DEV
        )
        res = _train(backend, *packed, cup, max(lengths))
        s = starts[slot]
        for name in ("y", "ob", "dq", "dk", "dv", "dgate"):
            assert _same(res[name][s : s + length], alone[name]), (name, others)
        assert _same(res["lse2"][:, s : s + length], alone["lse2"])


def _paged_setup(backend, k, v, length, seed):
    pages = (length + 15) // 16 + 4
    perm = torch.randperm(
        pages, device=DEV, generator=torch.Generator(device=DEV).manual_seed(seed)
    )
    perm = perm.to(torch.int32)
    k_cache = torch.zeros(pages, 16, 2, 128, dtype=torch.bfloat16, device=DEV)
    v_cache = torch.zeros_like(k_cache)
    pos = torch.arange(length, device=DEV)
    slots = (perm.long()[pos // 16] * 16 + pos % 16).contiguous()
    ops.write_kv_cache(k, v, k_cache, v_cache, slots, backend=backend)
    return k_cache, v_cache, perm[None].contiguous()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("length", [1100, 2048, 2049])
def test_training_prefill_decode_agree(backend, length):
    # Four visible chunks distinguish the ascending merge from a balanced tree.
    q, k, v, gate, _, cu = _inputs([length], seed=11)
    train = ops.global_gated_attention_forward(q, k, v, gate, cu, length, backend=backend).y
    k_cache, v_cache, table = _paged_setup(backend, k, v, length, seed=5)
    one = torch.tensor([0, 1], dtype=torch.int32, device=DEV)
    for splits in (
        [0, 1, 63, 64, 65, 511, 512, 513, 700, length],
        [0, 512, 1024, length],
        [0, 1023, 1025, length],
    ):
        out = torch.empty_like(train)
        for a, b in zip(splits, splits[1:], strict=False):
            out[a:b] = ops.global_gated_attention_paged(
                q[a:b].contiguous(),
                gate[a:b].contiguous(),
                k_cache,
                v_cache,
                cu_seqlens_q=torch.tensor([0, b - a], dtype=torch.int32, device=DEV),
                block_table=table,
                seq_lens=torch.tensor([b], dtype=torch.int32, device=DEV),
                max_seqlen_q=b - a,
                backend=backend,
            )
        assert _same(out, train), splits
    for i in (0, 1, 63, 64, 511, 512, 513, 1023, 1024, length - 1):
        out = ops.global_gated_attention_paged(
            q[i : i + 1].contiguous(),
            gate[i : i + 1].contiguous(),
            k_cache,
            v_cache,
            cu_seqlens_q=one,
            block_table=table,
            seq_lens=torch.tensor([i + 1], dtype=torch.int32, device=DEV),
            max_seqlen_q=1,
            backend=backend,
        )
        assert _same(out, train[i : i + 1]), i
    # Batched decode over several positions of the same cache, both schedules.
    rows = torch.tensor([0, 63, 511, 512, 1023, length - 1], device=DEV)
    for schedule in ("split", "monolithic"):
        out = ops.global_gated_attention_paged(
            q[rows].contiguous(),
            gate[rows].contiguous(),
            k_cache,
            v_cache,
            cu_seqlens_q=torch.arange(rows.numel() + 1, dtype=torch.int32, device=DEV),
            block_table=table.expand(rows.numel(), -1).contiguous(),
            seq_lens=(rows + 1).to(torch.int32),
            max_seqlen_q=1,
            backend=backend,
            schedule=schedule,
        )
        assert _same(out, train[rows]), schedule


@pytest.mark.parametrize("backend", BACKENDS)
def test_zero_sign_does_not_depend_on_the_role(backend):
    """V channels of exact ``-0.0`` give exactly zero outputs whose sign must not depend on
    whether masked keys behind the row are present (training) or absent (decode)."""

    length = 200
    q, k, v, gate, _, cu = _inputs([length], seed=13)
    v[:, :, :8] = -0.0
    v[100:, :, :8] = -1.0  # keys a decode row at position < 100 never loads
    train = ops.global_gated_attention_forward(q, k, v, gate, cu, length, backend=backend).y
    k_cache, v_cache, table = _paged_setup(backend, k, v, length, seed=9)
    for i in (0, 5, 63, 99):
        out = ops.global_gated_attention_paged(
            q[i : i + 1].contiguous(),
            gate[i : i + 1].contiguous(),
            k_cache,
            v_cache,
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=DEV),
            block_table=table,
            seq_lens=torch.tensor([i + 1], dtype=torch.int32, device=DEV),
            max_seqlen_q=1,
            backend=backend,
        )
        assert _same(out, train[i : i + 1]), i
    assert (_bits(train[:100].view(100, 32, 128)[:, :, :8]) == 0).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_repeatable(backend):
    q, k, v, gate, dy, cu = _inputs([300, 900], seed=17)
    first = _train(backend, q, k, v, gate, dy, cu, 900)
    for _ in range(2):
        again = _train(backend, q, k, v, gate, dy, cu, 900)
        for name in first:
            assert _same(first[name], again[name]), name


# ------------------------------------------------------------------ edges and fail-closed


@pytest.mark.parametrize("backend", BACKENDS)
def test_empty_inputs_and_empty_sequences(backend):
    q, k, v, gate, dy, cu = _inputs([0])
    assert ops.global_gated_attention_forward(q, k, v, gate, cu, 1, backend=backend).y.numel() == 0
    q, k, v, gate, dy, cu = _inputs([0, 5, 0, 3, 0], seed=2)
    got = _train(backend, q, k, v, gate, dy, cu, 5)
    alone = _train(
        backend,
        *[t[:5] for t in (q, k, v, gate, dy)],
        torch.tensor([0, 5], dtype=torch.int32, device=DEV),
        5,
    )
    assert _same(got["y"][:5], alone["y"]) and _same(got["dk"][:5], alone["dk"])
    for t in got.values():
        assert not torch.isnan(t.float()).any()


@pytest.mark.parametrize("backend", BACKENDS)
def test_extreme_gate_values(backend):
    q, k, v, gate, dy, cu = _inputs([70], seed=21)
    gate[:, :4] = float("inf")
    gate[:, 4:8] = float("-inf")
    gate[:, 8:12] = 1e4
    gate[:, 12:16] = -1e4
    got = _train(backend, q, k, v, gate, dy, cu, 70)
    attn, y = got["ob"], got["y"]
    assert _same(y[:, :4], attn[:, :4])  # sigmoid(+inf) = 1
    assert (_bits(y[:, 4:8]) == 0).all() or (y[:, 4:8] == 0).all()
    assert (y[:, 12:16] == 0).all()
    assert _same(y[:, 8:12], attn[:, 8:12])
    assert torch.isfinite(got["dq"].float()).all() and torch.isfinite(got["dgate"].float()).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_fail_closed_on_gpu(backend):
    q, k, v, gate, dy, cu = _inputs([4])
    with pytest.raises(ValueError, match="BF16"):
        ops.global_gated_attention_forward(q.half(), k, v, gate, cu, 4, backend=backend)
    with pytest.raises(ValueError, match="page size"):
        ops.global_gated_attention_paged(
            q[:1],
            gate[:1],
            torch.zeros(2, 32, 2, 128, dtype=torch.bfloat16, device=DEV),
            torch.zeros(2, 32, 2, 128, dtype=torch.bfloat16, device=DEV),
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=DEV),
            block_table=torch.zeros(1, 1, dtype=torch.int32, device=DEV),
            seq_lens=torch.tensor([1], dtype=torch.int32, device=DEV),
            max_seqlen_q=1,
            backend=backend,
        )
    with pytest.raises(ValueError, match="single-token"):
        k_cache, v_cache, table = _paged_setup(backend, k, v, 4, seed=1)
        ops.global_gated_attention_paged(
            q[:2].contiguous(),
            gate[:2].contiguous(),
            k_cache,
            v_cache,
            cu_seqlens_q=torch.tensor([0, 2], dtype=torch.int32, device=DEV),
            block_table=table,
            seq_lens=torch.tensor([2], dtype=torch.int32, device=DEV),
            max_seqlen_q=2,
            backend=backend,
            schedule="split",
        )


def test_missing_cuda_symbol_fails_closed(monkeypatch):
    from rl_engine.backends import extension

    class Stub:
        pass

    monkeypatch.setattr(extension, "_C", Stub())
    q, k, v, gate, dy, cu = _inputs([4])
    with pytest.raises(RuntimeError, match="extension is unavailable"):
        ops.global_gated_attention_forward(q, k, v, gate, cu, 4, backend="cuda")


def test_registry_dispatch_is_strict():
    from rl_engine.runtime.registry import kernel_registry

    op = kernel_registry.get_op("global_gated_attention", device="cuda")
    assert type(op).__name__ == "CudaGlobalGatedAttentionOp"
    assert kernel_registry.get_op("global_gated_attention", device="cpu").__class__.__name__ == (
        "NativeGlobalGatedAttentionOp"
    )


@pytest.mark.parametrize("backend", BACKENDS)
def test_cache_destinations_and_gradients(backend):
    q, k, v, gate, _, cu = _inputs([2])
    cache = torch.zeros(3, 16, 2, 128, dtype=k.dtype, device=DEV)
    kc, vc = cache[:1], cache[1:2]
    for slots, error in (([0, 0], "duplicate"), ([0, 16], "outside")):
        with pytest.raises(ValueError, match=error):
            ops.write_kv_cache(k, v, kc, vc, torch.tensor(slots, device=DEV), backend=backend)
    live = torch.tensor([7, 0], device=DEV)
    with pytest.raises(ValueError, match="overlap"):
        ops.write_kv_cache(k, v, cache[:2], cache[1:], live, backend=backend)
    with pytest.raises(ValueError, match="overlap"):
        ops.write_kv_cache(kc[0, :2], v, kc, vc, live, backend=backend)
    with pytest.raises(RuntimeError, match="autograd"):
        ops.write_kv_cache(k.requires_grad_(), v, kc, vc, live, backend=backend)
    with torch.no_grad():
        ops.write_kv_cache(k, v, kc, vc, torch.tensor([-1, -1], device=DEV), backend=backend)
        assert not cache.any()
        ops.write_kv_cache(k, v, kc, vc, live, backend=backend)
        assert _same(kc[0, live], k) and _same(vc[0, live], v)
        y = ops.global_gated_attention_paged(
            q.requires_grad_(),
            gate,
            kc,
            vc,
            cu_seqlens_q=cu,
            block_table=torch.zeros((1, 1), device=DEV, dtype=torch.int32),
            seq_lens=cu[1:],
            max_seqlen_q=2,
            backend=backend,
        )
        assert y.shape == (2, 4096) and not y.requires_grad


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("batch", [8191, 8192])
def test_backward_many_empty_sequences(backend, batch):
    # Just one live row at the end, exercising grid.z without a large workspace.
    q, k, v, gate, dy, cu = _inputs([1])
    packed = torch.zeros(batch + 1, dtype=cu.dtype, device=DEV)
    packed[-1] = 1
    alone = _train(backend, q, k, v, gate, dy, cu, 1)
    many = _train(backend, q, k, v, gate, dy, packed, 1)
    for name in alone:
        assert _same(many[name], alone[name]), name


@pytest.mark.skipif(not _has_cuda_ext(), reason="rl_engine._C lacks F4")
def test_cuda_rejects_misaligned_contiguous_views():
    def shifted(t, offset=1):
        buf = t.new_empty(t.numel() + offset)
        view = buf[offset:].view_as(t)
        assert view.is_contiguous() and view.data_ptr() % 16 != 0
        return view.copy_(t)

    q, k, v, gate, _, cu = _inputs([2])
    for index, alignment in ((0, 4), (1, 16), (2, 16), (3, 4)):
        args = [q, k, v, gate]
        args[index] = shifted(args[index])
        with pytest.raises(RuntimeError, match=f"{alignment}-byte aligned"):
            ops.global_gated_attention_forward(*args, cu, 2, backend="cuda")
    with pytest.raises(RuntimeError, match="16-byte aligned"):
        ops.global_gated_attention(
            shifted(q, 2).requires_grad_(), k, v, gate, cu, 2, backend="cuda"
        )
    cache = k.new_zeros((1, 16, 2, 128))
    for index in range(4):
        args = [k, v, cache, cache.clone()]
        args[index] = shifted(args[index])
        with pytest.raises(RuntimeError, match="16-byte aligned"):
            ops.write_kv_cache(*args, torch.arange(2, device=DEV), backend="cuda")


@pytest.mark.skipif(not _has_triton(), reason="needs Triton")
def test_large_element_offsets_without_allocating_large_buffers():
    import triton
    import triton.language as tl

    from rl_engine.backends.shared.triton.attention.gated_attention import _offset, _page_offset

    @triton.jit
    def offsets(out, train_stride, decode_stride, seq, table_stride):
        tl.store(out, _offset(7, train_stride))
        tl.store(out + 1, _offset(128, decode_stride))
        tl.store(out + 2, _page_offset(seq, table_stride))

    out = torch.empty(3, device=DEV, dtype=torch.int64)
    offsets[(1,)](out, 300000 * 4 * 2 * 128, 4096 * 32 * 128, 32768, 65536)
    assert out.tolist() == [2150400000, 2147483648, 2147483648]


@both_backends
@pytest.mark.parametrize(
    "lengths,seed", [([2], 49), ([2], 67), ([2], 91), ([2], 495), ([2, 3], 49)]
)
def test_nearly_equal_key_gradients(lengths, seed):
    # On H20, discarding the low part of dO can even reverse the sign of dP1 - dP0.
    xs = _inputs(lengths, seed=seed)
    want = _reference(*xs)
    cuda = _train("cuda", *xs, max(lengths))
    triton = _train("triton", *xs, max(lengths))
    for name in cuda:
        assert _same(cuda[name], triton[name]), name
    for name, heads in HEADS.items():
        verdict = ref.judge_tensor(name, cuda[name], want[name], xs[-1], heads, contract.TAU[name])
        assert verdict.ok, verdict


@pytest.mark.parametrize("backend", BACKENDS)
def test_dominant_key_gradient(backend):
    # A two-token row has a probability of ~0.9999995 on H20. Forming dP - sum(p*dP)
    # directly lost the small tail and gave a relative dQ error of 4.26 in head 12.
    xs = _inputs([2, 3], seed=2)
    got = _train(backend, *xs, 3)
    want = _reference(*xs)
    for name in ("dq", "dk"):
        verdict = ref.judge_tensor(
            name, got[name], want[name], xs[-1], HEADS[name], contract.TAU[name]
        )
        assert verdict.ok, verdict


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("bad_page", [-1, 3])
def test_paged_checks_only_the_live_prefix(backend, bad_page):
    q, k, v, gate, _, _ = _inputs([48])
    kc, vc = (x.view(3, 16, 2, 128) for x in (k, v))
    table = torch.tensor([[0, bad_page, -1], [2, 0, 1]], device=DEV, dtype=torch.int32)
    # Empty query rows make the token -> sequence map nontrivial.
    cu = torch.tensor([0, 0, 1], device=DEV, dtype=torch.int32)
    lens = torch.tensor([16, 33], device=DEV, dtype=torch.int32)

    def run():
        return ops.global_gated_attention_paged(
            q[:1],
            gate[:1],
            kc,
            vc,
            cu_seqlens_q=cu,
            block_table=table,
            seq_lens=lens,
            max_seqlen_q=1,
            backend=backend,
        )

    expected = run()
    table[0, 1] = 1
    assert _same(expected, run())
    table[0, 1] = bad_page
    lens[0] = 17
    with pytest.raises(ValueError, match="outside"):
        run()
    lens[0] = 0
    table[1, 2] = bad_page
    with pytest.raises(ValueError, match="outside"):
        run()
    lens[1] = torch.iinfo(torch.int32).max
    with pytest.raises(ValueError, match="fit the block"):
        run()


@pytest.mark.parametrize("backend", BACKENDS)
def test_split_decode_reuses_workspace_with_empty_rows(backend, monkeypatch):
    q, k, v, gate, _, _ = _inputs([2049], seed=37)
    kc, vc, table = _paged_setup(backend, k, v, 2049, seed=5)
    lengths = [2049, 2049, 17, 1, 2048, 519, 7, 2049]
    cu = [0, 0, 1, 2, 3, 3, 4, 5, 5]
    kwargs = dict(
        cu_seqlens_q=torch.tensor(cu, device=DEV, dtype=torch.int32),
        seq_lens=torch.tensor(lengths, device=DEV, dtype=torch.int32),
        block_table=table.expand(len(lengths), -1).contiguous(),
        max_seqlen_q=1,
        backend=backend,
    )
    args = q[:5], gate[:5], kc, vc
    reference = ops.global_gated_attention_paged(*args, schedule="monolithic", **kwargs)
    monkeypatch.setattr(ops, "_MAX_SPLIT_PARTIALS", 5)
    for schedule in ("auto", "split"):
        assert _same(
            ops.global_gated_attention_paged(*args, schedule=schedule, **kwargs), reference
        )
    with ops.paged_attention_step(num_pages=len(kc), **kwargs) as step:
        assert _same(
            ops.global_gated_attention_paged(*args, metadata=step, backend=backend), reference
        )


@pytest.mark.parametrize("backend", BACKENDS)
@torch.inference_mode()
def test_paged_step_snapshot_and_lifetime(backend):
    q, k, v, g, _, cu = _inputs([513], seed=7)
    kc, vc, table = _paged_setup(backend, k, v, 513, seed=5)
    args = q[-1:], g[-1:], kc, vc
    raw = dict(
        cu_seqlens_q=cu.new_tensor([0, 1]), seq_lens=cu[1:], block_table=table, max_seqlen_q=1
    )
    ref = ops.global_gated_attention_paged(*args, backend=backend, **raw)
    with ops.paged_attention_step(num_pages=len(kc), backend=backend, **raw) as step:
        call = dict(backend=backend, metadata=step)
        # Inference tensors have no version counter. Source updates must not reach a layer.
        table.fill_(-1)
        cu.zero_()
        raw["cu_seqlens_q"].zero_()
        assert _same(ops.global_gated_attention_paged(*args, **call), ref)
        with pytest.raises(ValueError, match="mix"):
            ops.global_gated_attention_paged(*args, **call, **raw)
        with pytest.raises(ValueError, match="capacity"):
            ops.global_gated_attention_paged(*args[:2], kc[:-1], vc[:-1], **call)
        with pytest.raises(ValueError, match="token count"):
            ops.global_gated_attention_paged(q[:2], g[:2], kc, vc, **call)
        with pytest.raises(ValueError, match="backend"):
            ops.global_gated_attention_paged(
                *args, metadata=step, backend="cuda" if backend == "triton" else "triton"
            )
    with pytest.raises(ValueError, match="active"):
        ops.global_gated_attention_paged(*args, **call)
    raw["cu_seqlens_q"][1] = 1
    cu[1] = 513
    with (
        pytest.raises(ValueError, match="outside"),
        ops.paged_attention_step(num_pages=len(kc), backend=backend, **raw),
    ):
        pass


@pytest.mark.parametrize("backend", BACKENDS)
def test_paged_step_decode_capture(backend):
    q, k, v, g, _, cu = _inputs([513], seed=7)
    kc, vc, table = _paged_setup(backend, k, v, 513, seed=5)
    args = q[-1:], g[-1:], kc, vc
    raw = dict(
        cu_seqlens_q=cu.new_tensor([0, 1]),
        seq_lens=cu[1:],
        block_table=table,
        max_seqlen_q=1,
        backend=backend,
    )
    ref = ops.global_gated_attention_paged(*args, **raw)
    # Only capture reads for this fixed snapshot. Preparation itself synchronizes.
    with ops.paged_attention_step(num_pages=len(kc), **raw) as step:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = ops.global_gated_attention_paged(*args, backend=backend, metadata=step)
        y.fill_(7)
        graph.replay()
        assert _same(y, ref)
        vc.neg_()
        graph.replay()
        assert _same(y, ops.global_gated_attention_paged(*args, **raw))


@pytest.mark.parametrize("backend", BACKENDS)
def test_paged_rejects_unsupported_device_before_validation(backend, monkeypatch):
    q, k, v, gate, _, cu = _inputs([1])
    kc, vc, table = _paged_setup(backend, k, v, 1, seed=3)
    table[0, 0] = -1
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    with pytest.raises(ValueError, match="SM80"):
        ops.global_gated_attention_paged(
            q,
            gate,
            kc,
            vc,
            cu_seqlens_q=cu,
            block_table=table,
            seq_lens=cu[1:],
            max_seqlen_q=1,
            backend=backend,
        )


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs a non-current GPU")
@pytest.mark.parametrize("backend", BACKENDS)
def test_paged_uses_input_device(backend):
    current = torch.cuda.current_device()
    other = (current + 1) % torch.cuda.device_count()
    with torch.cuda.device(other):
        q, k, v, gate, _, cu = _inputs([1])
        kc, vc, table = _paged_setup(backend, k, v, 1, seed=3)
        want = ops.global_gated_attention_forward(q, k, v, gate, cu, 1, backend=backend).y
    raw = dict(cu_seqlens_q=cu, block_table=table, seq_lens=cu[1:], max_seqlen_q=1, backend=backend)
    args = (q, gate, kc, vc)
    got = ops.global_gated_attention_paged(*args, **raw)
    with ops.paged_attention_step(num_pages=len(kc), **raw) as step:
        hit = ops.global_gated_attention_paged(*args, backend=backend, metadata=step)
        assert _same(hit, want)
        with pytest.raises(ValueError, match="device"):
            ops.global_gated_attention_paged(
                *(x.to(current) for x in args), backend=backend, metadata=step
            )
    assert torch.cuda.current_device() == current
    assert got.device == q.device and _same(got, want)


@pytest.mark.skipif(not _has_cuda_ext(), reason="rl_engine._C lacks F4")
def test_cuda_backward_checks_saved_state_before_launch():
    q, k, v, gate, dy, cu = _inputs([3])
    saved = ops.global_gated_attention_forward(q, k, v, gate, cu, 3, backend="cuda", save_aux=True)
    args = [dy, q, k, v, gate, saved.ob, saved.lse2, cu, 3]
    for index, bad, message in (
        (0, dy.view_as(q), "dy"),
        (1, q.flatten(1), "q must"),
        (2, k[:-1], "packed K/V"),
        (3, v[:-1], "packed K/V"),
        (4, gate.flatten(), "gate"),
        (5, saved.ob.new_empty(0), "saved ob"),
        (6, saved.lse2.new_empty(0), "saved lse"),
        (6, saved.lse2.view(3, 32), "saved lse"),
        (8, 2, "max_seqlen"),
    ):
        invalid = args.copy()
        invalid[index] = bad
        with pytest.raises(RuntimeError, match=message):
            ops._cuda().gated_attention_backward(
                *invalid, ops.SCALE_LOG2, ops.SM_SCALE, ops.LOG2E, False
            )


@pytest.mark.skipif(not _has_cuda_ext(), reason="rl_engine._C lacks F4")
def test_cuda_cache_store_bounds():
    _, k, v, _, _, _ = _inputs([2])
    # Expose only the first page. An unchecked store to slot 16 corrupts the sentinel.
    kc = k.new_zeros((2, 16, 2, 128))
    vc = torch.zeros_like(kc)
    slots = torch.tensor([16, -1], device=DEV)
    write = ops._cuda().gated_attention_write_kv_cache
    with pytest.raises(RuntimeError, match="packed K/V"):
        write(k, v, kc, vc, slots[:1])
    with pytest.raises(RuntimeError, match="paged K/V"):
        write(k, v, kc[0], vc[0], slots)
    write(k, v, kc[:1], vc[:1], slots)
    assert not kc.any() and not vc.any()


@pytest.mark.parametrize("backend", BACKENDS)
def test_packed_maximum_covers_each_sequence(backend):
    q, k, v, gate, _, cu = _inputs([1, 65])
    with pytest.raises(ValueError, match="smaller than the longest"):
        ops.global_gated_attention(q, k, v, gate, cu, 64, backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_global_backward_stripe_tail_matches_packed(backend):
    # Force the full workspace with an empty companion sequence. The final
    # stripe has just one key and must use the global query partitions.
    n = 16385
    *inputs, cu = _inputs([n], seed=5)
    striped = _train(backend, *inputs, cu, n)
    packed = _train(backend, *inputs, cu.new_tensor([0, n, n]), n)
    for name in striped:
        assert _same(striped[name], packed[name]), name
