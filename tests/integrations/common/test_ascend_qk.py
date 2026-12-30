# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Exercise the same Qwen3 Q/K boundary on both engines."""

from types import SimpleNamespace as NS

import pytest
import torch

from rl_engine.integrations.common import ascend_qk as qk


def norm(x, weight, *, eps):
    return torch.nn.functional.rms_norm(x.float(), (128,), weight.float(), eps).to(x.dtype)


def rope(x, positions, *, theta):
    assert theta == 1_000_000
    if not isinstance(positions, torch.Tensor):
        raise TypeError(f"positions must be a Tensor, got {type(positions).__name__}")
    if positions.dtype == torch.bool or positions.is_floating_point() or positions.is_complex():
        raise TypeError(f"positions must have an integer dtype, got {positions.dtype}")
    freq = positions.float()[:, None] / theta ** (torch.arange(64, device=x.device) / 64)
    a, b = x.float().chunk(2, -1)
    c, s = freq.cos(), freq.sin()
    return torch.cat((a * c - b * s, a * s + b * c), -1).to(x.dtype)


def layer(device="cpu"):
    def rms():
        return torch.nn.RMSNorm(128, eps=1e-6, device=device, dtype=torch.bfloat16)

    return NS(
        q_norm=rms(),
        k_norm=rms(),
        rotary_emb=NS(head_size=128, rotary_dim=128, base=1e6, is_neox_style=True),
    )


def rollout(model, positions, q, k):
    return model.rotary_emb.forward(
        positions, model.q_norm(q).flatten(1), model.k_norm(k).flatten(1)
    )


def train_layer(module, device):
    model = layer(device)
    model.config = NS(layernorm_epsilon=1e-6)
    model.q_layernorm = model.q_norm
    model.k_layernorm = model.k_norm

    def forward(q, k, freqs, cu=None, bypass=False):
        if bypass:
            return q, k
        return tuple(
            module.apply_rotary_pos_emb(fn(x), freqs, config=model.config, cu_seqlens=cu)
            for fn, x in ((model.q_norm, q), (model.k_norm, k))
        )

    model.forward = forward
    qk.bind_training_qk(model, module)
    return model


@pytest.mark.parametrize("device", ["cpu", "npu"])
@pytest.mark.parametrize("layout", ["packed", "exact", "sbhd"])
def test_train_rollout(monkeypatch, device, layout):
    if device == "cpu":
        monkeypatch.setattr(qk, "_ops", lambda: (norm, rope))
    else:
        require_npu()
    module = NS(apply_rotary_pos_emb=lambda: "native")
    torch.manual_seed(1429)
    model = train_layer(module, device)
    v = layer(device)
    cached = v.rotary_emb
    qk.bind_rollout_qk(v)
    assert not hasattr(cached, "forward")
    packed = layout != "sbhd"
    shape = (5,) if packed else (5, 2)
    cu = torch.tensor([0, 2, 5], device=device, dtype=torch.int32) if packed else None
    values = {
        "packed": [0, 1, 2],
        "exact": [0, 1, 0, 1, 2],
        "sbhd": [127, 128, 129, 255, 256],
    }[layout]
    freq = torch.tensor(values, device=device, dtype=torch.float32)[:, None, None, None]
    angles = freq / 1e6 ** (torch.arange(64, device=device).float() / 64)
    freq = torch.cat([angles, angles], dim=-1)
    positions = torch.tensor(
        [0, 1, 0, 1, 2] if packed else [p for p in values for _ in range(2)], device=device
    )
    inputs = [
        torch.randn(*shape, h, 128, device=device, dtype=torch.bfloat16, requires_grad=True)
        for h in (32, 8)
    ]
    train = model.forward(*inputs, freq, cu)
    flat = [x.detach().reshape(-1, x.shape[-2], 128) for x in inputs]
    with torch.no_grad():
        outputs = rollout(v, positions, *flat)
    for x, y, z in zip(flat, train, outputs, strict=True):
        assert torch.equal(y.reshape_as(z), z)
        reference = norm(x, torch.ones_like(x[0, 0]), eps=1e-6)
        expected = rope(reference.transpose(0, 1), positions, theta=1e6).transpose(0, 1)
        torch.testing.assert_close(z, expected.flatten(1), atol=0.035, rtol=0.02)
    sum(y.float().sum() for y in train).backward()
    for x in (*inputs, model.q_norm.weight, model.k_norm.weight):
        assert x.grad is not None and torch.isfinite(x.grad).all()
    with pytest.raises(RuntimeError, match="bypassed"):
        model.forward(*inputs, freq, bypass=True)
    assert module.apply_rotary_pos_emb() == "native"


def test_unsupported_and_reload(monkeypatch):
    monkeypatch.setattr(qk, "_ops", lambda: (norm, rope))
    model = layer()
    model.rotary_emb.is_neox_style = False
    with pytest.raises(RuntimeError, match="NeoX"):
        qk.bind_rollout_qk(model)
    model.rotary_emb.is_neox_style = True
    qk.bind_rollout_qk(model)
    x = torch.ones(2, 8, 128, dtype=torch.bfloat16)
    with torch.no_grad():
        model.k_norm.weight.zero_()
    assert not model.k_norm(x).count_nonzero()
    with pytest.raises(RuntimeError, match="BF16"):
        model.q_norm(x.float())
    with pytest.raises(RuntimeError, match="position"):
        rollout(model, torch.arange(1), x, x)
    empty = rollout(model, torch.arange(0), x[:0], x[:0])
    assert empty[0].shape == (0, 1024)


def require_npu():
    pytest.importorskip("torch_npu")
    from rl_engine.platforms.device import _npu_available

    if not _npu_available():
        pytest.skip("requires Ascend NPU")


@torch.inference_mode()
@pytest.mark.parametrize("compiled", [False, True])
def test_real_npu_qk_replay(compiled):
    require_npu()
    model = layer("npu")
    qk.bind_rollout_qk(model)
    positions = torch.arange(2, device="npu")
    q, k = [torch.randn(2, h, 128, dtype=torch.bfloat16, device="npu") for h in (32, 8)]
    run = torch.compile(rollout, backend="eager", fullgraph=True) if compiled else rollout
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            run(model, positions, q, k)
    torch.npu.current_stream().wait_stream(stream)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        actual = run(model, positions, q, k)
    for ids in ([127, 128], [257, 3]):
        positions.copy_(torch.tensor(ids))
        q.add_(0.125)
        model.k_norm.weight.mul_(-1)
        expected = rollout(model, positions, q, k)
        graph.replay()
        for a, b in zip(actual, expected, strict=True):
            assert torch.equal(a, b)


def test_unrelated_call_and_offsets(monkeypatch):
    monkeypatch.setattr(qk, "_ops", lambda: (norm, rope))
    module = NS(apply_rotary_pos_emb=lambda **kwargs: kwargs)
    train_layer(module, "cpu")
    wrapped = module.apply_rotary_pos_emb
    train_layer(module, "cpu")
    assert module.apply_rotary_pos_emb is wrapped
    assert wrapped(unrelated=123) == {"unrelated": 123}
    x = torch.empty(5, 2, 128)
    freq = torch.arange(12, 15).float()[:, None, None, None].expand(-1, 1, 1, 128)
    assert qk._positions(x, freq, torch.tensor([0, 2, 5])).tolist() == [12, 13, 12, 13, 14]
    with pytest.raises(RuntimeError, match="cu_seqlens"):
        qk._positions(x, freq, None)
    with pytest.raises(RuntimeError, match="FP32"):
        qk._positions(x, freq.bfloat16(), torch.tensor([0, 2, 5]))


@pytest.mark.parametrize("device", ["cpu", "npu"])
@torch.inference_mode()
def test_fullgraph_live_positions(monkeypatch, device):
    if device == "cpu":
        # Tracing through either simulated pybind entry must break fullgraph.
        opaque = torch.compiler.disable(norm), torch.compiler.disable(rope)
        monkeypatch.setattr(qk, "_ops", lambda: opaque)
    else:
        require_npu()
    v = layer(device)
    qk.bind_rollout_qk(v)
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    compiled = torch.compile(rollout, backend=backend, fullgraph=True, dynamic=True)
    for size in (4, 7, 1, 0):
        # Q and K are non-contiguous views of a single projection.
        packed = torch.randn(size, 48, 128, device=device, dtype=torch.bfloat16)
        q, k, _ = packed.split([32, 8, 8], dim=1)
        positions = torch.arange(size, device=device)
        before = compiled(v, positions, q, k)
        positions.add_(256)
        v.k_norm.weight.mul_(-1)
        after = compiled(v, positions, q, k)
        for a, b, expected in zip(before, after, rollout(v, positions, q, k), strict=True):
            if size:
                assert not torch.equal(a, b)
            assert torch.equal(b, expected)
    assert graphs
    for gm in graphs:
        assert sum("ascend_qk_norm_inference" in str(node.target) for node in gm.graph.nodes) == 2
        assert (
            sum("ascend_qk_rope_pair_inference" in str(node.target) for node in gm.graph.nodes) == 1
        )


def _make_freqs(values):
    freq = torch.tensor(values, dtype=torch.float32)[:, None, None, None]
    angles = freq / 1e6 ** (torch.arange(64).float() / 64)
    return torch.cat([angles, angles], dim=-1)


def test_packed_thd_monotone_freqs_resets_sequences_and_matches_reference(monkeypatch):
    monkeypatch.setattr(qk, "_ops", lambda: (norm, rope))
    module = NS(apply_rotary_pos_emb=lambda: "native")
    torch.manual_seed(1509)
    model = train_layer(module, "cpu")
    cu = torch.tensor([0, 2, 5], dtype=torch.int32)
    # Monotone length-T frequency table (Megatron rotary_seq_len == T).
    monotone_freqs = _make_freqs([0, 1, 2, 3, 4])
    q = torch.randn(5, 32, 128, dtype=torch.bfloat16)
    k = torch.randn(5, 8, 128, dtype=torch.bfloat16)

    q_out, k_out = model.forward(q, k, monotone_freqs, cu)

    expected_positions = torch.tensor([0, 1, 0, 1, 2])
    for src, actual in ((q, q_out), (k, k_out)):
        normed = norm(src, torch.ones(128, dtype=torch.bfloat16), eps=1e-6)
        expected = rope(normed.transpose(0, 1), expected_positions, theta=1e6).transpose(0, 1)
        assert torch.equal(actual, expected)
        # Specifically verify sequence >= 1 uses [0, 1, 2] rather than shifted [2, 3, 4].
        wrong = rope(normed[2:].transpose(0, 1), torch.tensor([2, 3, 4]), theta=1e6).transpose(0, 1)
        assert not torch.equal(actual[2:], wrong)


def test_positions_packed_thd_edge_cases_and_validation():
    x5 = torch.empty(5, 2, 128)
    cu = torch.tensor([0, 2, 5], dtype=torch.int32)

    # Monotone length-T (with and without offset) resets per sequence.
    assert qk._positions(x5, _make_freqs([0, 1, 2, 3, 4]), cu).tolist() == [0, 1, 0, 1, 2]
    assert qk._positions(x5, _make_freqs([12, 13, 14, 15, 16]), cu).tolist() == [
        12,
        13,
        12,
        13,
        14,
    ]
    # Pre-reset per-sample positions (including length-1 first sequence) are preserved.
    assert qk._positions(x5, _make_freqs([0, 1, 0, 1, 2]), cu).tolist() == [0, 1, 0, 1, 2]
    x3 = torch.empty(3, 2, 128)
    cu1 = torch.tensor([0, 1, 3], dtype=torch.int32)
    assert qk._positions(x3, _make_freqs([0, 1, 2]), cu1).tolist() == [0, 0, 1]
    assert qk._positions(x3, _make_freqs([0, 0, 1]), cu1).tolist() == [0, 0, 1]
    # Single-sequence, zero-length segment, and empty packed THD.
    cu_single = torch.tensor([0, 5], dtype=torch.int32)
    assert qk._positions(x5, _make_freqs([0, 1, 2, 3, 4]), cu_single).tolist() == [0, 1, 2, 3, 4]
    assert qk._positions(x5, _make_freqs(list(range(8))), cu_single).tolist() == [0, 1, 2, 3, 4]
    assert qk._positions(
        x5, _make_freqs([0, 1, 2, 3, 4]), torch.tensor([0, 2, 2, 5], dtype=torch.int32)
    ).tolist() == [0, 1, 0, 1, 2]
    assert (
        qk._positions(
            torch.empty(0, 2, 128), _make_freqs([0, 1]), torch.tensor([0, 0], dtype=torch.int32)
        ).numel()
        == 0
    )

    # Padded THD tail (cu[-1] < T) and overflow (cu[-1] > T) fail closed.
    with pytest.raises(RuntimeError, match="token count"):
        qk._positions(torch.empty(8, 2, 128), _make_freqs([0, 1, 2]), cu)
    with pytest.raises(RuntimeError, match="token count"):
        qk._positions(x5, _make_freqs([0, 1, 2, 3]), torch.tensor([0, 2, 6], dtype=torch.int32))
    # cu[0] != 0 fails closed.
    with pytest.raises(RuntimeError, match=r"cu_seqlens\[0\] == 0"):
        qk._positions(x5, _make_freqs([0, 1, 2, 3]), torch.tensor([1, 3, 6], dtype=torch.int32))
    # Negative segment length fails closed.
    with pytest.raises(RuntimeError, match="non-decreasing"):
        qk._positions(x5, _make_freqs([0, 1, 2, 3, 4]), torch.tensor([0, 4, 2, 5]))
    # max_len > pos.numel() fails closed with contextual message instead of IndexError.
    with pytest.raises(RuntimeError, match="frequency table too short"):
        qk._positions(x5, _make_freqs([0, 1]), cu)
    # Ambiguous multi-sequence length-T freqs fails closed.
    with pytest.raises(RuntimeError, match="ambiguous"):
        qk._positions(
            torch.empty(6, 2, 128),
            _make_freqs([0, 1, 0, 1, 2, 3]),
            torch.tensor([0, 2, 4, 6], dtype=torch.int32),
        )
    # SBHD freqs shorter than S fails closed.
    with pytest.raises(RuntimeError, match="frequency table too short"):
        qk._positions(torch.empty(5, 2, 4, 128), _make_freqs([0, 1, 2]), None)


def test_positions_returns_int64_and_validates_freqs_values():
    cu = torch.tensor([0, 2, 5], dtype=torch.int32)

    sbhd_pos = qk._positions(
        torch.empty(5, 2, 4, 128), _make_freqs([127, 128, 129, 255, 256]), None
    )
    assert sbhd_pos.dtype == torch.int64
    assert sbhd_pos.tolist() == [127, 128, 129, 255, 256]

    exact_pos = qk._positions(torch.empty(5, 2, 128), _make_freqs([0, 1, 0, 1, 2]), cu)
    assert exact_pos.dtype == torch.int64
    assert exact_pos.tolist() == [0, 1, 0, 1, 2]

    packed_pos = qk._positions(torch.empty(5, 2, 128), _make_freqs([0, 1, 2]), cu)
    assert packed_pos.dtype == torch.int64
    assert packed_pos.tolist() == [0, 1, 0, 1, 2]

    monotone_pos = qk._positions(torch.empty(5, 2, 128), _make_freqs([0, 1, 2, 3, 4]), cu)
    assert monotone_pos.dtype == torch.int64
    assert monotone_pos.tolist() == [0, 1, 0, 1, 2]

    empty_pos = qk._positions(
        torch.empty(0, 2, 128), _make_freqs([0, 1]), torch.tensor([0, 0], dtype=torch.int32)
    )
    assert empty_pos.dtype == torch.int64
    assert empty_pos.numel() == 0

    max_exact = 1 << 24
    boundary_pos = qk._positions(torch.empty(1, 1, 1, 128), _make_freqs([float(max_exact)]), None)
    assert boundary_pos.dtype == torch.int64
    assert boundary_pos.tolist() == [max_exact]

    # Fail closed on fractional, negative, non-finite, and > 2**24 freqs values.
    x3 = torch.empty(3, 1, 1, 128)
    with pytest.raises(RuntimeError, match="exact integer"):
        qk._positions(x3, _make_freqs([0.0, 0.5, 1.0]), None)
    with pytest.raises(RuntimeError, match="non-negative"):
        qk._positions(x3, _make_freqs([-1.0, 0.0, 1.0]), None)
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(RuntimeError, match="finite"):
            qk._positions(x3, _make_freqs([0.0, bad, 2.0]), None)
    with pytest.raises(RuntimeError, match="exact FP32 integer limit"):
        qk._positions(torch.empty(1, 1, 1, 128), _make_freqs([float(max_exact + 2)]), None)

    # CPU mock stub enforces integer positions dtype matching real RoPEAscendOp.
    x_rope = torch.zeros(2, 2, 128, dtype=torch.bfloat16)
    for bad_pos in (torch.tensor([0.0, 1.0], dtype=torch.float32), torch.tensor([False, True])):
        with pytest.raises(TypeError, match="integer dtype"):
            rope(x_rope, bad_pos, theta=1_000_000)


def test_direct_thd_rope_create_graph_preserves_higher_order_grad(monkeypatch):
    import rl_engine
    from rl_engine.ops.rope.rope import apply_rope_2d_fp32, build_rope_cos_sin

    def fake_rope_apply(x_2d, cos, sin, sin_sign, rows_per_token=1):
        # Raw C++ extension returns a detached tensor without autograd metadata.
        t_len = cos.shape[0]
        heads_major = (
            x_2d.detach()
            .reshape(t_len, rows_per_token, x_2d.shape[-1])
            .transpose(0, 1)
            .contiguous()
            .reshape(-1, x_2d.shape[-1])
        )
        rot = apply_rope_2d_fp32(heads_major, cos.detach(), sin.detach(), sin_sign=sin_sign)
        return (
            rot.reshape(rows_per_token, t_len, x_2d.shape[-1])
            .transpose(0, 1)
            .contiguous()
            .reshape_as(x_2d)
            .detach()
        )

    monkeypatch.setattr(rl_engine, "_C_npu", NS(rope_apply_ascend=fake_rope_apply), raising=False)
    x = torch.randn(3, 4, 128, dtype=torch.float32, requires_grad=True)
    positions = torch.tensor([0, 1, 2], dtype=torch.int64)
    cos, sin = build_rope_cos_sin(positions, 128, theta=1_000_000.0)
    y = qk._DirectTHDRoPE.apply(x, cos, sin, 4)
    (grad_x,) = torch.autograd.grad(y.square().sum(), x, create_graph=True)
    assert grad_x.requires_grad is True
    (grad2_x,) = torch.autograd.grad(grad_x.sum(), x)
    assert torch.isfinite(grad2_x).all()


def test_rope_custom_ops_validate_ranks_and_positions_dtype():
    bad_1d = torch.zeros(128, dtype=torch.bfloat16)
    pos_128 = torch.arange(128, dtype=torch.int64)
    with pytest.raises(RuntimeError, match="flattened Q/K rows"):
        torch.ops.rl_kernel.ascend_qk_rope_pair_inference(bad_1d, bad_1d, pos_128)
    with pytest.raises(RuntimeError, match="head_dim=128"):
        torch.ops.rl_kernel.ascend_qk_rope_inference(bad_1d, pos_128)

    empty_q = torch.empty(0, 128, dtype=torch.bfloat16)
    bad_pos = torch.empty(0, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="flat integer positions"):
        torch.ops.rl_kernel.ascend_qk_rope_pair_inference(empty_q, empty_q, bad_pos)
    with pytest.raises(RuntimeError, match="flat integer positions"):
        torch.ops.rl_kernel.ascend_qk_rope_inference(empty_q.unsqueeze(1), bad_pos)


def test_build_rope_cos_sin_no_faketensor_leakage():
    from torch._subclasses.fake_tensor import FakeTensorMode

    from rl_engine.ops.rope.rope import build_rope_cos_sin

    with FakeTensorMode():
        fake_cos, fake_sin = build_rope_cos_sin(torch.arange(2), 128, validate_positions=False)
        assert fake_cos.shape == (2, 64) and fake_sin.shape == (2, 64)

    real_cos, real_sin = build_rope_cos_sin(torch.arange(2), 128, validate_positions=False)
    assert type(real_cos) is torch.Tensor and type(real_sin) is torch.Tensor
    assert torch.isfinite(real_cos).all() and torch.isfinite(real_sin).all()


def test_direct_rope_pair_rejects_negative_cpu_positions(monkeypatch):
    q = torch.zeros(2, 128, dtype=torch.bfloat16)
    k = torch.zeros(2, 128, dtype=torch.bfloat16)
    bad_pos = torch.tensor([-1, 2], dtype=torch.int64)
    with pytest.raises(ValueError, match="non-negative"):
        qk._apply_direct_rope_pair(q, k, bad_pos)

    monkeypatch.setattr(qk, "_ops", lambda: (norm, rope))
    monkeypatch.setattr(qk, "_is_ascend_rope_op", lambda _op, _t: True)
    with pytest.raises(ValueError, match="non-negative"):
        torch.ops.rl_kernel.ascend_qk_rope_pair_inference(q, k, bad_pos)


@pytest.mark.parametrize("bad_dtype", [torch.float64, torch.int32])
def test_direct_rope_paths_reject_unsupported_dtypes_cpu(monkeypatch, bad_dtype):
    from rl_engine.ops.rope.rope import build_rope_cos_sin

    positions = torch.tensor([0, 1], dtype=torch.int64)
    cos, sin = build_rope_cos_sin(positions, 128, theta=1_000_000.0)
    bad_3d = torch.zeros(2, 2, 128, dtype=bad_dtype)
    bad_2d = torch.zeros(2, 128, dtype=bad_dtype)
    good_2d = torch.zeros(2, 128, dtype=torch.bfloat16)

    msg = "RoPEAscendOp supports fp16, bf16, and fp32"
    with pytest.raises(TypeError, match=msg):
        qk._DirectTHDRoPE.apply(bad_3d, cos, sin, 2)
    with pytest.raises(TypeError, match=msg):
        qk._apply_direct_rope_pair(bad_2d, good_2d, positions)
    with pytest.raises(TypeError, match=msg):
        qk._apply_direct_rope_pair(good_2d, bad_2d, positions)

    monkeypatch.setattr(qk, "_is_ascend_rope_op", lambda _op, _t: True)
    with pytest.raises(TypeError, match=msg):
        qk._rotate(object(), bad_3d, positions, 1_000_000.0)
