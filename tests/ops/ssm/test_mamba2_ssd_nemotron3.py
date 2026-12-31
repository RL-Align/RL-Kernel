# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Numerics, split-invariance and cache ownership for Nemotron-3 SSD."""

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.mamba2 import Mamba2SSDContract, Mamba2StateCacheSpec
from rl_engine.ops.ssm.mamba2_ssd import mamba2_ssd_mixer
from rl_engine.reference.ssm.mamba2_ssd import reference_mamba2_ssd

hopper = pytest.mark.skipif(
    torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="requires CUDA Hopper",
)


def _case(n, profile, b=1, device="cuda", seed=434):
    gen = torch.Generator(device=device).manual_seed(seed)
    inner, c, h = profile.split

    def make(*size, scale=0.4, offset=0.0, fp32=False):
        value = torch.randn(*size, device=device, generator=gen) * scale + offset
        return value if fp32 else value.bfloat16()

    return (
        make(b, n, inner),
        make(b, n, c),
        make(b, n, h),
        make(c, 4, scale=0.2),
        make(c, scale=0.1),
        make(h, offset=-2.5, fp32=True),
        make(h, offset=0.5, fp32=True),
        make(h, offset=1.0, scale=0.1, fp32=True),
        make(inner, offset=1.0, scale=0.1),
        make(b, h, 64, 128, scale=0.02, fp32=True),
        make(b, c, 3).float(),
    )


def _leaf(args, dtype=None):
    return tuple(v.detach().to(dtype=dtype or v.dtype).requires_grad_() for v in args)


def _forward(args, profile, **kw):
    return mamba2_ssd_mixer(
        *args[:9],
        contract=profile,
        initial_ssm_state=args[9],
        initial_conv_state=args[10],
        return_final_states=True,
        **kw,
    )


def _gradients(outputs):
    gen = torch.Generator(device=outputs[0].device).manual_seed(2026)
    return tuple(
        (torch.randn(x.shape, device=x.device, generator=gen) * 0.015625).to(x.dtype)
        for x in outputs
    )


def _bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.isfinite(a).all()
    dtype = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[a.dtype]
    assert torch.equal(a.contiguous().view(dtype), b.contiguous().view(dtype))


@pytest.mark.parametrize(
    "bad",
    [
        dict(tp_size=3),
        dict(head_dim=32),
        dict(conv_width=3),
        dict(conv_compute_dtype=torch.bfloat16),
        dict(state_dim=64),
        dict(chunk_size=64),
        dict(epsilon=1e-6),
        dict(norm_before_gate=True),
        dict(dt_limit=(0.001, 0.1)),
    ],
)
def test_invalid_geometry(bad):
    with pytest.raises(ValueError):
        Mamba2SSDContract(**bad)


@pytest.mark.parametrize("slots", [[], [1, 1], [-1], [0, 2], [True], [1.5]])
def test_invalid_slots(slots):
    with pytest.raises(ValueError):
        Mamba2StateCacheSpec(2).check_slots(slots)


def test_state_contract():
    profile = Mamba2SSDContract()
    assert profile.split == (4096, 6144, 64)
    assert profile.provenance()["conv_compute_dtype"] == "float32"
    precise = Mamba2SSDContract(conv_compute_dtype=torch.float64)
    assert precise.provenance()["conv_compute_dtype"] == "float64"
    assert Mamba2StateCacheSpec(1, precise).conv_dtype == torch.bfloat16
    assert [Mamba2SSDContract(t).groups for t in (1, 2, 4, 8)] == [8, 4, 2, 1]
    with pytest.raises(ValueError):
        Mamba2StateCacheSpec(2, state_dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        profile.validate_offset(127)
    with pytest.raises(ValueError, match="CUDA"):
        _forward(_case(2, profile, device="cpu"), profile)


def test_two_independent_fp64_formulas():
    args = _leaf(_case(131, Mamba2SSDContract(8), device="cpu"), torch.float64)
    y = reference_mamba2_ssd(*args)
    other = reference_mamba2_ssd(*args, algorithm="chunked")
    g = _gradients(y)
    for a, b in zip(
        (*y, *torch.autograd.grad(y, args, g)),
        (*other, *torch.autograd.grad(other, args, g)),
        strict=True,
    ):
        torch.testing.assert_close(a, b, atol=1.0e-10, rtol=1.0e-10)


@hopper
@pytest.mark.parametrize("tp", [8, 4, 2, 1])
@pytest.mark.parametrize("conv_dtype", [torch.float32, torch.float64])
def test_accuracy(tp, conv_dtype):
    profile = Mamba2SSDContract(tp, conv_compute_dtype=conv_dtype)
    args = _leaf(_case(131, profile))
    y = _forward(args, profile)
    g = _gradients(y)
    actual = (*y, *torch.autograd.grad(y, args, g))
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        for dtype in (torch.float32, torch.float64):
            ref = _leaf(args, dtype)
            out = reference_mamba2_ssd(*ref, dtype=dtype)
            expected = (*out, *torch.autograd.grad(out, ref, tuple(x.to(dtype) for x in g)))
            for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                tol = resolve_tolerance(
                    load_contract(),
                    op_class="reduction",
                    dtype=a.dtype,
                    judgment="forward_accuracy" if i < 3 else "gradient_accuracy",
                )
                torch.testing.assert_close(
                    a.to(dtype),
                    b,
                    atol=tol.atol,
                    rtol=tol.rtol,
                    msg=lambda error, i=i, dtype=dtype: f"index {i} vs {dtype}: {error}",
                )
    finally:
        torch.set_float32_matmul_precision(old)


@hopper
@pytest.mark.parametrize("length", [1, 3, 4, 127, 128, 129, 255, 256, 300, 512])
@pytest.mark.parametrize("conv_dtype", [torch.float32, torch.float64])
def test_every_decode_and_partial_prefill(length, conv_dtype):
    from rl_engine.ops.ssm.mamba2_ssd import Mamba2StateCache, mamba2_ssd_mixer_decode

    profile = Mamba2SSDContract(conv_compute_dtype=conv_dtype)
    data = _case(length, profile)[:9]
    cache = Mamba2StateCache(Mamba2StateCacheSpec(2, profile), device="cuda")
    out, state, history = mamba2_ssd_mixer(*data, contract=profile, return_final_states=True)
    points = sorted(
        {x for x in [1, 3, 63, 127, 128, 129, 191, 255, 256, 259, length] if x <= length}
    )
    for cuts in ([length], points, range(1, length + 1)):
        cache.reset([1])
        outputs = []
        lo = 0
        for end in cuts:
            args = (*(v[:, lo:end] for v in data[:3]), *data[3:])
            if end - lo == 1:
                part = mamba2_ssd_mixer_decode(*args, cache=cache, slots=[1])
            else:
                part = cache.append(*args, slots=[1])
            outputs.append(part)
            lo = end
        assert cache.lengths == (0, length)
        _bits(torch.cat(outputs, 1), out)
        _bits(cache.ssm_state[1:], state)
        _bits(cache.conv_state[1:], history.bfloat16())


def _keys(b):
    return torch.stack(
        (torch.arange(b, device="cuda"), torch.zeros(b, dtype=torch.int64, device="cuda")), 1
    )


@hopper
@pytest.mark.parametrize("length,cut", [(129, 128), (259, 128), (395, 256)])
@pytest.mark.parametrize("conv_dtype", [torch.float32, torch.float64])
def test_boundary_adjoint(length, cut, conv_dtype):
    from rl_engine.ops.autograd.canonical_backward import canonical_backward_session

    profile = Mamba2SSDContract(conv_compute_dtype=conv_dtype)
    args = _leaf(_case(length, profile))
    keys = _keys(1)
    expected = _forward(args, profile, logical_keys=keys)
    grad = _gradients(expected)
    targets = torch.autograd.grad(expected, args, grad)
    with canonical_backward_session() as session:
        left = _forward((*(x[:, :cut] for x in args[:3]), *args[3:]), profile, logical_keys=keys)
        right = _forward(
            (*(x[:, cut:] for x in args[:3]), *args[3:9], *left[1:]),
            profile,
            logical_keys=keys,
            sequence_offset=cut,
        )
        split = (torch.cat((left[0], right[0]), 1), *right[1:])
        actual = torch.autograd.grad(split, args, grad)
        session.validate_complete()
    _bits(actual[1][:, cut - 3 : cut + 3], targets[1][:, cut - 3 : cut + 3])
    for a, b in zip((*split, *actual), (*expected, *targets), strict=True):
        _bits(a, b)


@hopper
def test_slot_reassignment_and_rejection():
    from rl_engine.ops.ssm.mamba2_ssd import Mamba2StateCache, mamba2_ssd_mixer_decode

    profile = Mamba2SSDContract(8)
    data = _case(131, profile, b=2)[:9]
    cache = Mamba2StateCache(Mamba2StateCacheSpec(3, profile), device="cuda")
    a = cache.append(*(v[:, :99] for v in data[:3]), *data[3:], slots=(0, 2))
    b = cache.append(*(v[:, 99:].flip(0) for v in data[:3]), *data[3:], slots=(2, 0))
    _bits(torch.cat((a, b.flip(0)), 1), mamba2_ssd_mixer(*data, contract=profile))
    cache.reset([2])
    with pytest.raises(ValueError, match="phase"):
        cache.append(*data, slots=[0, 2])
    with pytest.raises(ValueError, match="single step"):
        mamba2_ssd_mixer_decode(*data, cache=cache, slots=[0, 2])
    with pytest.raises(ValueError, match="boundary"):
        mamba2_ssd_mixer(*data, contract=profile, sequence_offset=127)
    with pytest.raises(ValueError, match="FP32 SSM"):
        mamba2_ssd_mixer(*data, contract=profile, initial_ssm_state=cache.ssm_state[:2].bfloat16())
    with pytest.raises(ValueError):
        mamba2_ssd_mixer(
            *(v.flatten(0, 1) for v in data[:3]),
            *data[3:],
            contract=profile,
            cu_seqlens=[0, 128, 128, 262],
        )
    assert cache.lengths == (131, 0, 0)
    _bits(cache.append(*data, slots=[1, 2]), mamba2_ssd_mixer(*data, contract=profile))


@hopper
@pytest.mark.parametrize("batch", [4, 16, 64])
@pytest.mark.parametrize("conv_dtype", [torch.float32, torch.float64])
def test_batch_and_logical_order(batch, conv_dtype):
    from rl_engine.ops.autograd.canonical_backward import canonical_backward_session

    profile = Mamba2SSDContract(conv_compute_dtype=conv_dtype)
    args = _leaf(_case(33, profile, b=batch))
    keys = _keys(batch)
    full = _forward(args, profile, logical_keys=keys)
    g = _gradients(full)
    gold = torch.autograd.grad(full, args, g)
    one = batch // 2

    def select(values, index):
        return tuple(x[index] if i < 3 or i >= 9 else x for i, x in enumerate(values))

    row = select(args, slice(one, one + 1))
    outputs = _forward(row, profile)
    dx = torch.autograd.grad(outputs, row, tuple(x[one : one + 1] for x in g))
    for i, (a, b) in enumerate(zip((*outputs, *dx), (*full, *gold), strict=True)):
        if not 6 <= i < 12:
            _bits(a[0], b[one])

    perm = torch.arange(batch, device="cuda").flip(0)
    with canonical_backward_session() as session:
        parts = [
            _forward(select(args, index), profile, logical_keys=keys[index])
            for index in perm.chunk(3)
        ]
        joined = tuple(torch.cat(values, 0).flip(0) for values in zip(*parts, strict=True))
        actual = torch.autograd.grad(joined, args, g)
        session.validate_complete()
    for a, b in zip((*joined, *actual), (*full, *gold), strict=True):
        _bits(a, b)


@hopper
@pytest.mark.parametrize("conv_dtype", [torch.float32, torch.float64])
def test_different_request_origins_in_packed_training(conv_dtype):
    from rl_engine.ops.autograd.canonical_backward import canonical_backward_session

    profile = Mamba2SSDContract(conv_compute_dtype=conv_dtype)
    args = _leaf(_case(273, profile)[:9])
    packed = tuple(x[0] for x in args[:3])
    cuts = (0, 1, 130, 133, 273)
    keys = _keys(4).flip(0)
    observed = mamba2_ssd_mixer(
        *packed,
        *args[3:],
        contract=profile,
        cu_seqlens=cuts,
        logical_keys=keys,
        return_final_states=True,
    )
    grad = _gradients(observed)
    dx = torch.autograd.grad(observed, args, grad)
    with canonical_backward_session() as session:
        separate = [
            mamba2_ssd_mixer(
                *(x[:, lo:hi] for x in args[:3]),
                *args[3:],
                contract=profile,
                return_final_states=True,
                logical_keys=keys[i : i + 1],
            )
            for i, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True))
        ]
        o, state, hist = zip(*separate, strict=True)
        expected = torch.cat(o, 1)[0], torch.cat(state), torch.cat(hist)
        gold = torch.autograd.grad(expected, args, grad)
        session.validate_complete()
    for a, b in zip((*observed, *dx), (*expected, *gold), strict=True):
        _bits(a, b)


def test_dispatch_contract():
    from rl_engine.runtime.registry import kernel_registry
    from rl_engine.runtime.semantic_registry import OperatorRequirements, OperatorResolutionError

    session = kernel_registry.semantic.session()

    def resolve(cp):
        return session.resolve(
            semantic_op="mamba2_ssd_mixer",
            requested_backend="nemotron3.triton.ssd128.v1",
            target="rollout",
            requirements=OperatorRequirements(
                device="cuda",
                dtype="bfloat16",
                topology={"context_parallel_size": cp, "tensor_parallel_size": 4},
            ),
        )

    assert resolve(1).trace.status == "resolved"
    with pytest.raises(OperatorResolutionError):
        resolve(2)


@hopper
@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_live_state_snapshots(tp):
    from rl_engine.ops.ssm.mamba2_ssd import Mamba2StateCache

    profile = Mamba2SSDContract(tp)
    data = _case(260, profile, b=3, seed=777)[:9]
    cache = Mamba2StateCache(Mamba2StateCacheSpec(3, profile), device="cuda")
    lo = 0
    for end in (15, 16, 17, 31, 32, 33, 126, 127, 128, 129, 246, 256, 257, 260):
        chunk = cache.append(*(v[:, lo:end] for v in data[:3]), *data[3:], slots=[2, 0, 1])
        ref = mamba2_ssd_mixer(
            *(v[:, :end] for v in data[:3]), *data[3:], contract=profile, return_final_states=True
        )
        _bits(chunk, ref[0][:, lo:end])
        _bits(cache.ssm_state[[2, 0, 1]], ref[1])
        _bits(cache.conv_state[[2, 0, 1]], ref[2].bfloat16())
        lo = end
    cache.reset([1])
    cache.append(*(x[2:, :3] for x in data[:3]), *data[3:], slots=[1])
    partial = mamba2_ssd_mixer(
        *(x[2:, :3] for x in data[:3]), *data[3:], contract=profile, return_final_states=True
    )
    prior = cache.boundary.clone()
    snapshot = cache.ssm_state
    _bits(cache.boundary, prior)
    _bits(snapshot[1:2], partial[1])
    _bits(snapshot[[2, 0]], ref[1][:2])
    # Advance just the middle physical slot through a boundary, leaving
    # the other requests and the previously returned snapshot untouched.
    for lo, hi in ((3, 127), (127, 128)):
        cache.append(*(v[2:, lo:hi] for v in data[:3]), *data[3:], slots=[1])
    complete = mamba2_ssd_mixer(
        *(x[2:, :128] for x in data[:3]), *data[3:], contract=profile, return_final_states=True
    )
    _bits(cache.boundary[1:2], complete[1])
    _bits(cache.boundary[[2, 0]], prior[[2, 0]])
    _bits(snapshot[1:2], partial[1])


@hopper
def test_packed_input_adjoint_preserves_signed_zero():
    """Separate requests keep their own zero sign when their VJPs are joined."""
    profile = Mamba2SSDContract(tp_size=8)
    data = _case(7, profile)
    x = _leaf(t[0] for t in data[:3])
    weights = data[3:9]
    packed = mamba2_ssd_mixer(*x, *weights, contract=profile, cu_seqlens=(0, 3, 7))
    dx = torch.autograd.grad(packed, x, torch.zeros_like(packed))
    expected = []
    for lo, hi in ((0, 3), (3, 7)):
        part = _leaf(t[None, lo:hi] for t in x)
        y = mamba2_ssd_mixer(*part, *weights, contract=profile)
        expected.append(torch.autograd.grad(y, part, torch.zeros_like(y)))
    joined = tuple(torch.cat(rows, dim=1)[0] for rows in zip(*expected, strict=True))
    assert torch.signbit(joined[0]).any()
    for a, b in zip(dx, joined, strict=True):
        _bits(a, b)


@hopper
def test_long_skip_gradient_at_conv_rounding_boundary():
    # The previous SiLU multiply-by-reciprocal rounded two activations in
    # head 13 to neighboring BF16 values and changed the skip gradient.
    profile = Mamba2SSDContract(2)
    inputs = _leaf(_case(2049, profile, b=2, seed=1729))
    outputs = _forward(inputs, profile)
    g = _gradients(outputs)
    (actual,) = torch.autograd.grad(outputs, inputs[7], g)
    tol = resolve_tolerance(
        load_contract(), op_class="reduction", dtype=actual.dtype, judgment="gradient_accuracy"
    )
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        for dtype in (torch.float32, torch.float64):
            ref = _leaf(inputs, dtype)
            expected = reference_mamba2_ssd(*ref, dtype=dtype, algorithm="chunked")
            (dd,) = torch.autograd.grad(expected, ref[7], tuple(t.to(dtype) for t in g))
            torch.testing.assert_close(actual.to(dtype), dd, atol=tol.atol, rtol=tol.rtol)
    finally:
        torch.set_float32_matmul_precision(old)


@hopper
@pytest.mark.parametrize(
    "conv_dtype,ref_dtype,fp32_store",
    [
        (torch.float32, torch.float32, False),
        (torch.float32, torch.float64, True),
        (torch.float64, torch.float64, False),
    ],
)
@pytest.mark.parametrize("length,seed", [(4097, 8128), (8193, 434)])
def test_long_scanner_with_declared_conv_store(conv_dtype, ref_dtype, fp32_store, length, seed):
    # FP32 and FP64 convolution can select adjacent BF16 values. Test the
    # matching independent reference for every output and every adjoint.
    profile = Mamba2SSDContract(conv_compute_dtype=conv_dtype)
    inputs = _leaf(_case(length, profile, seed=seed))
    outputs = _forward(inputs, profile)
    g = _gradients(outputs)
    actual = (*outputs, *torch.autograd.grad(outputs, inputs, g))
    ref = _leaf(inputs, ref_dtype)
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        expected = reference_mamba2_ssd(
            *ref, dtype=ref_dtype, algorithm="chunked", fp32_conv_store=fp32_store
        )
        grads = torch.autograd.grad(expected, ref, tuple(t.to(ref_dtype) for t in g))
    finally:
        torch.set_float32_matmul_precision(old)
    for i, (x, y) in enumerate(zip(actual, (*expected, *grads), strict=True)):
        tol = resolve_tolerance(
            load_contract(),
            op_class="reduction",
            dtype=x.dtype,
            judgment="forward_accuracy" if i < 3 else "gradient_accuracy",
        )
        torch.testing.assert_close(x.to(ref_dtype), y, atol=tol.atol, rtol=tol.rtol)


@hopper
@pytest.mark.parametrize("conv_dtype", [torch.float32, torch.float64])
def test_convolution_store_matches_pytorch_silu(conv_dtype):
    from rl_engine.ops.ssm.mamba2_ssd import Mamba2StateCache

    profile = Mamba2SSDContract(conv_compute_dtype=conv_dtype)
    args = _case(127, profile, b=3)[:9]
    _, xbc, _, weight, bias, *_ = args
    history = torch.nn.functional.pad(xbc.to(conv_dtype), (0, 0, 3, 0))
    value = bias.to(conv_dtype)
    for tap in range(4):
        value = value + history[:, tap : tap + xbc.size(1)] * weight[:, tap].to(conv_dtype)
    expected = torch.nn.functional.silu(value).bfloat16()
    cache = Mamba2StateCache(Mamba2StateCacheSpec(3, profile), device="cuda")
    for lo, hi in ((0, 126), (126, 127)):
        cache.append(*(x[:, lo:hi] for x in args[:3]), *args[3:], slots=[0, 1, 2])
        _bits(cache.v[:, :hi], expected[:, :hi])


@hopper
def test_checkpoint_bias_dtype_and_conv_layout():
    # At bf77c31, dt_bias is BF16 but A_log and D are FP32. The checkpoint
    # stores depthwise conv weights with the singleton input channel.
    profile = Mamba2SSDContract()
    args = list(_case(257, profile))
    args[5] = args[5].bfloat16()
    shaped = _leaf((*args[:3], args[3][:, None], *args[4:]))
    args[5] = args[5].float()
    flat = _leaf(args)
    check = _forward(shaped, profile)
    control = _forward(flat, profile)
    grad = _gradients(control)
    for x, y in zip(check, control, strict=True):
        _bits(x, y)
    for i, (x, y) in enumerate(
        zip(
            torch.autograd.grad(check, shaped, grad),
            torch.autograd.grad(control, flat, grad),
            strict=True,
        )
    ):
        assert x.shape == shaped[i].shape and x.dtype == shaped[i].dtype
        _bits(x, y.reshape_as(x).to(x.dtype))


@hopper
def test_short_interval_survives_large_prefix():
    from rl_engine.ops.ssm.mamba2_ssd import Mamba2StateCache

    # A large first step with no input should have no effect on a state
    # created in step two. Step three halves it, even if 0.693 is too small
    # to add to the earlier prefix without losing precision.
    profile = Mamba2SSDContract(8)
    z = torch.full((1, 3, 512), 0.015625, device="cuda", dtype=torch.bfloat16)
    xbc = z.new_zeros(1, 3, 768)
    xbc[0, 1, 0] = xbc[0, 1, 512] = xbc[0, 2, 640] = 1
    dt = z.new_zeros(1, 3, 8)
    dt[:, 0] = 2**20
    w = z.new_zeros(768, 1, 4)
    w[:, 0, -1] = 1
    weights = (
        w,
        z.new_zeros(768),
        z.new_zeros(8),
        z.new_zeros(8).float(),
        z.new_zeros(8).float(),
        z.new_ones(512),
    )
    args = _leaf((z, xbc, dt, *weights))
    out, state, _ = mamba2_ssd_mixer(*args, contract=profile, return_final_states=True)
    refs = _leaf(args, torch.float64)
    expected, expected_state, _ = reference_mamba2_ssd(*refs)
    _bits(out, expected.bfloat16())
    torch.testing.assert_close(state, expected_state.float())
    # Both the diagonal (C at step three) and the final-state contribution
    # must use the same compensated interval in backward.
    actual_grad = torch.autograd.grad(out.sum() + state.sum(), (args[1], args[2]))
    reference_grad = torch.autograd.grad(expected.sum() + expected_state.sum(), (refs[1], refs[2]))
    for actual, gold in zip(actual_grad, reference_grad, strict=True):
        _bits(actual, gold.bfloat16())
    cache = Mamba2StateCache(Mamba2StateCacheSpec(1, profile), device=z.device)
    for t in range(3):
        y = cache.append(*(v[:, t : t + 1] for v in (z, xbc, dt)), *weights, slots=[0])
        _bits(y, out[:, t : t + 1])
    _bits(cache.ssm_state, state)
