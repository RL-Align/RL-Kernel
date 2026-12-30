# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""H3 FP32 output projection: canonical row copies, video selection and the task layouts.

``test_video_projections_fp32.py`` holds the properties shared with the input projection.
"""

import hashlib
import math

import pytest
import torch

from rl_engine.contracts.numerical import load_contract
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.reference.gemm.video_output_projection_fp32 import (
    NativeVideoOutputProjectionFP32Op,
    _reference_matmul_fp32,
)
from tests.ops.gemm._video_projection import (
    assert_accuracy,
    assert_bytes,
    assert_result_accuracy,
    backend_op,
    logical_keys,
    projection_data,
    requires_sm90,
    run,
)


@pytest.mark.parametrize("rows", [1, 129, 4097])
def test_benchmark_reference_preserves_full_reductions(rows):
    from benchmarks.operators.gemm.benchmark_video_output_projection_fp32 import _reference

    generator = torch.Generator().manual_seed(420)
    x = torch.randn(rows, 17, generator=generator)
    weight = torch.randn(3, 17, generator=generator)
    bias = torch.randn(3, generator=generator)
    grad = torch.randn(rows, 3, generator=generator)
    actual = _reference(x, weight, bias, grad)
    expected = (
        _reference_matmul_fp32(x, weight.t()) + bias,
        _reference_matmul_fp32(grad, weight),
        _reference_matmul_fp32(grad.t(), x),
        grad.sum(dim=0),
    )
    for a, b in zip(actual, expected, strict=True):
        assert_bytes(a, b)


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
        ),
    ]
)
def ordered_rows_device(request):
    return request.param


@pytest.fixture(params=[False, True], ids=["default", "deterministic"])
def deterministic_row_copy(request):
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(request.param, warn_only=False)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.mark.parametrize(
    "layout,dtype",
    [
        ("independent", torch.float32),
        ("shared", torch.bfloat16),
        ("strided", torch.float16),
        ("empty_uses", torch.int64),
        ("single", torch.float32),
        ("mixed", torch.float16),
    ],
)
def test_canonical_ordered_rows_matches_original(
    layout, dtype, ordered_rows_device, deterministic_row_copy
):
    from rl_engine.ops.autograd.canonical_backward import CanonicalBackwardSession

    source = torch.arange(45, device=ordered_rows_device, dtype=torch.int64).reshape(9, 5)
    source = source.to(dtype)
    parts = [source[:3], source[3:7], source[7:]]
    if layout == "single":
        values = [source]
    elif layout == "shared":
        values = parts
    elif layout == "strided":
        values = []
        for part in parts:
            backing = part.new_empty((2 * part.shape[0], 2 * part.shape[1]))
            view = backing[::2, ::2]
            view.copy_(part)
            assert not view.is_contiguous()
            values.append(view)
    else:
        values = [part.clone() for part in parts]
        if layout == "empty_uses":
            values = [source[:0], values[0], source[:0], *values[1:], source[:0]]
        elif layout == "mixed":
            # Even an excluded part contributes to torch.cat's dtype promotion.
            values[1] = values[1].bfloat16()
    # All rows of the middle nonempty use are padding. The active rows interleave
    # the other uses, so a simple per-use concatenation cannot produce this order.
    order = torch.tensor([7, 1, 8, 0], device=ordered_rows_device)
    original = [value.clone() for value in values]
    expected = torch.cat(values).index_select(0, order)
    actual = CanonicalBackwardSession._ordered_rows(values, order)
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert actual.device == expected.device
    assert actual.stride() == expected.stride()
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    for value, before in zip(values, original, strict=True):
        assert torch.equal(value.contiguous().view(torch.uint8), before.view(torch.uint8))


def test_canonical_ordered_rows_preserves_float_bits(ordered_rows_device, deterministic_row_copy):
    from rl_engine.ops.autograd.canonical_backward import CanonicalBackwardSession

    # Include signed zero, subnormal values, infinities, and distinct NaN payloads.
    bits = torch.tensor(
        [
            [0, -2147483648, 0x7FC00001],
            [1, -2147483647, 0x7FC12345],
            [0x7FA00001, -4194303, 0x7F800000],
            [-8388608, 0x3F800000, -1082130432],
        ],
        dtype=torch.int32,
        device=ordered_rows_device,
    )
    values = [bits[:2].view(torch.float32).clone(), bits[2:].view(torch.float32).clone()]
    order = torch.tensor([2, 0, 3, 1], device=ordered_rows_device)
    actual = CanonicalBackwardSession._ordered_rows(values, order)
    assert torch.equal(actual.view(torch.int32), bits.index_select(0, order))


def test_canonical_multi_use_rows_preserve_reducer_and_bias_sharing(
    ordered_rows_device, deterministic_row_copy, monkeypatch
):
    from rl_engine.ops.autograd import canonical_backward

    # Exercise the session with independent allocations and two parameter dtypes.
    # Explicit expected indices avoid using the implementation's sorting as an oracle.
    device = ordered_rows_device
    if device == "cuda":
        monkeypatch.setattr(canonical_backward, "_DIRECT_ROW_COPY_MIN_BYTES", 0)
    keys = [
        torch.tensor([[1, 2], [0, 1], [1, 0]], device=device),
        torch.full((2, 2), -1, device=device, dtype=torch.int64),
        torch.tensor([[0, 2], [0, 0], [1, 1]], device=device),
    ]
    order = torch.tensor([6, 1, 5, 2, 7, 0], device=device)
    with canonical_backward_session() as session:
        parameters = []
        for index, dtype in enumerate((torch.float32, torch.bfloat16)):
            name = f"weight.{index}"
            source = torch.arange(40, device=device).reshape(8, 5).to(dtype) + 8 * index
            grad = (
                torch.arange(16, device=device, dtype=torch.float32).reshape(8, 2) + 16 * index
            ) * 0.5
            rows = [part.clone() for part in source.split((3, 2, 3))]
            grads = [part.clone() for part in grad.split((3, 2, 3))]
            for use_keys in keys:
                contribution = object()
                session.register(name, use_keys, contribution=contribution)
                session.register(f"{name}.bias", use_keys, contribution=contribution)
            parameters.append((name, rows, grads, source, grad))

        for name, rows, grads, source, grad in parameters:
            expected_rows = source.index_select(0, order)
            expected_grads = grad.index_select(0, order)
            normalized_grads = []

            def weight_reducer(ordered_rows, ordered_grads):
                assert ordered_rows.dtype == source.dtype
                assert torch.equal(ordered_rows.view(torch.uint8), expected_rows.view(torch.uint8))
                assert_bytes(ordered_grads, expected_grads)
                normalized_grads.append(ordered_grads)
                return (ordered_grads.unsqueeze(2) * ordered_rows.float().unsqueeze(1)).sum(0)

            def bias_reducer(ordered_grads):
                assert len(normalized_grads) == 1
                assert ordered_grads is normalized_grads[0]
                return ordered_grads.sum(0)

            # The all-padding use arrives last; registration order defines row offsets.
            for submission, slot in enumerate((2, 0, 1)):
                dweight = session.submit_linear(name, slot, rows[slot], grads[slot], weight_reducer)
                dbias = session.submit_rows(f"{name}.bias", slot, grads[slot], bias_reducer)
                if submission < 2:
                    assert dweight is None and dbias is None
                else:
                    expected_weight = (
                        expected_grads.unsqueeze(2) * expected_rows.float().unsqueeze(1)
                    ).sum(0)
                    assert_bytes(dweight, expected_weight)
                    assert_bytes(dbias, expected_grads.sum(0))
            assert torch.equal(torch.cat(rows).view(torch.uint8), source.view(torch.uint8))
            assert_bytes(torch.cat(grads), grad)
        session.validate_complete()
        assert not session._normalized


@pytest.mark.parametrize(
    "device,uses,threshold_offset,expected_direct",
    [
        pytest.param("cpu", 2, 0, False, id="cpu-fallback"),
        pytest.param("cuda", 2, 0, True, id="at-threshold"),
        pytest.param("cuda", 2, 1, False, id="below-threshold"),
        pytest.param("cuda", 1, 0, False, id="single-use-fallback"),
        pytest.param("cuda", 2, None, False, id="default-small-fallback"),
    ],
)
def test_canonical_direct_row_copy_routing(
    device, uses, threshold_offset, expected_direct, monkeypatch
):
    from rl_engine.ops.autograd import canonical_backward

    if device == "cuda" and (not torch.cuda.is_available() or torch.version.hip is not None):
        pytest.skip("requires NVIDIA CUDA")
    source = torch.arange(20, dtype=torch.float32, device=device).reshape(4, 5)
    grad = torch.arange(8, dtype=torch.float32, device=device).reshape(4, 2)
    keys = torch.tensor([[1, 1], [0, 1], [-1, -1], [0, 0]], device=device)
    order = torch.tensor([3, 1, 0], device=device)
    rows = [part.clone() for part in source.chunk(uses)]
    grads = [part.clone() for part in grad.chunk(uses)]
    if threshold_offset is not None:
        # Count physical rows, including padding, without allocating a large input.
        threshold = source.numel() * source.element_size() + threshold_offset
        monkeypatch.setattr(canonical_backward, "_DIRECT_ROW_COPY_MIN_BYTES", threshold)
    calls = []
    original = canonical_backward.CanonicalBackwardSession._ordered_rows

    def observe(values, selected_order):
        calls.append(selected_order.clone())
        return original(values, selected_order)

    monkeypatch.setattr(
        canonical_backward.CanonicalBackwardSession, "_ordered_rows", staticmethod(observe)
    )

    def reducer(ordered_rows, ordered_grads):
        assert_bytes(ordered_rows, source.index_select(0, order))
        assert_bytes(ordered_grads, grad.index_select(0, order))
        return ordered_rows.clone()

    with canonical_backward_session() as session:
        slots = [session.register("weight", part) for part in keys.chunk(uses)]
        for submission, slot in enumerate(reversed(slots)):
            result = session.submit_linear("weight", slot, rows[slot], grads[slot], reducer)
            if submission < uses - 1:
                assert result is None
        session.validate_complete()
    assert_bytes(result, source.index_select(0, order))
    assert len(calls) == int(expected_direct)
    if calls:
        assert torch.equal(calls[0], order)
    assert_bytes(torch.cat(rows), source)
    assert_bytes(torch.cat(grads), grad)


@requires_sm90
@pytest.mark.parametrize("rows,hidden,outputs", [(17, 4096, 128), (4096, 64, 32)])
def test_existing_canonical_linear_bf16_call_preserves_accuracy_and_bi(rows, hidden, outputs):
    from rl_engine.ops.gemm.canonical_linear import canonical_linear_fp32

    generator = torch.Generator(device="cuda").manual_seed(420)
    x = (torch.randn(rows, hidden, generator=generator, device="cuda") * 0.125).bfloat16()
    weight = (torch.randn(outputs, hidden, generator=generator, device="cuda") * 0.0625).bfloat16()
    grad = torch.randn(rows, outputs, generator=generator, device="cuda") * 0.0625
    keys = logical_keys(rows, "cuda")

    def run(cuts):
        inputs, parameter = [value.detach().clone().requires_grad_() for value in (x, weight)]
        with canonical_backward_session() as session:
            # Preserve the existing call shape without bias or a custom matmul.
            values = [
                canonical_linear_fp32(
                    inputs.index_select(0, indices),
                    parameter,
                    keys.index_select(0, indices),
                    parameter_id="existing_linear.weight",
                    family="triton",
                )
                for indices in cuts
            ]
            torch.autograd.backward(values, [grad.index_select(0, indices) for indices in cuts])
            session.validate_complete()
        output = torch.empty(rows, outputs, dtype=torch.float32, device="cuda")
        for indices, value in zip(cuts, values, strict=True):
            output.index_copy_(0, indices, value.detach())
        return output, inputs.grad, parameter.grad

    baseline = run([torch.arange(rows, device="cuda")])
    order = torch.randperm(rows, generator=generator, device="cuda")
    for cuts in ([order], list(torch.tensor_split(order, 3))):
        reordered = run(cuts)
        for actual, expected in zip(reordered, baseline, strict=True):
            assert_bytes(actual, expected)
    assert baseline[0].dtype == torch.float32
    assert baseline[1].dtype == baseline[2].dtype == torch.bfloat16

    cx, cw, cg = [value.detach().cpu().float() for value in (x, weight, grad)]
    reference = (
        _reference_matmul_fp32(cx, cw.t()),
        _reference_matmul_fp32(cg, cw),
        _reference_matmul_fp32(cg.t(), cx),
    )
    assert_accuracy(baseline[0], reference[0], "forward_accuracy")
    threshold = load_contract()["judgments"]["gradient_accuracy"]["by_op_class"]["reduction"][
        "bfloat16"
    ]
    for actual, expected in zip(baseline[1:], reference[1:], strict=True):
        torch.testing.assert_close(
            actual.cpu().float(), expected, atol=threshold["atol"], rtol=threshold["rtol"]
        )


@requires_sm90
@pytest.mark.parametrize("k_size", [129, 257])
def test_chunked_gemm_workspace_slices_preserve_strided_inputs(monkeypatch, k_size):
    from rl_engine.backends.shared.triton.gemm import det_gemm as shared_gemm

    generator = torch.Generator(device="cuda").manual_seed(420)
    rows, columns = 17, 33
    a = torch.randn(k_size, 2 * rows, generator=generator, device="cuda").mul_(0.125)[:, ::2].t()
    b = torch.randn(k_size, 2 * columns, generator=generator, device="cuda").mul_(0.0625)[:, ::2]
    assert not a.is_contiguous() and not b.is_contiguous()
    baseline = shared_gemm._triton_chunked_gemm_fp32(a, b)
    chunks = math.ceil(k_size / shared_gemm._FP32_CHUNK_K)
    # Allow five output rows per workspace, so all 17 rows require four slices.
    budget = chunks * columns * 5
    assert budget < chunks * rows * columns < shared_gemm._MAX_TREE_WORKSPACE_ELEMENTS
    monkeypatch.setattr(shared_gemm, "_MAX_TREE_WORKSPACE_ELEMENTS", budget)
    sliced = shared_gemm._triton_chunked_gemm_fp32(a, b)
    assert_bytes(sliced, baseline)
    assert_accuracy(sliced, _reference_matmul_fp32(a, b), "forward_accuracy")


@requires_sm90
def test_batch_placement_and_unrelated_rows():
    op = backend_op("output")
    x, weight, bias, grad = projection_data("output", 39)
    x = x.reshape(3, 13, 5376)
    grad = grad.reshape(3, 13, 96)
    single = run(op, (x[1], weight, bias, grad[1]), logical_keys(13, "cuda"))
    x.requires_grad_(True)
    # Frozen parameters exercise ordinary autograd without a parameter session.
    output = op(x, weight, bias)
    output.backward(grad)
    assert_bytes(output[1], single[0])
    assert_bytes(x.grad[1], single[1])
    with torch.no_grad():
        changed = x.detach().clone()
        changed[0].add_(5)
        changed[2].sub_(7)
        assert_bytes(op(changed, weight, bias)[1], output[1])


@requires_sm90
@pytest.mark.parametrize("with_bias", [False, True])
def test_projection_then_video_index_select(with_bias):
    # PyTorch selection is a test-only integration reference for packed_index_select.
    x, weight, bias, _ = projection_data("output", 51)
    x = x.reshape(3, 17, 5376).requires_grad_()
    weight.requires_grad_(True)
    bias = bias.requires_grad_() if with_bias else None
    video_indices = torch.tensor([1, 8, 3, 16, 10], device="cuda")
    generator = torch.Generator(device="cuda").manual_seed(422)
    selected_grad = torch.randn(3, 5, 96, generator=generator, device="cuda") * 0.0625
    with canonical_backward_session() as session:
        full = backend_op("output")(
            x,
            weight,
            bias,
            logical_keys=logical_keys(51, "cuda"),
            parameter_id="proj_out",
        )
        selected = full.index_select(1, video_indices)
        selected.backward(selected_grad)
        session.validate_complete()
    cx, cw = [t.detach().cpu().requires_grad_() for t in (x, weight)]
    cb = None if bias is None else bias.detach().cpu().requires_grad_()
    reference = NativeVideoOutputProjectionFP32Op()(cx, cw, cb)
    reference_selected = reference.index_select(1, video_indices.cpu())
    reference_selected.backward(selected_grad.cpu())
    assert_result_accuracy(
        (selected, x.grad, weight.grad, None if bias is None else bias.grad),
        (reference_selected, cx.grad, cw.grad, None if cb is None else cb.grad),
    )
    unused = torch.ones(17, dtype=torch.bool, device="cuda")
    unused[video_indices] = False
    assert torch.count_nonzero(x.grad[:, unused]) == 0
    # An explicit full gradient gives the same projection VJP as unique row selection.
    full_grad = torch.zeros_like(full)
    full_grad.index_copy_(1, video_indices, selected_grad)
    explicit = run(
        backend_op("output"),
        (x.detach().reshape(51, 5376), weight, bias, full_grad.reshape(51, 96)),
        logical_keys(51, "cuda"),
    )
    assert_bytes(x.grad.reshape(51, 5376), explicit[1])
    assert_bytes(weight.grad, explicit[2])
    assert_bytes(None if bias is None else bias.grad, explicit[3])

    # Move rows and their logical keys together. Remap video_indices so selection
    # still returns the same logical video rows in the same order.
    order = torch.randperm(17, generator=generator, device="cuda")
    inverse = order.argsort()
    px = x.detach().index_select(1, order).requires_grad_()
    pw = weight.detach().clone().requires_grad_()
    pb = None if bias is None else bias.detach().clone().requires_grad_()
    permuted_keys = logical_keys(51, "cuda").reshape(3, 17, 2).index_select(1, order).reshape(51, 2)
    with canonical_backward_session() as session:
        projected = backend_op("output")(
            px, pw, pb, logical_keys=permuted_keys, parameter_id="proj_out"
        )
        permuted_selection = projected.index_select(1, inverse.index_select(0, video_indices))
        permuted_selection.backward(selected_grad)
        session.validate_complete()
    assert_bytes(permuted_selection, selected)
    assert_bytes(px.grad.index_select(1, inverse), x.grad)
    assert_bytes(pw.grad, weight.grad)
    assert_bytes(None if pb is None else pb.grad, None if bias is None else bias.grad)
    assert torch.count_nonzero(px.grad[:, unused.index_select(0, order)]) == 0


@requires_sm90
def test_projection_rejects_mixed_devices():
    x, weight, bias, _ = projection_data("output", 2)
    with pytest.raises(ValueError, match="projection tensors must be on the same device"):
        backend_op("output")(x, weight.cpu(), bias)


def _layout(variant, frames, height, width, context_rows):
    """Build row counts and ranges from the pinned Diffusers 0.40.0 layout."""
    assert frames % 17 == 5 and height % 32 == width % 32 == 0
    rows_per_frame = (height // 32) * (width // 32)
    latent_frames = (frames - 5) // 17 * 5 + 2
    # Target audio uses the rounded latent grid; reference audio below instead
    # uses the waveform length padded to the audio VAE's 800-sample hop.
    target_audio = 2 * round(frames / 24 * 40)
    target_video = latent_frames * rows_per_frame
    cursor, video_ranges = context_rows, []
    if variant == "fl2va":
        video_ranges.append((cursor, cursor + 2 * rows_per_frame))
        cursor += 2 * rows_per_frame
    elif variant == "ref2va":
        image_rows = 9 * (2048 // 32) * (8192 // 32)
        video_ranges.append((cursor, cursor + image_rows))
        cursor += image_rows
        # The final 248-frame clip encodes 243 video frames, but its full audio.
        # Three clips total 15 seconds; each waveform is padded to 800 samples.
        for reference_frames in (56, 56, 248):
            cursor += 2 * math.ceil(int(reference_frames / 24 * 32000) / 800)
            reference_latents = (reference_frames - 5) // 17 * 5 + 2
            count = reference_latents * rows_per_frame
            video_ranges.append((cursor, cursor + count))
            cursor += count
    cursor += target_audio
    video_ranges.append((cursor, cursor + target_video))
    cursor += target_video
    return cursor, video_ranges


def _tensor_digest(tensor, row_order=None):
    """Hash all FP32 bytes in logical order without retaining a full CPU copy."""
    digest = hashlib.sha256()
    value = tensor.detach()
    for start in range(0, value.shape[0], 4096):
        chunk = (
            value[start : start + 4096]
            if row_order is None
            else value.index_select(0, row_order[start : start + 4096])
        )
        chunk = chunk.cpu().contiguous()
        assert torch.isfinite(chunk).all()
        digest.update(chunk.view(torch.int32).numpy().tobytes())
    return digest.hexdigest()


def _layout_accuracy(data, actual):
    """Check every result using the memory-bounded, full-K CPU reference."""
    from benchmarks.operators.gemm.benchmark_video_output_projection_fp32 import _reference

    assert_result_accuracy(actual, _reference(*data))


@requires_sm90
@pytest.mark.parametrize(
    "profiles",
    [
        pytest.param(("packed_62t",) * 2, id="two-equal-requests"),
        pytest.param(("packed_62t",) * 4, id="four-equal-requests"),
        pytest.param(("packed_62t", "345f"), id="two-different-length-requests"),
    ],
)
def test_packed_multi_request_accuracy_and_bi(profiles):
    # vLLM-Omni #5810, merged at d150a4fde77d15d466102323a4048b0a8631d74c:
    # one DiT request has text=9, video=62*12*21 and stereo audio=348*2.
    # Each request is padded independently to 64 rows before packed execution.
    short_video, short_audio = 62 * 12 * 21, 348 * 2
    short_rows = 9 + short_video + short_audio
    assert short_rows == 16329 and math.ceil(short_rows / 64) * 64 == 16384
    layouts = {
        "packed_62t": (short_rows, [(9 + short_audio, short_rows)]),
        "345f": _layout("t2va", 345, 768, 1344, 1024),
    }
    requests = [layouts[profile] for profile in profiles]
    padded_lengths = [math.ceil(rows / 64) * 64 for rows, _ in requests]
    total_rows = sum(padded_lengths)
    data = projection_data("output", total_rows, seed=420)
    keys = torch.full((total_rows, 2), -1, device="cuda", dtype=torch.int64)
    video_mask = torch.zeros(total_rows, dtype=torch.bool, device="cuda")
    request_indices = []
    cursor = 0
    for request_id, ((rows, video_ranges), padded) in enumerate(
        zip(requests, padded_lengths, strict=True)
    ):
        keys[cursor : cursor + rows, 0] = request_id
        keys[cursor : cursor + rows, 1] = torch.arange(rows, device="cuda")
        for start, end in video_ranges:
            video_mask[cursor + start : cursor + end] = True
        request_indices.append(torch.arange(cursor, cursor + padded, device="cuda"))
        cursor += padded
    # Non-video rows and per-request padding receive no selected-video gradient.
    data[3][~video_mask] = 0
    active = torch.nonzero(keys[:, 0] >= 0, as_tuple=True)[0]
    assert active.numel() == sum(rows for rows, _ in requests)

    def result_digest(result, active_rows):
        return tuple(
            _tensor_digest(value, active_rows if i < 2 else None) for i, value in enumerate(result)
        )

    op = backend_op("output")
    baseline = run(op, data, keys)
    # Exclude padding from the reference and check every active output/gradient.
    _layout_accuracy(
        (
            data[0].index_select(0, active),
            data[1],
            data[2],
            data[3].index_select(0, active),
        ),
        (
            baseline[0].index_select(0, active),
            baseline[1].index_select(0, active),
            baseline[2],
            baseline[3],
        ),
    )
    expected = result_digest(baseline, active)
    del baseline

    # Independent no-grad requests must reproduce each request's forward rows.
    # Parameter-gradient BI instead compares the same complete contribution set.
    with torch.no_grad():
        independent = torch.cat([op(data[0][ix], data[1], data[2]) for ix in request_indices])
    assert _tensor_digest(independent, active) == expected[0]
    del independent

    # All request forwards register before backward within the same session.
    per_request = run(op, data, keys, chunks=request_indices)
    assert result_digest(per_request, active) == expected
    del per_request
    generator = torch.Generator(device="cuda").manual_seed(421)
    reordered_requests = [
        ix[torch.randperm(ix.numel(), generator=generator, device="cuda")]
        for ix in reversed(request_indices)
    ]
    for cuts in ([torch.cat(reordered_requests)], reordered_requests):
        reordered = run(op, data, keys, chunks=cuts)
        assert result_digest(reordered, active) == expected
        del reordered

    # Add another 64 padding rows to every request, preserving active values,
    # identities, and upstream gradients. Padding never contributes to dW/dbias.
    padded_data = list(data)
    for position, width in ((0, 5376), (3, 96)):
        padded_data[position] = torch.cat(
            [
                torch.cat((data[position][ix], torch.zeros(64, width, device="cuda")))
                for ix in request_indices
            ]
        )
    padded_keys = torch.cat(
        [
            torch.cat((keys[ix], torch.full((64, 2), -1, device="cuda", dtype=torch.int64)))
            for ix in request_indices
        ]
    )
    padded_active = torch.nonzero(padded_keys[:, 0] >= 0, as_tuple=True)[0]
    padded_result = run(op, padded_data, padded_keys)
    assert result_digest(padded_result, padded_active) == expected


@pytest.mark.parametrize("gradient", ["weight", "bias"])
def test_projection_rejects_oversized_parameter_reduction(monkeypatch, gradient):
    pytest.importorskip("triton")
    from rl_engine.backends.shared.triton.gemm import det_gemm
    from rl_engine.backends.shared.triton.gemm.video_output_projection_fp32 import (
        projection_gemm_fp32,
    )

    reduction = 2097153
    rows, columns = (96, 5376) if gradient == "weight" else (1, 96)
    a = torch.empty((rows, reduction), device="meta")
    b = torch.empty((reduction, columns), device="meta")

    def unexpected_allocation(*args, **kwargs):
        raise AssertionError("oversized reduction must fail before workspace allocation")

    monkeypatch.setattr(det_gemm.torch, "empty", unexpected_allocation)
    with pytest.raises(ValueError, match=f"supports K <= 2097152; got K={reduction}"):
        projection_gemm_fp32(a, b)


def _run_layout(rows, video_ranges, *, permuted_chunks):
    # Regeneration keeps only one pass resident on the GPU. Outputs are represented
    # by complete byte digests on the host, not by another 12.6 GiB dX tensor.
    data = projection_data("output", rows)
    x, weight, bias, grad = data
    mask = torch.zeros(rows, dtype=torch.bool, device="cuda")
    for start, end in video_ranges:
        mask[start:end] = True
    grad[~mask] = 0
    keys = logical_keys(rows, "cuda")
    order = None
    if permuted_chunks:
        generator = torch.Generator(device="cuda").manual_seed(421)
        order = torch.randperm(rows, generator=generator, device="cuda")
        x = x.index_select(0, order)
        data[0] = x
        grad = grad.index_select(0, order)
        data[3] = grad
        keys = keys.index_select(0, order)
    x.requires_grad_(True)
    weight.requires_grad_(True)
    bias.requires_grad_(True)
    outputs = []
    with canonical_backward_session() as session:
        # Slices are views of x; concatenating cloned hidden states is unnecessary.
        cuts = (0, rows // 3, 2 * rows // 3, rows) if permuted_chunks else (0, rows)
        for start, end in zip(cuts[:-1], cuts[1:], strict=True):
            outputs.append(
                backend_op("output")(
                    x[start:end],
                    weight,
                    bias,
                    logical_keys=keys[start:end],
                    parameter_id="proj_out",
                )
            )
        torch.autograd.backward(
            outputs,
            [grad[start:end] for start, end in zip(cuts[:-1], cuts[1:], strict=True)],
        )
        session.validate_complete()
    actual = (torch.cat(outputs), x.grad, weight.grad, bias.grad)
    if not permuted_chunks:
        _layout_accuracy(data, actual)
    inverse = None if order is None else order.argsort()
    return tuple(
        _tensor_digest(value, inverse if index < 2 else None) for index, value in enumerate(actual)
    )


@requires_sm90
@pytest.mark.parametrize(
    "variant,frames,height,width,context_rows,expected_rows,expected_video_rows",
    [
        pytest.param("t2va", 124, 768, 1344, 1024, 38734, 37296, id="124f-768p"),
        pytest.param("t2va", 243, 1344, 768, 1024, 74410, 72576, id="243f-768p"),
        pytest.param("t2va", 345, 768, 1344, 1024, 104990, 102816, id="345f-768p"),
        pytest.param("fl2va", 345, 576, 1856, 1024, 110750, 108576, id="fl2va-default"),
        pytest.param("ref2va", 345, 576, 1856, 1024, 367986, 364608, id="ref2va-default"),
        pytest.param("fl2va", 345, 576, 1856, 262144, 371870, 108576, id="fl2va-context-limit"),
        pytest.param("ref2va", 345, 576, 1856, 262144, 629106, 364608, id="ref2va-context-limit"),
    ],
)
def test_task_layout_accuracy_and_bi(
    variant, frames, height, width, context_rows, expected_rows, expected_video_rows
):
    # L includes all conditioner rows, including reference vision tokens. The
    # largest profiles use the checkpoint's declared 262144-token context limit;
    # they are operator shape tests, not full-model inference or encoder tests.
    rows, video_ranges = _layout(variant, frames, height, width, context_rows)
    assert rows == expected_rows
    assert sum(end - start for start, end in video_ranges) == expected_video_rows
    torch.cuda.empty_cache()
    free_bytes, _ = torch.cuda.mem_get_info()
    # Five hidden-state-sized allocations cover input, dX, canonical payloads,
    # and sorting/indexing temporaries. Keep an additional 4 GiB headroom.
    required_bytes = 5 * rows * 5376 * 4 + 4 * 1024**3
    if free_bytes < required_bytes:
        pytest.skip(
            f"layout {rows} needs approximately {required_bytes / 1024**3:.1f} GiB free; "
            f"device has {free_bytes / 1024**3:.1f} GiB"
        )
    baseline = _run_layout(rows, video_ranges, permuted_chunks=False)
    torch.cuda.empty_cache()
    reordered = _run_layout(rows, video_ranges, permuted_chunks=True)
    assert reordered == baseline
