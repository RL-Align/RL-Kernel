# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen-Image 2.1 RoPE: positions, CPU tables and rotated Q/K."""

import pytest
import torch

from rl_engine.models.qwen_image21.rope_3axis import (
    AXES_DIMS,
    HEAD_WIDTH,
    apply_rope,
    build_rope_table,
    prepare_rope_table,
    prepare_rope_table_batch,
    rope_3axis,
    rope_positions,
    rope_positions_batch,
    rope_readback,
    rope_table_readback,
)
from rl_engine.ops.rope import multi_axis_rope as multi_axis_module
from rl_engine.ops.rope.multi_axis_rope import get_multi_axis_rope_op


def assert_bits(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def diffusers_axis_tables(axes_dims=AXES_DIMS, theta=10000):
    pos_index = torch.arange(8192)
    neg_index = torch.arange(1024).flip(0) * -1 - 1

    def rope_params(index, dim):
        inv_freq = 1.0 / torch.pow(theta, torch.arange(0, dim, 2, dtype=torch.float32).div(dim))
        freqs = torch.outer(index, inv_freq)
        return torch.polar(torch.ones_like(freqs), freqs)

    return [
        torch.cat((rope_params(pos_index, dim), rope_params(neg_index, dim))) for dim in axes_dims
    ]


def diffusers_table(positions, *, axes_dims=AXES_DIMS, theta=10000):
    tables = diffusers_axis_tables(axes_dims, theta)
    parts = []
    for axis, table in enumerate(tables):
        index = positions[:, axis]
        lookup = torch.where(index >= 0, index, 8192 + (index + 1024))
        parts.append(table[lookup])
    cis = torch.cat(parts, dim=-1)
    return cis.real.contiguous(), cis.imag.contiguous()


def complex_reference(x, cos, sin, *, transpose=False):
    half = x.shape[-1] // 2
    pairs = x.double().reshape(*x.shape[:-1], half, 2)
    z = torch.view_as_complex(pairs.contiguous())
    phase = torch.complex(cos.double(), sin.double()).unsqueeze(-2)
    if transpose:
        phase = phase.conj()
    return torch.view_as_real(z * phase).flatten(-2)


def test_positions_text_condition_target_sequence():
    segments = [
        ("text", 2),
        ("image", 3, 5),
        ("text", 1),
        ("image", 2, 2),
        ("text", 2),
    ]
    positions = rope_positions(segments)
    assert positions.dtype == torch.int64 and positions.device.type == "cpu"
    assert positions.shape == (24, 3)
    assert positions[0].tolist() == [0, 0, 0]
    assert positions[1].tolist() == [1, 1, 1]
    # Image frame is frozen at the position reached by preceding text.
    image = positions[2:17]
    assert image[:, 0].unique().tolist() == [2]
    expected_h = [h for h in range(-2, 1) for _ in range(5)]
    expected_w = [w for _ in range(3) for w in range(-3, 2)]
    assert image[:, 1].tolist() == expected_h
    assert image[:, 2].tolist() == expected_w
    assert positions[17].tolist() == [7, 7, 7]
    assert positions[18:22, 0].unique().tolist() == [8]
    assert positions[18:22, 1].tolist() == [-1, -1, 0, 0]
    assert positions[18:22, 2].tolist() == [-1, 0, -1, 0]
    assert positions[22].tolist() == [10, 10, 10]
    assert positions[23].tolist() == [11, 11, 11]


def diffusers_grid_coords(height, width):
    """Independent grid from QwenImage21Rope.forward at 423ab90580b2."""
    h_coords = torch.arange(height) - (height - height // 2)
    w_coords = torch.arange(width) - (width - width // 2)
    return [(int(h), int(w)) for h in h_coords for w in w_coords]


def test_odd_image_dimensions_match_diffusers_negative_side():
    single = rope_positions([("image", 1, 1)])
    assert single.tolist() == [[0, -1, -1]]
    assert [tuple(row) for row in single[:, 1:].tolist()] == diffusers_grid_coords(1, 1)
    positions = rope_positions([("image", 3, 5)])
    assert positions[:, 0].tolist() == [0] * 15
    assert [tuple(row) for row in positions[:, 1:].tolist()] == diffusers_grid_coords(3, 5)
    assert positions[:, 1].tolist() == [-2] * 5 + [-1] * 5 + [0] * 5
    assert positions[:, 2].tolist() == [-3, -2, -1, 0, 1] * 3


def test_table_matches_diffusers_fp32_bits():
    positions = rope_positions(
        [("text", 3), ("image", 3, 5), ("text", 2), ("image", 4, 4), ("text", 1)]
    )
    cos, sin = build_rope_table(positions)
    expected_cos, expected_sin = diffusers_table(positions)
    assert_bits(cos, expected_cos)
    assert_bits(sin, expected_sin)
    assert cos.dtype == sin.dtype == torch.float32
    assert cos.shape == sin.shape == (positions.shape[0], HEAD_WIDTH // 2)


def test_sample_text_length_controls_image_frame():
    """Padding text must never move an image token."""
    short_segments = [("text", 2), ("image", 2, 2)]
    long_segments = [("text", 5), ("image", 2, 2)]
    short = rope_positions(short_segments)
    long = rope_positions(long_segments)
    assert short[-4:, 0].unique().tolist() == [2]
    assert long[-4:, 0].unique().tolist() == [5]
    # A real padded batch: sample 0 has 6 valid tokens and 3 padding slots.
    mask = torch.tensor(
        [
            [True, True, True, True, True, True, False, False, False],
            [True, True, True, True, True, True, True, True, True],
        ]
    )
    positions = rope_positions_batch([short_segments, long_segments], attention_mask=mask)
    assert positions.shape == (2, 9, 3) and positions.device.type == "cpu"
    assert positions[0, :6].tolist() == short.tolist()
    assert positions[0, 6:].tolist() == [[0, 0, 0]] * 3
    assert positions[1].tolist() == long.tolist()
    assert positions[0, :6][-4:, 0].unique().tolist() == [2]

    table = prepare_rope_table_batch(
        [short_segments, long_segments], attention_mask=mask, device="cpu"
    )
    single = prepare_rope_table(short_segments, device="cpu")
    assert_bits(table.cos[0, :6], single.cos)
    assert_bits(table.sin[0, :6], single.sin)
    x = torch.randn(2, 9, 2, HEAD_WIDTH, generator=torch.Generator().manual_seed(11))
    padded_out = rope_3axis(x, table, backend="reference")
    unpadded_out = rope_3axis(x[0:1, :6], single, backend="reference")
    assert_bits(padded_out[0:1, :6], unpadded_out)


def test_swap_height_and_width_changes_table():
    a = rope_positions([("text", 1), ("image", 3, 5)])
    b = rope_positions([("text", 1), ("image", 5, 3)])
    ca, sa = build_rope_table(a)
    cb, sb = build_rope_table(b)
    assert not torch.equal(ca, cb) or not torch.equal(sa, sb)


def test_table_build_ignores_default_device_and_has_cpu_architecture():
    multi_axis_module._axis_tables.cache_clear()
    mask = torch.ones((1, 6), dtype=torch.bool)
    try:
        with torch.device("meta"):
            positions = rope_positions([("text", 2), ("image", 2, 2)])
            batch_positions = rope_positions_batch(
                [[("text", 2), ("image", 2, 2)]], attention_mask=mask
            )
            cos, sin = build_rope_table(positions, device="cpu")
        assert positions.device.type == "cpu" and batch_positions.device.type == "cpu"
        assert cos.device.type == "cpu" and sin.device.type == "cpu"
        readback = rope_table_readback(positions, cos, sin)
        assert readback["operator"] == "rope_table"
        assert readback["kernel"] == "rl_engine.ops.rope.multi_axis_rope.build_multi_axis_cos_sin"
        assert readback["architecture"] == "cpu"
        assert readback["dtype"] == "float32"
        assert readback["working_dtype"] == "float32"
        assert readback["shape"] == (HEAD_WIDTH,)
        assert readback["table_shape"] == (positions.shape[0], HEAD_WIDTH // 2)
        assert readback["table_revision"] == "423ab90580b2"
        assert readback["fallback"] is False
    finally:
        multi_axis_module._axis_tables.cache_clear()


def test_table_readback_reports_actual_storage():
    positions = rope_positions([("text", 2), ("image", 2, 2)])
    cos, sin = build_rope_table(positions, device="cpu")
    meta_cos, meta_sin = cos.to("meta"), sin.to("meta")
    trace = rope_table_readback(positions, meta_cos, meta_sin)
    assert trace["requested_architecture"] == "cpu"
    assert trace["actual_architecture"] == "meta"
    assert trace["architecture"] == "meta"
    assert trace["dtype"] == "float32"
    assert trace["shape"] == (HEAD_WIDTH,)
    assert trace["fallback"] is True
    assert "cpu" in trace["fallback_reason"]
    trace = rope_table_readback(positions, meta_cos, meta_sin, requested_device="meta")
    assert trace["requested_architecture"] == "meta"
    assert trace["actual_architecture"] == "meta"
    assert trace["fallback"] is True
    bf16_cos, bf16_sin = cos.to(torch.bfloat16), sin.to(torch.bfloat16)
    trace = rope_table_readback(positions, bf16_cos, bf16_sin)
    assert trace["dtype"] == "bfloat16"
    assert trace["architecture"] == "cpu"
    assert trace["fallback"] is True
    assert "float32" in trace["fallback_reason"]
    meta_table = prepare_rope_table([("text", 2), ("image", 2, 2)], device="meta")
    meta_trace = meta_table.trace()
    assert meta_trace["requested_architecture"] == "meta"
    assert meta_trace["actual_architecture"] == "meta"
    assert meta_trace["fallback"] is True
    for bad_cos, bad_sin in (
        (cos[:0], sin[:0]),
        (cos[:, :32], sin[:, :32]),
        (cos[0], sin[0]),
    ):
        try:
            rope_table_readback(positions, bad_cos, bad_sin)
        except ValueError:
            pass
        else:
            raise AssertionError(f"malformed table accepted: {tuple(bad_cos.shape)}")


def test_position_range_is_enforced():
    at_limit = rope_positions([("text", 8192)])
    build_rope_table(at_limit)
    for segments in (
        [("text", 8193)],
        [("image", 2050, 2)],
    ):
        try:
            build_rope_table(rope_positions(segments))
        except ValueError as error:
            assert "positions exceed" in str(error)
        else:
            raise AssertionError(f"positions out of range accepted: {segments}")


def test_square_and_nonsquare_rotation_reference():
    gen = torch.Generator().manual_seed(19)
    for segments in (
        [("text", 3), ("image", 4, 4)],
        [("text", 2), ("image", 3, 5), ("text", 1)],
    ):
        table = prepare_rope_table(segments)
        positions = table.positions
        cos, sin = table.cos, table.sin
        x = torch.randn(2, positions.shape[0], 3, 128, generator=gen).to(torch.bfloat16)
        result = rope_3axis(x, table, backend="reference")
        ref = complex_reference(x, cos, sin)
        torch.testing.assert_close(result.double(), ref, atol=2e-2, rtol=1.6e-2)

        x.requires_grad_()
        grad = torch.randn_like(x)
        y = rope_3axis(x, table, backend="reference")
        dx = torch.autograd.grad(y, x, grad)[0]
        ref_dx = complex_reference(grad, cos, sin, transpose=True)
        torch.testing.assert_close(dx.double(), ref_dx, atol=2e-2, rtol=1.6e-2)

        # The shared rotation rounds once; the FP32 result is the pre-rounding value.
        fp32 = get_multi_axis_rope_op("reference").forward_fp32(x.detach(), cos, sin)
        assert_bits(y, fp32.to(torch.bfloat16))


def test_prepared_table_readback_and_rope_readback():
    segments = [("text", 2), ("image", 2, 2)]
    table = prepare_rope_table(segments, device="cpu")
    trace = table.trace()
    assert trace == table.readback()
    assert trace["operator"] == "rope_table"
    assert trace["architecture"] == "cpu"
    assert trace["compiled"] is False
    assert trace["prefix_cache"] is False
    assert trace["table_revision"] == "423ab90580b2"
    x = torch.randn(
        1, table.cos.shape[0], 2, HEAD_WIDTH, generator=torch.Generator().manual_seed(3)
    )
    info = rope_readback(x, backend="reference", requested_backend="reference")
    for key in (
        "operator",
        "requested_backend",
        "actual_backend",
        "kernel",
        "dtype",
        "shape",
        "architecture",
        "topology",
        "compiled",
        "prefix_cache",
        "fallback",
    ):
        assert key in info
    assert info["operator"] == "rope"
    assert info["requested_backend"] == "reference"
    assert info["actual_backend"].startswith("rlkernel.reference.")
    assert info["dtype"] == "float32"
    assert info["working_dtype"] == "float32"
    assert info["input_dtype"] == "float32"
    assert info["output_dtype"] == "float32"
    assert info["shape"] == (HEAD_WIDTH,)
    assert info["architecture"] == "cpu"
    assert info["table_revision"] == "423ab90580b2"
    assert info["fallback"] is False
    assert info["fallback_reason"] is None

    mismatched = rope_readback(x, backend="reference", requested_backend="cuda")
    assert mismatched["requested_backend"] == "cuda"
    assert mismatched["fallback"] is True


def test_prepared_table_caches_per_device_copies():
    table = prepare_rope_table([("text", 2), ("image", 2, 2)])
    cos_meta, sin_meta = table.tensors_for_device("meta")
    assert cos_meta.device.type == sin_meta.device.type == "meta"
    cos_again, sin_again = table.tensors_for_device(torch.device("meta"))
    assert cos_again is cos_meta and sin_again is sin_meta
    assert table.cos.device.type == "cpu" and table.sin.device.type == "cpu"
    assert table.trace()["architecture"] == "cpu"
    assert table.trace()["fallback"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cpu_prepared_table_rotates_cuda_input():
    table = prepare_rope_table([("text", 2), ("image", 2, 2)])
    assert table.cos.device.type == "cpu"
    x = torch.randn(
        2,
        table.cos.shape[0],
        2,
        HEAD_WIDTH,
        device="cuda",
        dtype=torch.bfloat16,
        generator=torch.Generator(device="cuda").manual_seed(17),
    )
    actual = rope_3axis(x, table, backend="reference")
    cos_cuda, sin_cuda = table.tensors_for_device(x.device)
    assert cos_cuda.device == sin_cuda.device == x.device
    expected = apply_rope(x, cos_cuda, sin_cuda, backend="reference")
    assert_bits(actual, expected)
    assert table.cos.device.type == "cpu"
    assert table.trace()["architecture"] == "cpu"
    assert table.trace()["fallback"] is False


def test_apply_rope_validates_x_and_table_alignment():
    table = prepare_rope_table([("text", 2), ("image", 2, 2)], device="cpu")
    x = torch.randn(1, table.cos.shape[0], 2, HEAD_WIDTH)
    for bad_x, message in (
        (x[0], "x must be"),
        (torch.randn(1, table.cos.shape[0], 2, 64), "head width"),
    ):
        try:
            apply_rope(bad_x, table, backend="reference")
        except ValueError as error:
            assert message in str(error)
        else:
            raise AssertionError(f"malformed x accepted: {tuple(bad_x.shape)}")
    try:
        apply_rope(x[:, :1], table, backend="reference")
    except ValueError as error:
        assert "table sequence length" in str(error)
    else:
        raise AssertionError("mismatched table sequence length accepted")
    batch_table = prepare_rope_table_batch(
        [[("text", 2), ("image", 2, 2)], [("text", 2), ("image", 2, 2)]]
    )
    try:
        apply_rope(x, batch_table, backend="reference")
    except ValueError as error:
        assert "table batch size" in str(error)
    else:
        raise AssertionError("mismatched table batch size accepted")
    for bad_sin, message in (
        (table.sin[:-1], "shapes must match"),
        (table.sin.to(torch.bfloat16), "share dtype and device"),
        (table.sin.to("meta"), "share dtype and device"),
    ):
        try:
            apply_rope(x, table.cos, bad_sin, backend="reference")
        except ValueError as error:
            assert message in str(error)
        else:
            raise AssertionError(f"malformed sin accepted: {tuple(bad_sin.shape)}")
    valid = apply_rope(x, table, backend="reference")
    assert valid.shape == x.shape


def test_rope_3axis_requires_prepared_table():
    x = torch.randn(1, 6, 2, HEAD_WIDTH)
    try:
        rope_3axis(x, [("text", 2), ("image", 2, 2)], backend="reference")
    except TypeError as error:
        assert "prepared Rope3AxisTable" in str(error)
    else:
        raise AssertionError("rope_3axis accepted an unprepared segment list")


def test_padding_mask_validation():
    samples = [[("text", 2)], [("text", 3)]]
    try:
        rope_positions_batch(samples)
    except ValueError as error:
        assert "attention_mask" in str(error)
    else:
        raise AssertionError("different lengths accepted without attention_mask")
    try:
        rope_positions_batch(samples, attention_mask=torch.tensor([[True, False], [True, True]]))
    except ValueError as error:
        assert "valid positions" in str(error)
    else:
        raise AssertionError("mismatched mask count accepted")
