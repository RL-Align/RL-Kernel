# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""H3 FP32 input projection: canonical linear, FP32 GEMM trees and the video patch layouts.

``test_video_projections_fp32.py`` holds the properties shared with the output projection.
"""

import pytest
import torch

from rl_engine.ops.gemm.canonical_linear import canonical_linear_fp32
from tests.ops.gemm._video_projection import (
    assert_accuracy,
    assert_bytes,
    backend_op,
    check_accuracy_and_bi,
    logical_keys,
    projection_data,
    requires_sm90,
    run,
)


def test_input_gradient_without_parameter_session():
    x = torch.ones(3, 2, requires_grad=True)
    weight = torch.ones(4, 2)
    canonical_linear_fp32(x, weight, None, parameter_id="w", family="pytorch").sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 4))


@requires_sm90
def test_row_placement_and_unrelated_rows():
    op, data = backend_op("input"), projection_data("input", 65)
    single = run(op, [data[0][:1], data[1], data[2], data[3][:1]], logical_keys(1, "cuda"))
    data[0][37] = data[0][0]
    data[3][37] = data[3][0]
    batch = run(op, data, logical_keys(65, "cuda"))
    assert_bytes(single[0][0], batch[0][37])
    assert_bytes(single[1][0], batch[1][37])
    changed = [t.clone() for t in data]
    changed[0][0:30] += 3
    changed[3][0:30] -= 2
    result = run(op, changed, logical_keys(65, "cuda"))
    assert_bytes(batch[0][37], result[0][37])
    assert_bytes(batch[1][37], result[1][37])


@requires_sm90
@pytest.mark.parametrize(
    "num_frames,latent_height,latent_width,expected_rows",
    [
        pytest.param(None, 48, 84, 13104, id="synthetic-t13"),
        pytest.param(124, 48, 84, 37296, id="124f-1344x768"),
        pytest.param(243, 84, 48, 72576, id="243f-768x1344"),
        pytest.param(345, 48, 84, 102816, id="345f-1344x768"),
    ],
)
def test_patch_path(num_frames, latent_height, latent_width, expected_rows):
    from rl_engine.reference.packing.video_patch_pack_unpack import NativeVideoPatchPackUnpackOp

    # Diffusers 0.40.0 maps F=17n+5 pixel frames to T=5n+2 latent frames.
    # T=13 retains the original synthetic case; the other cases use valid frame counts.
    latent_frames = 13
    if num_frames is not None:
        assert num_frames % 17 == 5 and num_frames <= 15 * 24
        latent_frames = (num_frames - 5) // 17 * 5 + 2
    torch.manual_seed(420)
    weight = torch.randn(5376, 96, device="cuda") * 0.0625
    bias = torch.randn(5376, device="cuda") * 0.125
    latent = torch.randn(
        1, 24, latent_frames, latent_height, latent_width, device="cuda", dtype=torch.bfloat16
    )
    x = NativeVideoPatchPackUnpackOp().pack(latent).reshape(-1, 96).float()
    assert x.shape == (expected_rows, 96)
    grad = torch.randn(x.shape[0], 5376, device="cuda") * 0.0625
    check_accuracy_and_bi("input", (x, weight, bias, grad))


@requires_sm90
@pytest.mark.parametrize("variant,expected_rows", [("fl2va", 108576), ("ref2va", 364608)])
def test_conditioned_patch_path(variant, expected_rows):
    from rl_engine.reference.packing.video_patch_pack_unpack import NativeVideoPatchPackUnpackOp

    # Diffusers 0.40.0: the default canvas rule reaches 1856x576 at aspect 23:7.
    # Both generated and reference videos use this rule; reference images use a
    # 2048-pixel short edge and allow 4:1, giving a maximum image of 8192x2048.
    # Latents use spatial /16 and each packed row covers a 2x2 latent patch.
    if variant == "fl2va":
        condition_shapes = [(1, 36, 116)] * 2
    else:
        # Nine images plus three videos reach the 12-file limit. The aligned
        # video lengths 56+56+243=355 frames fit the 15-second total at 24 FPS.
        reference_frames = (56, 56, 243)
        assert all(2 * 24 <= f <= 15 * 24 and f % 17 == 5 for f in reference_frames)
        assert sum(reference_frames) <= 15 * 24
        condition_shapes = [(1, 128, 512)] * 9 + [
            ((f - 5) // 17 * 5 + 2, 36, 116) for f in reference_frames
        ]
    target_shape = ((345 - 5) // 17 * 5 + 2, 36, 116)
    torch.manual_seed(420)
    pack = NativeVideoPatchPackUnpackOp().pack
    # Upstream concatenates all visual conditions before the generated video.
    x = torch.cat(
        [
            pack(torch.randn(1, 24, *shape, device="cuda", dtype=torch.bfloat16))
            .reshape(-1, 96)
            .float()
            for shape in condition_shapes + [target_shape]
        ]
    )
    assert x.shape == (expected_rows, 96)
    weight = torch.randn(5376, 96, device="cuda") * 0.0625
    bias = torch.randn(5376, device="cuda") * 0.125
    grad = torch.randn(expected_rows, 5376, device="cuda") * 0.0625
    check_accuracy_and_bi("input", (x, weight, bias, grad))


@requires_sm90
def test_fp32_tree_workspace_chunking(monkeypatch):
    from rl_engine.backends.shared.triton.gemm import det_gemm
    from rl_engine.backends.shared.triton.gemm.video_input_projection_fp32 import (
        projection_gemm_fp32,
    )

    a, b = torch.randn(7, 129, device="cuda"), torch.randn(129, 5, device="cuda")
    expected = projection_gemm_fp32(a, b)
    plan = det_gemm._build_tree_plan(129)
    monkeypatch.setattr(det_gemm, "_MAX_TREE_WORKSPACE_ELEMENTS", plan.node_count * 5 * 2)
    actual = projection_gemm_fp32(a, b)
    assert_bytes(actual, expected)
    monkeypatch.setattr(det_gemm, "_MAX_TREE_WORKSPACE_ELEMENTS", plan.node_count * 2)
    # Exercise output-column chunking when even one whole row exceeds budget.
    assert_bytes(projection_gemm_fp32(a, b), expected)


def test_cpu_fp32_reference_long_dot_accuracy():
    from rl_engine.reference.gemm.video_input_projection_fp32 import _reference_matmul_fp32

    generator = torch.Generator().manual_seed(420)
    a = torch.randn(3, 13104, generator=generator)
    b = torch.randn(13104, 5, generator=generator)
    expected = (a.double() @ b.double()).float()
    actual = _reference_matmul_fp32(a, b)
    assert actual.dtype == torch.float32
    assert_accuracy(actual, expected, "gradient_accuracy")


@requires_sm90
@pytest.mark.parametrize("k", [127, 128, 129, 5376, 13104, 32768, 32769, 102816])
def test_fp32_chunked_gemm_strides_and_workspace(k, monkeypatch):
    from rl_engine.backends.shared.triton.gemm import det_gemm
    from rl_engine.backends.shared.triton.gemm.video_input_projection_fp32 import (
        projection_gemm_fp32,
    )
    from rl_engine.reference.gemm.video_input_projection_fp32 import _reference_matmul_fp32

    # K=32769 adds the 257th partial; K=102816 covers the longest landscape layout.
    torch.manual_seed(420)
    a = torch.randn(k, 7, device="cuda").t()
    b = torch.randn(k, 96, device="cuda")
    expected = projection_gemm_fp32(a.contiguous(), b)
    actual = projection_gemm_fp32(a, b)
    assert_bytes(actual, expected)
    assert_accuracy(actual, _reference_matmul_fp32(a, b), "gradient_accuracy")
    chunks = (k + 127) // 128
    monkeypatch.setattr(det_gemm, "_MAX_TREE_WORKSPACE_ELEMENTS", chunks * 96 * 2)
    assert_bytes(projection_gemm_fp32(a, b), expected)


@requires_sm90
@pytest.mark.parametrize("rows", [1, 17, 129])
def test_forward_bias_fusion_preserves_fp32_rounding(rows):
    from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm_fp32

    x, weight, bias, _ = projection_data("input", rows)
    gemm = _triton_gemm_fp32
    rhs = weight.t().contiguous()
    expected = gemm(x, rhs) + bias
    actual = gemm(x, rhs, bias=bias)
    assert_bytes(actual, expected)
    with torch.no_grad():
        assert_bytes(backend_op("input")(x, weight, bias), expected)
