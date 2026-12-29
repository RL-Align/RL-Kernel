# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Position table of Cosmos3 against the code of Diffusers v0.43.0."""

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.cosmos3.mrope_3d import mrope_positions, mrope_table
from rl_engine.validation.common.batch_invariance import bits_equal

EDGE_THETA, NANO_THETA = 100_000_000, 5_000_000
DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


def upstream_positions(num_text, grid, fps):
    """``get_3d_mrope_ids_text_tokens`` and ``get_3d_mrope_ids_vae_tokens``."""
    frames, height, width = grid
    text = torch.arange(num_text, dtype=torch.float32) + 0
    offset = num_text + 15000
    if frames > 1:
        time = torch.arange(frames, dtype=torch.float32) / (fps / 4) * (24.0 / 4) + offset
    else:
        time = torch.arange(frames) + offset
    patches = torch.stack(
        [
            time.view(-1, 1).expand(-1, height * width).flatten(),
            torch.arange(height).view(1, -1, 1).expand(frames, -1, width).flatten(),
            torch.arange(width).view(1, 1, -1).expand(frames, height, -1).flatten(),
        ]
    )
    return torch.cat([text.unsqueeze(0).expand(3, -1), patches], dim=1)


def upstream_table(positions, theta):
    """``Cosmos3VLTextRotaryEmbedding`` before its rounding to BF16."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
    inv_freq = inv_freq[None, None, :, None].expand(3, 1, -1, 1).to(positions.device)
    freqs = (inv_freq @ positions[:, None, None, :].float()).transpose(2, 3)
    interleaved = freqs[0]
    for dim, offset in enumerate((1, 2), start=1):
        interleaved[..., slice(offset, 60, 3)] = freqs[dim, ..., slice(offset, 60, 3)]
    return interleaved[0].cos(), interleaved[0].sin()


@pytest.mark.parametrize(
    "num_text, grid, fps",
    [
        (37, (1, 16, 16), 24.0),
        (300, (1, 34, 60), 24.0),
        (77, (24, 22, 40), 24.0),
        (77, (24, 22, 40), 30.0),
        (37, (48, 9, 7), 29.97),
    ],
)
def test_positions(num_text, grid, fps):
    rate = () if fps == 24 else (fps,)  # 24 is the default
    positions = mrope_positions(num_text, grid, *rate)
    assert bits_equal(positions, upstream_positions(num_text, grid, fps).float())


@pytest.mark.parametrize("fps", [0, -24, float("inf"), float("nan")])
def test_rejected_fps(fps):
    with pytest.raises(ValueError, match=f"^fps: {fps}, expected a positive finite number$"):
        mrope_positions(37, (6, 9, 20), fps)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("theta", [EDGE_THETA, NANO_THETA])
def test_table(theta, device):
    positions = mrope_positions(37, (6, 9, 20), 30.0).to(device)
    table = mrope_table(positions, theta)
    tier = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class="elementwise", dtype=torch.float32
    )
    for value, upstream in zip(table, upstream_table(positions, theta)):
        # The CPU can use another cosine for the last elements of a row.
        torch.testing.assert_close(value, upstream, atol=tier.atol, rtol=tier.rtol)
        assert device == "cpu" or bits_equal(value, upstream)
    # vLLM-Omni has integer positions for the text. FP32 does not hold this time.
    for dtype in (torch.int64, torch.float64):
        other = torch.tensor([[15038.92], [0], [0]], dtype=dtype, device=device)
        assert all(map(bits_equal, mrope_table(other, theta), mrope_table(other.float(), theta)))


def test_other_tables():
    """A BF16 default dtype on any device changes nothing. Wrong positions change the BF16 table."""
    grid = (6, 9, 20)
    positions = mrope_positions(37, grid, 30.0)
    table = mrope_table(positions, EDGE_THETA)
    torch.set_default_dtype(torch.bfloat16)
    try:
        for device in DEVICES:
            with torch.device(device):
                changed = mrope_table(positions, EDGE_THETA)
            assert all(map(bits_equal, changed, table))
    finally:
        torch.set_default_dtype(torch.float32)
    cos = table[0].bfloat16()
    # Swapped height and width, and frames without their rate.
    for wrong in (positions[[0, 2, 1]], mrope_positions(37, grid)):
        assert not torch.equal(mrope_table(wrong, EDGE_THETA)[0].bfloat16(), cos)
