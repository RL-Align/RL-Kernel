# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The time features of pi0.5 have the bytes of RLinf 926e01daf04e.

Set ``RLINF`` to a checkout of that commit to compare with its own function as well as with the
copy below.
"""

import ast
import hashlib
import os
from pathlib import Path

import pytest
import torch

from rl_engine.ops.embedding.time_features import time_features
from rl_engine.validation.common.batch_invariance import bits_equal

pytestmark = pytest.mark.unit
RLINF_FILE = "rlinf/models/embodiment/openpi/pi0.py"
RLINF_SHA256 = "23b6710beec9307c0c5e541a8544fc7b0371102a3c9b053b4916aed623bbdf84"
DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    ),
]


def rollout_times(num_steps):
    """The time grid of RLinf's rollout, without the final zero."""
    return torch.linspace(1, 1 / num_steps, num_steps, dtype=torch.float32)


def evaluation_times(num_steps):
    """RLinf's evaluation loop adds the step in Python, which ends in other last bits."""
    times, t, dt = [], 1.0, -1.0 / num_steps
    while t >= -dt / 2:
        times.append(t)
        t += dt
    return torch.tensor(times, dtype=torch.float32)


GRIDS = {
    f"{grid.__name__}-{n}": grid(n)
    for grid in (rollout_times, evaluation_times)
    for n in (3, 4, 5, 10)
}


def posemb_sincos(pos, embedding_dim, min_period=4e-3, max_period=4.0):
    """Copy of RLinf's function (Apache-2.0) with ``pytorch_numerics=False``."""
    fraction = torch.linspace(0.0, 1.0, embedding_dim // 2, device=pos.device, dtype=torch.float32)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = torch.einsum("i,j->ij", pos.float(), 1.0 / period * 2 * torch.pi)
    return torch.cat([torch.sin(sinusoid_input), torch.cos(sinusoid_input)], dim=-1).to(pos.dtype)


@pytest.fixture(scope="module", params=["copy", "RLINF"])
def rlinf_function(request):
    if request.param == "copy":
        return posemb_sincos
    if "RLINF" not in os.environ:
        pytest.skip("RLINF is not set")
    source = Path(os.environ["RLINF"], RLINF_FILE).read_bytes()
    assert hashlib.sha256(source).hexdigest() == RLINF_SHA256, "RLINF is another commit"
    # The file imports einops and RLinf, so only this function runs.
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if getattr(n, "name", "") == "posemb_sincos"]
    namespace = {"torch": torch}
    exec(compile(tree, RLINF_FILE, "exec"), namespace)
    return namespace["posemb_sincos"]


def features_in_fp64(time, width):
    """vLLM-Omni's form: FP64, then a cast."""
    period = 4e-3 * 1000 ** torch.linspace(
        0, 1, width // 2, dtype=torch.float64, device=time.device
    )
    angle = time.double()[:, None] * (2 * torch.pi / period)
    return torch.cat([angle.sin(), angle.cos()], -1).float()


def features_in_another_order(time, width):
    """The time is multiplied before the division by the period."""
    period = 4e-3 * 1000 ** torch.linspace(
        0, 1, width // 2, dtype=torch.float32, device=time.device
    )
    angle = 2 * torch.pi * time[:, None] / period
    return torch.cat([angle.sin(), angle.cos()], -1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("grid", GRIDS)
def test_rlinf_bytes(grid, device, rlinf_function):
    times = GRIDS[grid].to(device)
    for time in (times, *times.split(1)):
        expected = rlinf_function(time, 1024)
        assert bits_equal(time_features(time, 1024), expected)
        for wrong in (features_in_fp64, features_in_another_order):
            assert not bits_equal(wrong(time, 1024), expected)


@pytest.mark.parametrize("device", DEVICES)
def test_width_and_periods(device, rlinf_function):
    time = rollout_times(10).to(device)
    for arguments in ((768,), (256, 1e-2, 10.0)):
        assert bits_equal(time_features(time, *arguments), rlinf_function(time, *arguments))


@pytest.mark.parametrize(
    "time, width",
    [
        pytest.param(torch.ones(2, dtype=torch.bfloat16), 8, id="BF16"),
        pytest.param(torch.ones(2, dtype=torch.float64), 8, id="FP64"),
        pytest.param(torch.ones(2, dtype=torch.int64), 8, id="time index"),
        pytest.param(torch.tensor(1.0), 8, id="rank 0"),
        pytest.param(torch.ones(2, 1), 8, id="rank 2"),
        pytest.param(torch.ones(2), 7, id="odd width"),
    ],
)
def test_rejects(time, width):
    with pytest.raises((TypeError, ValueError), match="time_features"):
        time_features(time, width)


@pytest.mark.parametrize("periods", [(4.0, 4e-3), (0.0, 4.0), (4e-3, float("inf"))])
def test_rejects_periods(periods):
    with pytest.raises(ValueError, match="time_features"):
        time_features(torch.ones(2), 8, *periods)
