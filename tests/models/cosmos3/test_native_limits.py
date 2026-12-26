# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Error measures, limits and recorded attention kernels of the native Cosmos3 runs."""

import json
from math import inf

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from rl_engine.models.cosmos3.native_limits import (
    calibrate,
    check_kernels,
    measure_errors,
    observe_kernels,
)

ZEROS, REFERENCE = torch.zeros(4), torch.tensor([1.0, -1, 1, -1])


def test_errors():
    """The last value is off by -1, and the reference has a norm of 2 and an RMS of 1."""
    actual = torch.tensor([1.0, -1, 1, -2]).bfloat16()
    assert json.dumps(measure_errors(actual, REFERENCE)) == "[0.5, 1.0]"
    # The squares of these gradients are zero in FP32.
    assert measure_errors(2**-80 * actual, 2**-80 * REFERENCE) == (0.5, 1)
    assert measure_errors(torch.zeros(9), torch.ones(9)) == (1, 1)
    assert measure_errors(ZEROS, ZEROS) == (0, 0)
    assert measure_errors(actual, ZEROS) == (inf, inf)
    with pytest.raises(ValueError, match=r"^shape \(1,\), reference \(4,\)\Z"):
        measure_errors(actual[:1], REFERENCE)


def test_maxima():
    """Each measure has its largest value in another run."""
    spread = REFERENCE + 0.4375
    single = REFERENCE + torch.tensor([0, 0, 0, 0.75])
    runs = [({"x": value}, {"x": REFERENCE}) for value in (REFERENCE, spread, single)]
    for ordered in (runs, runs[::-1]):
        assert calibrate(ordered) == ({"x": (0.875, 1.5)}, {})


def test_invalid_threshold():
    """Twice a relative error of 0.5 is 1, which is not a limit."""
    wrong = REFERENCE + 0.5
    runs = [({"x": wrong, "y": ZEROS, "z": wrong}, {"x": REFERENCE, "y": ZEROS, "z": REFERENCE})]
    assert calibrate(runs) == ({"y": (0, 0)}, {"x": (0.5, 0.5), "z": (0.5, 0.5)})


def test_nan_error():
    runs = [({"x": REFERENCE * torch.nan}, {"x": REFERENCE})]
    with pytest.raises(ValueError, match=r"^x: the error is not a number\Z"):
        calibrate(runs)


@pytest.mark.parametrize("names", [("x", "y", "x", "x"), ("x", "x", "y", "y")])
def test_other_tensors(names):
    """In BF16 and FP32 of one input, and between two inputs."""
    first, second, third, fourth = ({name: REFERENCE} for name in names)
    with pytest.raises(ValueError, match="^the recorded runs have different tensors\\Z"):
        calibrate([(first, second), (third, fourth)])


def test_attention_kernels():
    """The kernel that ran counts. A comparison that records another one is rejected."""
    query = torch.ones(1, 2, 3, 8, requires_grad=True)

    def attend(*backends):
        for backend in backends:
            with sdpa_kernel(backend):
                scaled_dot_product_attention(query, query, query).sum().backward()

    math, flash = SDPBackend.MATH, SDPBackend.FLASH_ATTENTION
    observed = {
        "rollout": observe_kernels(lambda: attend(math)),
        "trainer": observe_kernels(lambda: attend(flash)),
        "both": observe_kernels(lambda: attend(flash, math)),
    }
    recorded = {
        "rollout": "attention_math",
        "trainer": "flash_attention_for_cpu",
        "both": "attention_math + flash_attention_for_cpu",
    }
    check_kernels(recorded, observed)
    message = r"^trainer: flash_attention_for_cpu ran, recorded "
    with pytest.raises(ValueError, match=message + r"attention_math\Z"):
        check_kernels(recorded | {"trainer": "attention_math"}, observed)
    with pytest.raises(ValueError, match=message + r"None\Z"):
        check_kernels({"rollout": "attention_math"}, observed)
    with pytest.raises(ValueError, match=r"^rollout: None ran, recorded \Z"):
        check_kernels({"rollout": ""}, {"rollout": observe_kernels(lambda: None)})
