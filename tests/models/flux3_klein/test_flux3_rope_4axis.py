# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for the FLUX.3 Image Klein rotary tables (RFC #1477 row 06).

``rope_cos_sin`` and ``apply_rope`` are copied below from the trainer model of Miles 300da2ae
(Apache-2.0), ``miles/backends/fsdp_utils/models/native/flux3_image/modeling.py``. Set
``FLUX3_MILES`` to that file to compare with the file itself, and ``FLUX3_SGLANG`` to
``stages/model_specific_stages/flux3_image.py`` of SGLang 9ac3a64545c4 (Apache-2.0) for its
position IDs.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import math
import os
from pathlib import Path

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.flux3_klein.rope_4axis import (
    image_position_ids,
    rope_table,
    text_position_ids,
)
from rl_engine.ops.rope.multi_axis_rope import multi_axis_rope

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
on_devices = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=needs_cuda)])
on_backends = pytest.mark.parametrize(
    "backend", ["reference", pytest.param("triton", marks=needs_cuda)]
)

BF16, FP32, FP64 = torch.bfloat16, torch.float32, torch.float64
AXES, THETA = (32, 32, 32, 32), 10000
CONTRACT = load_contract()
# CPU inductor imports setuptools, which a bare Python 3.10 environment can lack.
COMPILER = "inductor" if importlib.util.find_spec("setuptools") else "aot_eager"
PINNED = {
    "FLUX3_MILES": "57b4766dddeca3513f1174837cd3c9fd1207c7c219e962c808a848c9b0b412d0",
    "FLUX3_SGLANG": "defa90583231770173bfa83a9741d9660858bb2513504a11ed769ac39e8583e1",
}


@pytest.fixture(autouse=True, scope="module")
def _discard_the_first_cos():
    # torch 2.13: the first multi-threaded cos or sin of a CPU process can be inexact.
    torch.ones(1 << 20, dtype=FP64).cos()


def _miles_rope_cos_sin(ids, axes_dim=AXES, theta=THETA):
    angles = []
    for axis, dim in enumerate(axes_dim):
        scale = torch.arange(0, dim, 2, dtype=torch.float64, device=ids.device) / dim
        omega = 1.0 / (theta**scale)
        angles.append(torch.einsum("...n,d->...nd", ids[..., axis], omega))
    angles = torch.cat(angles, dim=-1)
    return torch.cat((torch.cos(angles), torch.sin(angles)), dim=-1).float()


def _miles_apply_rope(q, k, cos_sin, out_dtype):
    cos, sin = cos_sin[:, :, None].chunk(2, dim=-1)

    def rotate(x):
        pairs = x.float().reshape(*x.shape[:-1], -1, 2)
        even = cos * pairs[..., 0] + (-sin) * pairs[..., 1]
        odd = sin * pairs[..., 0] + cos * pairs[..., 1]
        return torch.stack((even, odd), dim=-1).reshape_as(x).to(out_dtype)

    return rotate(q), rotate(k)


def _pinned(variable: str, name: str):
    """Return one function of the file that ``variable`` names, or None without the variable."""
    path = os.environ.get(variable)
    if not path:
        return None
    source = Path(path).read_bytes()
    assert hashlib.sha256(source).hexdigest() == PINNED[variable], f"not the pinned {variable}"
    nodes = [n for n in ast.parse(source).body if getattr(n, "name", None) == name]
    assert len(nodes) == 1
    scope = {"math": math, "torch": torch}
    code = compile(ast.Module(nodes, []), path, "exec", flags=annotations.compiler_flag)
    exec(code, scope)
    return scope[name]


def _rotate_fp64(x, ids, transpose=False):
    """Rotate adjacent pairs as complex numbers, with angles that are never rounded to FP32."""
    steps = torch.arange(16, dtype=FP64, device=ids.device) / 16
    angles = (ids.double()[..., None] * THETA**-steps).flatten(-2)
    phase = torch.polar(torch.ones_like(angles), -angles if transpose else angles)
    pairs = x.double().reshape(*x.shape[:-1], -1, 2)
    return torch.view_as_real(torch.view_as_complex(pairs) * phase[:, :, None]).flatten(-2)


def _table(ids) -> torch.Tensor:
    return torch.cat(rope_table(ids), dim=-1)


def _differing(actual, expected) -> int:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    size = {FP32: torch.int32, BF16: torch.int16, torch.int64: torch.int64}[actual.dtype]
    return (actual.contiguous().view(size) != expected.contiguous().view(size)).sum().item()


def _ratio(actual, reference, judgment="forward_accuracy") -> float:
    """Largest error divided by the WS1 elementwise limit; a NaN or Inf gives infinity."""
    tier = resolve_tolerance(
        CONTRACT, judgment=judgment, op_class="elementwise", dtype=actual.dtype
    )
    error = (actual.double() - reference).abs() / (tier.atol + tier.rtol * reference.abs())
    return error.nan_to_num(nan=math.inf, posinf=math.inf).max().item()


def _joined_ids(height, width, text, device) -> torch.Tensor:
    image = image_position_ids(height, width, device)
    return torch.cat((image, text_position_ids(text, device).float()))


@on_devices
def test_position_ids(device):
    image = image_position_ids(2, 3, device)
    literal = [[0, 0, 0, 0], [0, 0, 0.5, 0], [0, 0, 1, 0]]
    literal += [[0, 0.5, 0, 0], [0, 0.5, 0.5, 0], [0, 0.5, 1, 0]]
    assert _differing(image, torch.tensor(literal, dtype=FP32, device=device)) == 0
    text = text_position_ids(3, device)
    doubled = torch.tensor(literal, dtype=FP32, device=device) * 4
    assert _differing(image_position_ids(2, 3, device, scale=2), doubled) == 0
    literal_text = [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2]]
    assert _differing(text, torch.tensor(literal_text, device=device)) == 0

    wide = [[0, row / 2, column / 2, 0] for row in range(48) for column in range(80)]
    wide = torch.tensor(wide, dtype=FP32, device=device)
    assert _differing(image_position_ids(48, 80, device), wide) == 0
    assert _differing(image_position_ids(48, 80, device, scale=1.0), wide) > 0
    for height, width in ((48, 80), (80, 48)):
        for scale in (FP32_TINY, FP32_MAX / 80):
            ids = image_position_ids(height, width, device, scale=scale)
            assert torch.isfinite(ids).all() and len(ids.unique(dim=0)) == height * width
    huge_int = image_position_ids(2, 3, device, scale=10**30)
    assert _differing(huge_int, image_position_ids(2, 3, device, scale=1e30)) == 0
    assert _differing(image_position_ids(80, 48, device), wide) > 0

    latent_ids = _pinned("FLUX3_SGLANG", "latent_ids")
    if latent_ids is not None:
        scaled_ids = _pinned("FLUX3_SGLANG", "scaled_ids")
        for height, width in ((64, 64), (48, 80), (80, 48)):
            pinned = scaled_ids(latent_ids(height, width, device), 0.5)
            assert _differing(image_position_ids(height, width, device), pinned) == 0


FP32_TINY, FP32_MAX = 2.0**-126, (2 - 2**-23) * 2.0**127
TABLE_CASES = ((64, 64), (48, 80), (80, 48), (512,), (8192,))


@on_devices
@pytest.mark.parametrize("case", TABLE_CASES, ids=lambda case: "x".join(map(str, case)))
def test_table_bytes(case, device):
    build = image_position_ids if len(case) == 2 else text_position_ids
    ids = build(*case, device)
    expected = _miles_rope_cos_sin(ids[None])[0]
    pinned = _pinned("FLUX3_MILES", "rope_cos_sin")
    if pinned is not None:
        assert _differing(pinned(ids[None], AXES, THETA)[0], expected) == 0

    cos, sin = rope_table(ids)
    for part in (cos, sin):
        assert part.shape == (len(ids), 64) and part.dtype == FP32 and part.device == ids.device
        assert part.is_contiguous() and not part.requires_grad and not part.is_inference()
    assert _differing(torch.cat((cos, sin), dim=-1), expected) == 0
    assert _differing(_table(ids[None]), expected[None]) == 0
    assert _differing(_table(ids - 3), _miles_rope_cos_sin(ids[None] - 3)[0]) == 0
    with torch.autocast(device, BF16):
        assert _differing(_table(ids), expected) == 0
    compiled = torch.compile(rope_table, backend=COMPILER)
    assert _differing(torch.cat(compiled(ids), dim=-1), expected) == 0
    assert _differing(torch.compile(lambda x: _table(x), backend=COMPILER)(ids), expected) == 0

    angles = ids.float()[..., None] * THETA ** -(torch.arange(16, device=device) / 16)
    angles = angles.flatten(-2)
    single = torch.cat((angles.cos(), angles.sin()), dim=-1)
    share = _differing(single, expected) / expected.numel()
    print(f"{case} {device}: FP32 table differs in {share:.2%}, x{_ratio(single, expected):.3f}")
    assert share > 0
    if len(case) == 2:
        height, width = case
        unscaled = image_position_ids(height, width, device, scale=1.0)
        assert _differing(_table(unscaled), expected) > 0
        if height != width:
            assert _differing(_table(image_position_ids(width, height, device)), expected) > 0


def _interleave_halves(x):
    return torch.stack(x.chunk(2, dim=-1), dim=-1).flatten(-2)


def _split_halves(x):
    return torch.cat((x[..., 0::2], x[..., 1::2]), dim=-1)


@pytest.mark.parametrize("dtype", [FP32, BF16], ids=["fp32", "bf16"])
@on_backends
def test_rotation_matches_miles(backend, dtype):
    device = "cpu" if backend == "reference" else "cuda"
    worst = {"after cast": 0.0, "gradient": 0.0}
    weakest = {"split halves": math.inf, "no 0.5": math.inf}
    apply_rope = _pinned("FLUX3_MILES", "apply_rope") or _miles_apply_rope
    for seed in range(20):
        generator = torch.Generator().manual_seed(seed)
        layouts = [(12, 12, 20), (8, 20, 4)] if seed % 2 else [(16, 9, 20), (9, 16, 20)]
        ids = torch.stack([_joined_ids(*layout, device) for layout in layouts])
        cos, sin = rope_table(ids)
        shape = (*ids.shape[:2], 24, 128)
        values = torch.randn(shape, generator=generator).to(device, dtype)
        grad = torch.randn(shape, generator=generator).to(device, BF16)

        x = values.clone().requires_grad_()
        rotated = multi_axis_rope(x, cos, sin, backend=backend)
        output = rotated.to(BF16)
        (dx,) = torch.autograd.grad(output, x, grad)
        other = values.clone().requires_grad_()
        miles, _ = apply_rope(other, other, _miles_rope_cos_sin(ids), BF16)
        (miles_dx,) = torch.autograd.grad(miles, other, grad)
        assert _differing(output, miles) == 0
        assert _differing(dx, miles_dx) == 0

        exact = _rotate_fp64(values, ids)
        exact_dx = _rotate_fp64(grad, ids, transpose=True)
        if dtype == FP32:
            worst["before cast"] = max(worst.get("before cast", 0.0), _ratio(rotated, exact))
        worst["after cast"] = max(worst["after cast"], _ratio(output, exact))
        worst["gradient"] = max(worst["gradient"], _ratio(dx, exact_dx, "gradient_accuracy"))
        for factor in (0.0, 0.5, 1.1):
            assert _ratio(dx * factor, exact_dx, "gradient_accuracy") > 1, factor

        shuffled = multi_axis_rope(_interleave_halves(values), cos, sin, backend=backend)
        unscaled = ids.clone()
        unscaled[..., 1:3] *= 2
        wrong = {
            "split halves": _split_halves(shuffled),
            "no 0.5": multi_axis_rope(values, *rope_table(unscaled), backend=backend),
        }
        for name, result in wrong.items():
            result = result.to(BF16)
            assert _differing(result, miles) > 0, name
            weakest[name] = min(weakest[name], _ratio(result, exact))
    print(f"{backend} {dtype}: largest", worst, "smallest of wrong variants", weakest)
    assert max(worst.values()) <= 1, worst
    assert all(ratio > 1 for ratio in weakest.values()), weakest


@on_devices
def test_rows_independent(device):
    backend = "reference" if device == "cpu" else "triton"
    first, second = _joined_ids(24, 24, 77, device), _joined_ids(16, 36, 128, device)
    packed = torch.cat((first, second))
    full = _table(packed)
    assert _differing(full[: len(first)], _table(first)) == 0
    assert _differing(full[len(first) :], _table(second)) == 0
    for low, high in ((0, 1), (1, 8), (5, 700), (len(packed) - 3, len(packed))):
        assert _differing(_table(packed[low:high]), full[low:high]) == 0
    order = torch.randperm(len(packed), generator=torch.Generator().manual_seed(6)).to(device)
    assert _differing(_table(packed[order]), full[order]) == 0
    batch = torch.stack((first, second[: len(first)]))
    assert (
        _differing(_table(batch), torch.stack((_table(first), full[len(first) :][: len(first)])))
        == 0
    )

    x = torch.randn(1, len(packed), 24, 128, device=device)
    rotated = multi_axis_rope(x, *rope_table(packed), backend=backend)
    parts = [
        multi_axis_rope(part, *rope_table(ids), backend=backend)
        for part, ids in zip(x.split([len(first), len(second)], dim=1), (first, second))
    ]
    assert _differing(rotated, torch.cat(parts, dim=1)) == 0

    text = text_position_ids(100, device)
    assert _differing(_table(text_position_ids(50, device)), _table(text)[50:]) > 0


IDS = text_position_ids(5, "cpu")


def _ids_with(value, row, axis):
    ids = IDS.float()
    ids[row, axis] = value
    return ids


def _image(height, width, **scale):
    return lambda: image_position_ids(height, width, "cpu", **scale)


def _of_table(ids):
    return lambda: rope_table(ids)


REJECTED = {
    "one dimension": (_of_table(IDS[0]), ValueError, "shape"),
    "four dimensions": (_of_table(IDS[None, None]), ValueError, "shape"),
    "three coordinates": (_of_table(IDS[:, :3]), ValueError, "shape"),
    "five coordinates": (_of_table(IDS[:, [0, 1, 2, 3, 3]]), ValueError, "shape"),
    "empty": (_of_table(IDS[:0]), ValueError, "shape"),
    "int32": (_of_table(IDS.int()), TypeError, "int64 or float32"),
    "bf16": (_of_table(IDS.bfloat16()), TypeError, "int64 or float32"),
    "fp64": (_of_table(IDS.double()), TypeError, "int64 or float32"),
    "one nan": (_of_table(_ids_with(math.nan, -1, 2)), ValueError, "finite"),
    "one inf": (_of_table(_ids_with(math.inf, 0, 3)), ValueError, "finite"),
    "one minus inf": (_of_table(_ids_with(-math.inf, 2, 1)), ValueError, "finite"),
    "requires grad": (_of_table(IDS.float().requires_grad_()), ValueError, "gradient"),
    "fractional height": (_image(62.5, 4), TypeError, "height must be int"),
    "fractional width": (_image(4, 62.5), TypeError, "width must be int"),
    "bool height": (_image(True, 4), TypeError, "height must be int"),
    "zero height": (_image(0, 5), ValueError, "height must be positive"),
    "negative width": (_image(5, -1), ValueError, "width must be positive"),
    "text scale": (_image(2, 3, scale="0.5"), TypeError, "scale must be int or float"),
    "bool scale": (_image(2, 3, scale=True), TypeError, "scale must be int or float"),
    "nan scale": (_image(2, 3, scale=math.nan), ValueError, "scale must be in"),
    "inf scale": (_image(2, 3, scale=math.inf), ValueError, "scale must be in"),
    "zero scale": (_image(2, 3, scale=0), ValueError, "scale must be in"),
    "negative scale": (_image(2, 3, scale=-0.5), ValueError, "scale must be in"),
    "scale that FP32 rounds to zero": (_image(2, 3, scale=1e-50), ValueError, "scale must be in"),
    "subnormal scale": (_image(2, 3, scale=FP32_TINY / 2), ValueError, "scale must be in"),
    "scale above FP32": (_image(1, 1, scale=1e39), ValueError, "scale must be in"),
    "int scale above FP32": (_image(2, 3, scale=10**39), ValueError, "scale must be in"),
    "int scale above float": (_image(2, 3, scale=10**400), ValueError, "scale must be in"),
    "overflowing product": (_image(48, 80, scale=1e37), ValueError, "scale must be in"),
    "scale above a wide grid": (
        _image(48, 80, scale=math.nextafter(FP32_MAX / 80, math.inf)),
        ValueError,
        "scale must be in",
    ),
    "scale above a tall grid": (
        _image(80, 48, scale=math.nextafter(FP32_MAX / 80, math.inf)),
        ValueError,
        "scale must be in",
    ),
    "fractional length": (lambda: text_position_ids(2.5, "cpu"), TypeError, "length must be int"),
    "zero length": (lambda: text_position_ids(0, "cpu"), ValueError, "length must be positive"),
}


@pytest.mark.parametrize("name", REJECTED)
def test_rejects(name):
    call, error, message = REJECTED[name]
    rope_table(text_position_ids(1, "cpu"))
    image_position_ids(1, 1, "cpu")
    with pytest.raises(error, match=f"rope_4axis: .*{message}"):
        call()


@on_backends
def test_inference_tables_train(backend):
    device = "cpu" if backend == "reference" else "cuda"
    compiled = torch.compile(rope_table, backend="aot_eager")
    with torch.inference_mode():
        ids = _joined_ids(4, 6, 5, device)
        cos, sin = rope_table(ids)
        traced = compiled(ids)
        unguarded = cos.clone()
    assert not any(part.is_inference() for part in (cos, sin, *traced))
    for parts in ((cos, sin), traced):
        assert _differing(torch.cat(parts, dim=-1), _table(ids.clone())) == 0

    x = torch.randn(1, len(ids), 2, 128, device=device, requires_grad=True)
    expected = _rotate_fp64(torch.ones_like(x), ids[None].clone(), transpose=True)
    for tables in ((cos, sin), traced):
        (dx,) = torch.autograd.grad(multi_axis_rope(x, *tables, backend=backend).sum(), x)
        assert _ratio(dx, expected, "gradient_accuracy") <= 1
    with pytest.raises(RuntimeError, match="Inference tensors cannot be saved for backward"):
        multi_axis_rope(x, unguarded, sin, backend=backend)
