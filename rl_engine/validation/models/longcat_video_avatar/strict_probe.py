# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Repeatable probes of the strict CUDA profile.

Every kernel that the ``dit`` component lists runs forward and backward on synthetic inputs, at
the size of one latent frame of the pinned AI2V run (two for the patch embedding, 23 for the audio
attention). A report passes if the run holds the profile, each tensor repeats bit for bit, and each
is within its WS1 tier. Other sizes and real weights are up to each row.

To add a card, build flash-attn for it and set ``CUBLAS_WORKSPACE_CONFIG=:4096:8``. Then::

    probe="python -m rl_engine.validation.models.longcat_video_avatar.strict_probe"
    $probe --propose NEW_ID           # 1. add the printed entry to strict_profiles.json
    $probe --out a.json; $probe --out b.json
    $probe --compare a.json b.json    # 2. two processes must give equal bits
    # 3. optional: put ``record.memory`` of a real run into the entry's ``memory``, and describe the
    #    run as its ``workload``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import torch
import torch.nn.functional as F

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.longcat_video_avatar.flash_attention import (
    flash_attention,
    flash_attention_varlen,
)

from .evidence_schema import TensorRecord
from .strict_profile import (
    RunRecord,
    _require,
    check_strict_run,
    current_profile_id,
    load_profiles,
    read_identity,
    record_run,
    strict_environment,
)

REPEATS = 2


class Case(NamedTuple):
    call: Callable[..., torch.Tensor]
    output: tuple[int, ...]
    inputs: list[tuple[int, ...]]
    dtype: str = "bfloat16"
    reference: Callable[..., torch.Tensor] | None = None  # in FP64, by default ``call`` itself


def _text(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return flash_attention_varlen(q, k, v, [len(q)], [len(k)])


def _math(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scores = torch.einsum("...qhd,...khd->...hqk", q, k) * q.shape[-1] ** -0.5
    return torch.einsum("...hqk,...khd->...qhd", scores.softmax(-1), v)


def _norm(x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, x.shape[-1:], eps=1e-6)


_patch = partial(F.conv3d, stride=(1, 2, 2))
# One latent frame at 832 x 480 has 1560 tokens. The DiT has 32 heads of 128, 4096 together.
_FRAME, _WORDS, _SOUND = (1560, 32, 128), (512, 32, 128), (32, 32, 128)
_X, _WEIGHT, _BIAS = (1, 1560, 4096), (4096, 4096), (4096,)
CASES = {
    "self_attention": Case(flash_attention, (1, *_FRAME), [(1, *_FRAME)] * 3, reference=_math),
    "audio_attention": Case(
        flash_attention, (23, *_FRAME), [(23, *_FRAME), *[(23, *_SOUND)] * 2], reference=_math
    ),
    "text_attention": Case(_text, _FRAME, [_FRAME, _WORDS, _WORDS], reference=_math),
    "linear": Case(F.linear, _X, [_X, _WEIGHT]),
    "linear_fp32": Case(F.linear, _X, [_X, _WEIGHT], "float32"),
    "linear_bias": Case(F.linear, _X[1:], [_X[1:], _WEIGHT, _BIAS]),
    "linear_bias_fp32": Case(F.linear, _X[1:], [_X[1:], _WEIGHT, _BIAS], "float32"),
    "layer_norm": Case(_norm, _X, [_X]),
    "layer_norm_fp32": Case(_norm, _X, [_X], "float32"),
    "patch_embedding": Case(
        _patch, (1, 4096, 2, 30, 52), [(1, 16, 2, 60, 104), (4096, 16, 1, 2, 2), _BIAS]
    ),
}
REQUIRED = {
    "flash_attn::_flash_attn_forward": 2 * REPEATS,
    "flash_attn::_flash_attn_backward[deterministic]": 2 * REPEATS,
    "flash_attn::_flash_attn_varlen_forward": REPEATS,
    "flash_attn::_flash_attn_varlen_backward[deterministic]": REPEATS,
}


def error_over_tier(
    actual: torch.Tensor, expected: torch.Tensor, dtype: str, op_class: str, judgment: str
) -> float:
    """Return the largest error as a share of the WS1 tier, after division by the RMS."""
    tier = resolve_tolerance(load_contract(), judgment=judgment, op_class=op_class, dtype=dtype)
    scale = expected.square().mean().sqrt()
    actual, expected = actual.to(expected.dtype) / scale, expected / scale
    return float(((actual - expected).abs() / (tier.atol + tier.rtol * expected.abs())).max())


def _run(call: Callable[..., torch.Tensor], samples: list[torch.Tensor]) -> list[torch.Tensor]:
    """Return the output and the gradient of each input. The first sample is the cotangent."""
    leaves = [x.detach().requires_grad_() for x in samples[1:]]
    output = call(*leaves)
    return [output.detach(), *torch.autograd.grad(output, leaves, samples[0])]


def _parts(name: str) -> list[str]:
    return [f"{name}.output", *(f"{name}.gradient{i}" for i in range(len(CASES[name].inputs)))]


def run_probe() -> dict[str, Any]:
    """Run every case on the current card and return a checked report."""
    profile_id = current_profile_id()
    generator = torch.Generator().manual_seed(1210)
    samples = {
        name: [
            torch.randn(shape, generator=generator).to("cuda", getattr(torch, case.dtype))
            for shape in (case.output, *case.inputs)
        ]
        for name, case in CASES.items()
    }
    tensors: dict[str, Any] = {}
    with strict_environment(profile_id):
        with record_run(profile_id, "dit") as run:
            runs = {
                name: [_run(case.call, samples[name]) for _ in range(REPEATS)]
                for name, case in CASES.items()
            }
        for name, case in CASES.items():
            expected = _run(case.reference or case.call, [x.double() for x in samples[name]])
            op_class = "attention" if case.reference else "reduction"
            for part, wanted, *found in zip(_parts(name), expected, *runs[name], strict=True):
                judgment = "forward_accuracy" if wanted is expected[0] else "gradient_accuracy"
                records = [TensorRecord.capture(x, "x" * x.ndim, role=part) for x in found]
                error = error_over_tier(found[0], wanted, case.dtype, op_class, judgment)
                tensors[part] = {"sha256": [x.sha256 for x in records], "error_over_tier": error}
    report = {"record": run.record.to_dict(), "tensors": tensors}
    check_report(report)
    return report


def check_report(report: dict[str, Any]) -> RunRecord:
    record = RunRecord.from_json(json.dumps(report["record"]))
    check_strict_run(record, record.profile_id, "dit", required=REQUIRED)
    for route, dtypes in load_profiles()[record.profile_id]["components"]["dit"].items():
        found = record.dtypes.get(route) if route in record.routes else None
        _require(found == dtypes, f"the probe ran {route} with {found}, the entry lists {dtypes}")
    names = {part for name in CASES for part in _parts(name)}
    _require(set(report["tensors"]) == names, "the tensors are not those of the probe")
    for name, tensor in report["tensors"].items():
        hashes, error = tensor["sha256"], tensor["error_over_tier"]
        _require(len(hashes) == REPEATS and len(set(hashes)) == 1, f"{name} does not repeat")
        _require(error <= 1, f"{name} has {error} times the error of its tier")
    return record


def compare_reports(first: dict[str, Any], second: dict[str, Any]) -> None:
    """Refuse two reports that are not equal runs of one profile. Make them in two processes."""
    a, b = check_report(first), check_report(second)
    _require(a.run_id != b.run_id, "both reports are of the same run")
    _require(a.profile_id == b.profile_id, f"profiles {a.profile_id} and {b.profile_id} differ")
    for name, tensor in first["tensors"].items():
        _require(tensor["sha256"] == second["tensors"][name]["sha256"], f"{name} differs")


def propose_entry(profile_id: str) -> dict[str, Any]:
    """Return an entry for the current card, with the routes of the first registered one."""
    profiles, identity = load_profiles(), read_identity()
    known = [name for name, entry in profiles.items() if entry["identity"] == identity]
    _require(profile_id not in profiles and not known, f"already registered: {known or profile_id}")
    usable = identity["device_kind"] == "cuda" and identity["flash_attn_version"] != "none"
    _require(usable, f"an entry needs CUDA and flash_attn, got {identity}")
    components = next(iter(profiles.values()))["components"]
    return {profile_id: {"identity": identity, "components": components, "memory": []}}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Probe the strict CUDA profile")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="run the probe and write its report")
    action.add_argument("--compare", type=Path, nargs=2, help="compare the reports of two runs")
    action.add_argument("--propose", metavar="NEW_ID", help="print an entry for this card")
    args = parser.parse_args(argv)
    if args.propose:
        print(json.dumps(propose_entry(args.propose), indent=2))
    elif args.compare:
        first, second = (json.loads(path.read_text()) for path in args.compare)
        compare_reports(first, second)
        print(f"{len(first['tensors'])} tensors have equal bits in two runs")
    else:
        args.out.write_text(json.dumps(run_probe(), indent=1) + "\n")


if __name__ == "__main__":
    main()
