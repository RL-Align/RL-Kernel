# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Probes of the LTX-2.5 strict CUDA profile (RFC #1208 row 07).

Each operator of the profile runs forward and backward at the shapes of the first milestone, on
synthetic BF16 inputs. The run must repeat bit for bit and pass ``check_strict_run``. Two
processes agree when their reports hold the same ``repeat_sha256``. ``trace.sha256`` differs,
because it covers the run ID::

    CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m rl_engine.models.ltx.strict_probe --out run1.json
"""

from __future__ import annotations

import argparse
import functools
import json
import pathlib
import subprocess
import uuid
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F

from rl_engine.models.ltx.evidence import (
    SCHEMA_VERSION,
    ComponentIdentity,
    EvidenceError,
    EvidenceManifest,
    EvidenceTrace,
    ProfileIds,
    TensorRecord,
)
from rl_engine.models.ltx.guidance import (
    ONE_STAGE_AUDIO_GUIDANCE,
    ONE_STAGE_VIDEO_GUIDANCE,
    plan_guidance,
)
from rl_engine.models.ltx.strict_profile import (
    STRICT_PROFILES,
    check_strict_run,
    record_routes,
    strict_environment,
)
from rl_engine.validation.cross_config._execution import canonical_fingerprint

PROFILE_ID = "ltx2.5-22b-dev-cuda-bf16-strict-rtx-pro-6000-bse-v1"
SEED = 1208
HEADS = 32
# Query tokens, head width, key tokens, masked.
ATTENTION_PROBES = {
    "video_self": (6144, 128, 6144, False),
    "audio_self": (126, 64, 126, False),
    "audio_to_video": (6144, 64, 126, False),
    "video_text": (6144, 128, 1024, True),
    "audio_text": (126, 64, 1024, True),
}
# Tokens, full projected width.
RMS_NORM_PROBES = {"video_rms_norm": (6144, 4096), "audio_rms_norm": (126, 2048)}
LAYER_NORM_PROBES = {"video_layer_norm": (6144, 4096), "audio_layer_norm": (126, 2048)}


def run_probe(
    name: str,
    call: Callable[..., torch.Tensor],
    inputs: Sequence[torch.Tensor],
    layouts: Sequence[str],
    cotangent: torch.Tensor,
    output_layout: str,
) -> tuple[TensorRecord, ...]:
    """Run forward and backward twice and the forward once per inference mode.

    Return the output and the input gradients of the first run. All runs must agree with it.
    """
    first: tuple[TensorRecord, ...] = ()
    for _ in range(2):
        leaves = [tensor.detach().requires_grad_() for tensor in inputs]
        output = call(*leaves)
        records = [TensorRecord.capture(output, name=f"{name}.output", layout=output_layout)]
        gradients = torch.autograd.grad(output, leaves, cotangent)
        for i, (gradient, layout) in enumerate(zip(gradients, layouts, strict=True)):
            records.append(
                TensorRecord.capture(gradient, name=f"{name}.gradient{i}", layout=layout)
            )
        first = first or tuple(records)
        _check_repeat(first, records, "with gradients")
    for mode in (torch.no_grad, torch.inference_mode):
        with mode():
            output = call(*inputs)
        record = TensorRecord.capture(output, name=f"{name}.output", layout=output_layout)
        _check_repeat(first, [record], f"under {mode.__name__}")
    return first


def _check_repeat(first: Sequence[TensorRecord], again: Sequence[TensorRecord], where: str) -> None:
    for expected, actual in zip(first, again):
        if not actual.same_tensor(expected):
            raise EvidenceError(actual.name, f"does not repeat {where}")


def _rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, weight.shape, weight, 1e-6)


def _layer_norm(x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, x.shape[-1:], eps=1e-6)


def run_strict_probe(code_revision: str) -> tuple[EvidenceTrace, list[int]]:
    """Run every probe. Return the checked trace and the batch size of each microbatch call."""
    generator = torch.Generator().manual_seed(SEED)
    inputs: list[TensorRecord] = []
    captures: list[TensorRecord] = []

    def sample(name: str, layout: str, *shape: int) -> torch.Tensor:
        tensor = torch.randn(*shape, generator=generator).bfloat16()
        inputs.append(TensorRecord.capture(tensor, name=name, layout=layout))
        return tensor.cuda()

    with strict_environment(), record_routes() as recorder:
        for name, (queries, width, keys, masked) in ATTENTION_PROBES.items():
            shapes = {"q": queries, "k": keys, "v": keys}
            qkv = [sample(f"{name}.{n}", "BHTD", 1, HEADS, t, width) for n, t in shapes.items()]
            mask = None
            if masked:  # the padding mask of a prompt that fills three quarters of the context
                mask = torch.zeros(1, 1, 1, keys, dtype=torch.bfloat16)
                mask[..., keys * 3 // 4 :] = torch.finfo(torch.bfloat16).min
                inputs.append(TensorRecord.capture(mask, name=f"{name}.mask", layout="BHQK"))
                mask = mask.cuda()
            call = functools.partial(F.scaled_dot_product_attention, attn_mask=mask)
            cotangent = sample(f"{name}.cotangent", "BHTD", 1, HEADS, queries, width)
            captures += run_probe(name, call, qkv, ("BHTD",) * 3, cotangent, "BHTD")

        x = sample("linear.x", "BTD", 1, 6144, 4096)
        weight, bias = sample("linear.weight", "OI", 4096, 4096), sample("linear.bias", "O", 4096)
        cotangent = sample("linear.cotangent", "BTD", 1, 6144, 4096)
        for name, tensors in (("linear", (x, weight)), ("linear_bias", (x, weight, bias))):
            layouts = ("BTD", "OI", "O")[: len(tensors)]
            captures += run_probe(name, F.linear, tensors, layouts, cotangent, "BTD")

        a, b = sample("det_gemm.a", "TD", 126, 2048), sample("det_gemm.b", "IO", 2048, 2048)
        cotangent = sample("det_gemm.cotangent", "TD", 126, 2048)
        call = functools.partial(recorder.run_registry_op, "det_gemm")
        captures += run_probe("det_gemm", call, (a, b), ("TD", "IO"), cotangent, "TD")

        plan = plan_guidance(ONE_STAGE_VIDEO_GUIDANCE, ONE_STAGE_AUDIO_GUIDANCE, step_index=0)
        batch = sample("microbatch.qkv", "BHTD", len(plan.rows()), HEADS, 126, 64)
        limit = STRICT_PROFILES[PROFILE_ID].max_batch_size
        sizes = [len(call) for call in plan.microbatches(max_batch_size=limit)]
        before = len(recorder.attention_batches)
        parts = [F.scaled_dot_product_attention(part, part, part) for part in batch.split(sizes)]
        batches = recorder.attention_batches[before:]
        captures.append(
            TensorRecord.capture(torch.cat(parts), name="microbatch.output", layout="BHTD")
        )

        for name, (tokens, width) in RMS_NORM_PROBES.items():
            x = sample(f"{name}.x", "BTD", 1, tokens, width)
            weight = sample(f"{name}.weight", "D", width)
            cotangent = sample(f"{name}.cotangent", "BTD", 1, tokens, width)
            captures += run_probe(name, _rms_norm, (x, weight), ("BTD", "D"), cotangent, "BTD")

        for name, (tokens, width) in LAYER_NORM_PROBES.items():
            x = sample(f"{name}.x", "BTD", 1, tokens, width)
            cotangent = sample(f"{name}.cotangent", "BTD", 1, tokens, width)
            captures += run_probe(name, _layer_norm, (x,), ("BTD",), cotangent, "BTD")

    weights = next(record for record in inputs if record.name == "linear.weight")
    manifest = EvidenceManifest(
        schema_version=SCHEMA_VERSION,
        case_id="strict-probe",
        fixture_version="strict-probe-v1",
        split="synthetic",
        seed=SEED,
        run_id=uuid.uuid4().hex,
        producer="native",
        entry_point="operator",
        state_source="own",
        code_repo="RL-Align/RL-Kernel",
        code_revision=code_revision,
        profiles=ProfileIds(PROFILE_ID, "synthetic", None),
        license_id="none",
        # No released weights are involved. The entry is required, so it names the probe's own.
        components={"transformer": ComponentIdentity("synthetic", f"seed{SEED}", weights.sha256)},
        adapter=None,
        runtime=recorder.runtime(),
        inputs=tuple(inputs),
        absent_inputs=(),
        plan=None,
    )
    check_strict_run(manifest)
    return EvidenceTrace.seal(manifest, captures=tuple(captures)), batches


def repeat_digest(trace: EvidenceTrace) -> str:
    """Hash what two runs must share: the runtime and every tensor record."""
    tensors = [json.loads(record.to_json()) for _, record in trace.tensors()]
    return canonical_fingerprint({"runtime": dict(trace.manifest.runtime), "tensors": tensors})


def _code_revision() -> str:
    command = ["git", "-C", str(pathlib.Path(__file__).parent), "rev-parse", "HEAD"]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    out = parser.parse_args(argv).out
    trace, batches = run_strict_probe(_code_revision())
    digest = repeat_digest(trace)
    report = {
        "repeat_sha256": digest,
        "trace": json.loads(trace.to_json()),
        "microbatch_batches": batches,
        "peak_memory_bytes": torch.cuda.max_memory_allocated(),
    }
    out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"{out}: {len(trace.captures)} tensors, repeat_sha256 {digest}")


if __name__ == "__main__":
    main()
