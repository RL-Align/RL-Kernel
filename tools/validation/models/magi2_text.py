# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""MAGI-2 Preview text calibration and held-out verification (RFC #1114 row 30)."""

import argparse
import hashlib
import json
import runpy
from pathlib import Path

import torch

from rl_engine.models.magi2.official_fixtures_runner import DEFAULT_NEGATIVE_PROMPT, DEFAULT_PROMPTS

OFFICIAL_SHA = "b6a3d80f9ded131123fa3cdb49ab954793ce1521a20eee62a1d741266f28a170"
# Row 03 reuses its text for seeds 17-19. Use six distinct calibration prompts.
CALIBRATION = {
    "fox": DEFAULT_PROMPTS[17],
    "rain": "A rainy street at night, footsteps and distant traffic.",
    "cjk": "微风吹过竹林。小鳥の声。",
    "quiet": "no voices, no music",
    "spacing": "  A close-up.\nTwo quick cuts!  ",
    "mixed": "镜头 2: rain, then silence.",
}
REQUESTS = {
    **CALIBRATION,
    "held_positive": DEFAULT_PROMPTS[42],
    "held_negative": DEFAULT_NEGATIVE_PROMPT,
}


def profile():
    import transformers

    return dict(
        gpu=torch.cuda.get_device_name(),
        sm=list(torch.cuda.get_device_capability()),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
    )


def capture(args):
    if hashlib.sha256(args.official.read_bytes()).hexdigest() != OFFICIAL_SHA:
        raise ValueError("Expected Preview inference/model/qwen35.py at 073c84f")
    cls = runpy.run_path(str(args.official))["Qwen35TextEncoder"]
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    enc = cls(str(args.model), device="cuda", precision=dtype, skip_layer=2)
    if enc.text_model.training or enc.skip_layer != 2:
        raise ValueError("Expected the frozen Preview encoder with skip_layer=2")
    if any(p.dtype != dtype for p in enc.text_model.parameters()):
        raise ValueError("Unexpected parameter precision")
    records = {}

    def observe(module, args, kwargs):
        # The pinned encode() makes exactly one keyword-only model call.
        if records or args or not {"input_ids", "attention_mask"} <= kwargs.keys():
            raise ValueError("Expected one Preview text call with keyword IDs and mask")
        for k in ("input_ids", "attention_mask"):
            records[k] = kwargs[k].detach().cpu()

    hook = enc.text_model.register_forward_pre_hook(observe, with_kwargs=True)
    data = {}
    try:
        for key, prompt in REQUESTS.items():
            records.clear()
            value = enc.encode(prompt).cpu().contiguous()
            if value.dtype != dtype or not torch.isfinite(value).all() or len(records) != 2:
                raise ValueError(f"Bad reference for {key}")
            data[key] = dict(**records, embedding=value, presentation=enc._normalize_prompt(prompt))
            print(key, value.shape, value.dtype)
    finally:
        hook.remove()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.save(dict(profile=profile(), data=data), args.out / f"{args.precision}.pt")


def _equal_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    # A dtype-changing view requires unit stride on the last dimension.
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def grade(candidate, released, fp32, limit):
    from rl_engine.models.magi2.official_fixtures import compute_limit_stats

    if not limit.valid or limit.rel_l2_limit >= 1:
        raise ValueError("Invalid text calibration")
    for record in (released, fp32):
        if candidate.presentation != record["presentation"]:
            raise ValueError("Text presentation mismatch")
        if candidate.length != record["input_ids"].shape[1]:
            raise ValueError("Text length mismatch")
        for field in ("input_ids", "attention_mask"):
            value = getattr(candidate, field).cpu()
            if value.dtype != record[field].dtype or not torch.equal(value, record[field]):
                raise ValueError(f"Text {field} mismatch")
    actual = candidate.embedding.cpu()
    native = released["embedding"]
    ref = fp32["embedding"]
    if (
        native.dtype != torch.bfloat16
        or actual.dtype != torch.bfloat16
        or ref.dtype != torch.float32
    ):
        raise ValueError("Unexpected embedding precision")

    def errors(a, b):
        _, rel_l2, max_abs_over_ref_rms = compute_limit_stats("text", [("pair", a, b)])
        return rel_l2, max_abs_over_ref_rms

    # Always evaluate all three pairs, including non-finite and zero-reference checks.
    delta = errors(actual, native)
    ours = errors(actual, ref)
    baseline = errors(native, ref)
    within = delta[0] <= limit.rel_l2_limit and delta[1] <= limit.max_abs_over_ref_rms_limit
    if not within and not all(a <= b for a, b in zip(ours, baseline, strict=True)):
        raise ValueError("Embedding exceeds the frozen limits")
    return dict(
        length=candidate.length,
        relative_l2=delta[0],
        max_over_rms=delta[1],
        equal_bits=_equal_bits(actual, native),
        to_fp32=ours,
        official_to_fp32=baseline,
    )


def compare(args):
    from rl_engine.models.magi2.native_text_conditioning import PreviewTextEncoder
    from rl_engine.models.magi2.official_fixtures import compute_tensor_limit

    refs = []
    for precision in ("bf16", "fp32"):
        result = torch.load(args.out / f"{precision}.pt", map_location="cpu", weights_only=True)
        if result["profile"] != profile():
            raise ValueError("Reference profile differs from this process")
        refs.append(result["data"])
    released, fp32 = refs
    limit = compute_tensor_limit(
        "text", [(key, released[key]["embedding"], fp32[key]["embedding"]) for key in CALIBRATION]
    )
    if not limit.valid:
        raise ValueError(f"Invalid calibration: {limit}")
    frozen = args.out / "limits.json"
    payload = (
        json.dumps(dict(profile=profile(), limits=limit.to_dict()), indent=2, sort_keys=True) + "\n"
    )
    if frozen.exists():
        if frozen.read_text() != payload:
            raise ValueError("The published calibration changed")
    else:
        frozen.write_text(payload)
    print(payload)
    encoder = PreviewTextEncoder(args.model, device="cuda")
    report = {}
    for key, prompt in REQUESTS.items():
        candidate = encoder.encode(prompt)
        report[key] = grade(candidate, released[key], fp32[key], limit)
        print(key, report[key])
    for seed in (17, 42):
        pair = encoder.conditioning(DEFAULT_PROMPTS[seed], DEFAULT_NEGATIVE_PROMPT)
        for arg, key in (
            ("txt_feat", "fox" if seed == 17 else "held_positive"),
            ("null_txt_feat", "held_negative"),
        ):
            first = encoder.encode(REQUESTS[key]).embedding
            if not _equal_bits(first, pair[arg]):
                raise ValueError(f"CFG branch drift for {seed}/{arg}")
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["capture", "compare"])
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--official", type=Path)
    parser.add_argument("--precision", choices=["bf16", "fp32"])
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    if args.stage == "capture":
        if not args.official or not args.precision:
            parser.error("capture needs --official and --precision")
        capture(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
