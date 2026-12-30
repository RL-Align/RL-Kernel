# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned programs, recipe loader and attention check of the native VACE references (RFC #1353)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from base64 import urlsafe_b64encode
from collections import Counter
from collections.abc import Iterable
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import torch

from rl_engine.models.wan.fixtures import IDENTITY_GRPO

# Each of these changes a kernel or a precision without a trace in the PyTorch flags.
UNSET_VARIABLES = (
    "NVIDIA_TF32_OVERRIDE",
    "TORCH_CUDNN_SDPA_DEPRIORITIZED",
    "DIFFUSION_ATTENTION_BACKEND",
    "DIFFUSERS_ATTN_BACKEND",
    "CUBLAS_WORKSPACE_CONFIG",
)
# Revision of a checkout, version of an installed package, SHA-256 of the files that run VACE.
SOURCES = json.loads(Path(__file__).with_name("vace_native_sources.json").read_bytes())
SOURCES["identity-grpo"]["revision"] = IDENTITY_GRPO["revision"]
SOURCES["identity-grpo"]["files"].update(IDENTITY_GRPO["files"])


def check_environment() -> dict[str, None]:
    present = {name: os.environ[name] for name in UNSET_VARIABLES if name in os.environ}
    if present:
        raise ValueError(f"unset these variables first: {present}")
    return dict.fromkeys(UNSET_VARIABLES)


def _sha256(path: Path):
    return hashlib.sha256(path.read_bytes())


def source_records(name: str) -> list[dict[str, Any]]:
    """What ``check_source`` returns for the pinned program: as a checkout or as a package."""
    pin = SOURCES[name]
    kinds = [kind for kind in ("revision", "version") if kind in pin]
    return [{kind: pin[kind], "clean": True, "files": pin["files"]} for kind in kinds]


def check_source(name: str, root: Path | None = None) -> dict[str, Any]:
    """Refuse a program that is not the pinned one, and return what was found.

    A checkout must be at the commit and clean. An installed package must have the version, and
    each of its files the SHA-256 that its wheel recorded. ``root`` is the checkout, or by default
    the folder that ``import`` really uses. The files that run VACE must have the pinned SHA-256.
    """
    pin, package = SOURCES[name], name.split("==")[0]
    if root is None:
        root = Path(import_module(package).__file__ or "").resolve().parents[1]
    if (root / ".git").exists():
        kind = "revision"
        found, changed = (
            subprocess.check_output(["git", "-C", str(root), *command], text=True).strip()
            for command in (("rev-parse", "HEAD"), ("status", "--porcelain"))
        )
    else:
        kind = "version"
        installed = distribution(package)
        found = installed.version
        changed = [
            str(file)
            for file in installed.files or ()
            if file.hash
            and urlsafe_b64encode(_sha256(Path(file.locate())).digest()).decode().rstrip("=")
            != file.hash.value
        ]
        if not installed.files:
            raise ValueError(f"{name}: no list of installed files")
    if found != pin.get(kind):
        raise ValueError(f"{name}: {kind} {found}, pinned {pin.get(kind)}")
    if changed:
        raise ValueError(f"{name}: changed files: {changed}")
    for path, digest in pin["files"].items():
        if _sha256(root / path).hexdigest() != digest:
            raise ValueError(f"{name}: {path} differs from the pinned file")
    return {kind: found, "clean": True, "files": pin["files"]}


def import_checked(root: Path, names: Iterable[str]) -> list[ModuleType]:
    """Import modules of a checkout, and leave it clean for the check of the next process."""
    before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    sys.path.insert(0, str(root))
    try:
        modules = [import_module(name) for name in names]
    finally:
        sys.dont_write_bytecode = before
    for module in modules:
        if not Path(module.__file__ or "").resolve().is_relative_to(root.resolve()):
            raise ValueError(f"{module.__file__} is not in the checked source {root}")
    return modules


def load_recipe(root: Path, model: Path) -> SimpleNamespace:
    """Build the pipeline as ``train_wan2_1_vace.py`` does before it adds LoRA.

    The weights of the transformer stay FP32. Its BF16 comes only from ``Accelerator.prepare``,
    which opens autocast around each call and returns FP32.
    """
    sources = {"identity-grpo": check_source("identity-grpo", root)}
    sources["diffusers==0.35.0"] = check_source("diffusers==0.35.0")
    patch = "flow_grpo.diffusers_patch"
    sampler, text = import_checked(
        root, [f"{patch}.wan_vace_pipeline_with_logprob", f"{patch}.wan_prompt_embedding"]
    )

    from accelerate import Accelerator
    from diffusers import WanVACEPipeline

    settings = IDENTITY_GRPO["settings"]
    accelerator = Accelerator(mixed_precision=settings["mixed_precision"])
    pipeline = WanVACEPipeline.from_pretrained(str(model))
    pipeline.vae.to(accelerator.device, dtype=torch.float32)
    pipeline.text_encoder.to(accelerator.device, dtype=torch.bfloat16)
    pipeline.transformer.to(accelerator.device).requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = settings["allow_tf32"]
    pipeline.transformer = accelerator.prepare(pipeline.transformer).eval()
    return SimpleNamespace(
        pipeline=pipeline,
        encode_prompt=lambda prompt: text.encode_prompt(
            [pipeline.text_encoder], [pipeline.tokenizer], prompt, 512
        ),
        sample=sampler.wan_pipeline_with_logprob,
        sde_step=sampler.sde_step_with_logprob,
        sources=sources,
    )


def check_attention(
    events: Iterable[Any],
    calls: int,
    *,
    backend: str = "flash",
    dtype: str = "c10::BFloat16",
    regions: int = 0,
) -> dict[str, Any]:
    """Return the kernel and the query dtype of the attention calls in a profiler trace.

    ``events`` need ``record_shapes=True``. The dtype is that of the kernel call: under autocast
    the public function still receives FP32. Refused: another number of calls, one call with
    another backend or dtype, an attention kernel outside PyTorch SDPA, fewer than ``regions``
    compiled regions, and any compiled region if ``regions`` is 0.
    """
    events = list(events)
    used = Counter(
        (event.name, (event.input_dtypes or [None])[0])
        for event in events
        if re.fullmatch(r"aten::_scaled_dot_product_\w*attention\w*", event.name)
    )
    if used != {(f"aten::_scaled_dot_product_{backend}_attention", dtype): calls}:
        raise RuntimeError(f"expected {calls} {backend} calls in {dtype}, got {dict(used)}")
    own = "pytorch_flash|PyTorchMemEffAttention"
    if backend == "cudnn":
        own = "^cudnn_generated_fort_native_sdpa_"
    # A kernel of Inductor (``triton_``) can carry the name of an attention call next to it.
    foreign = {
        event.name
        for event in events
        if event.device_type == torch.autograd.DeviceType.CUDA
        and re.search("flash|mha|attn|attention", event.name, re.I)
        and not re.search(f"{own}|^triton_", event.name)
    }
    if foreign:
        raise RuntimeError(f"attention outside PyTorch SDPA: {sorted(foreign)}")
    found = sum(event.name.startswith("Torch-Compiled Region") for event in events)
    if found < regions or (found and not regions):
        raise RuntimeError(f"expected {regions} compiled regions, got {found}")
    return {"backend": backend, "query_dtype": dtype, "calls": calls, "compiled_regions": found}
