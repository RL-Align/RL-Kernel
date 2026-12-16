# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hash-pinned local Vidu S3 fixtures from released BF16 weights (RFC #1015 row 06).

A fixture is a few leading blocks of an Avatar backbone read through the existing
TP4-unshard loader (:func:`rl_engine.models.vidu_s3.loader.load_block`):

* ``avatar-pro-2L``: Pro block 0 (dense FFN) + block 1 (MoE, 256 experts);
* ``avatar-pro-4L``: Pro blocks 0-3 (one dense, three MoE);
* ``avatar-mini-2L`` / ``avatar-mini-4L``: Mini blocks 0-1 / 0-3.

They are reduced-depth evidence fixtures, never a full-model claim. Before any
tensor is read the checkpoint must pass the architecture fingerprint (row 03).
The *pin* is a local JSON file with the sha256 of every loaded logical tensor and
the pinned code / weights revisions; rebuilding must reproduce it bit for bit, so
a changed checkpoint, loader or unshard order is caught. Pins are weight-derived:
:func:`write_pin` refuses to write inside this git work tree, and nothing else in
the repository stores them.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from rl_engine.models.vidu_s3 import fingerprint as fp
from rl_engine.models.vidu_s3.config import (
    UPSTREAM_CODE_REVISION,
    UPSTREAM_WEIGHTS_REVISION,
    ViduS3Config,
    preset,
)
from rl_engine.validation.models.vidu_s3_trajectory import tensor_digest

PIN_SCHEMA = "vidu_s3.fixture_pin/1"
GLOBAL_PREFIXES = ("patch_embed", "final_layer", "timestep_embed")
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class FixtureSpec:
    name: str
    variant: str
    layer_ids: tuple[int, ...]
    # Test-only reduced geometry; it has no released counterpart, so the fingerprint is skipped.
    config: ViduS3Config | None = None

    @property
    def cfg(self) -> ViduS3Config:
        return self.config or preset(self.variant)  # type: ignore[arg-type]


FIXTURES: dict[str, FixtureSpec] = {
    s.name: s
    for s in (
        FixtureSpec("avatar-pro-2L", "avatar-pro", (0, 1)),
        FixtureSpec("avatar-pro-4L", "avatar-pro", (0, 1, 2, 3)),
        FixtureSpec("avatar-mini-2L", "avatar-mini", (0, 1)),
        FixtureSpec("avatar-mini-4L", "avatar-mini", (0, 1, 2, 3)),
    )
}


def load_tensors(
    root: str | pathlib.Path, spec: FixtureSpec, *, device: torch.device | str = "cpu"
) -> tuple[list[dict[str, Tensor]], dict[str, Tensor]]:
    """Blocks and globals of ``spec``; fingerprint first, then the TP4-unshard loader."""
    from rl_engine.models.vidu_s3.loader import load_block, load_globals

    if spec.config is None:
        fp.check_checkpoint(root, spec.variant)  # fail closed on any architecture mismatch
    ckpt = fp.checkpoint_dir(root, spec.variant)
    cfg = spec.cfg
    blocks = [load_block(ckpt, cfg, layer, device=device) for layer in spec.layer_ids]
    globals_ = {
        k: v
        for k, v in load_globals(ckpt, device=device).items()
        if k.split(".")[0] in GLOBAL_PREFIXES
    }
    return blocks, globals_


def compute_pin(
    spec: FixtureSpec, blocks: list[dict[str, Tensor]], globals_: Mapping[str, Tensor]
) -> dict[str, Any]:
    """sha256 of every logical tensor, in sorted key order, plus one overall digest."""
    tensors: dict[str, list[Any]] = {}
    for layer, w in zip(spec.layer_ids, blocks):
        for k in sorted(w):
            tensors[f"vidu_blocks.{layer}.{k}"] = [
                str(w[k].dtype),
                list(w[k].shape),
                tensor_digest(w[k]),
            ]
    for k in sorted(globals_):
        t = globals_[k]
        tensors[k] = [str(t.dtype), list(t.shape), tensor_digest(t)]
    canon = json.dumps(tensors, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema": PIN_SCHEMA,
        "fixture": spec.name,
        "variant": spec.variant,
        "layer_ids": list(spec.layer_ids),
        "code_revision": UPSTREAM_CODE_REVISION,
        "weights_revision": UPSTREAM_WEIGHTS_REVISION,
        "tensors": tensors,
        "digest": hashlib.sha256(canon).hexdigest(),
    }


def verify_pin(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[str]:
    """Differences between a stored pin and a freshly computed one (empty = identical)."""
    bad = []
    for k in ("schema", "fixture", "variant", "layer_ids", "code_revision", "weights_revision"):
        if expected.get(k) != actual.get(k):
            bad.append(f"{k}: {expected.get(k)!r} != {actual.get(k)!r}")
    et, at = expected.get("tensors", {}), actual.get("tensors", {})
    for k in sorted(set(et) | set(at)):
        if k not in et or k not in at:
            bad.append(f"tensor {k}: {'unexpected' if k not in et else 'missing'}")
        elif et[k] != at[k]:
            bad.append(f"tensor {k}: dtype/shape/digest differ")
    if expected.get("digest") != actual.get("digest"):
        bad.append("overall digest differs")
    return bad


def write_pin(pin: Mapping[str, Any], path: str | pathlib.Path) -> pathlib.Path:
    """Write a pin outside the repository (weight-derived digests are never committed)."""
    p = pathlib.Path(path).resolve()
    if p == _REPO_ROOT or _REPO_ROOT in p.parents:
        raise ValueError(f"refusing to write a weight-derived pin inside the repo: {p.name}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(pin, indent=1, sort_keys=True), encoding="utf-8")
    return p


def build_fixture(
    root: str | pathlib.Path,
    name: str,
    *,
    pin: str | pathlib.Path | Mapping[str, Any] | None = None,
    device: torch.device | str = "cpu",
    spec: FixtureSpec | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build the streaming fixture ``name`` from the snapshot at ``root``.

    With ``pin`` the freshly loaded tensors must reproduce it (``ValueError`` otherwise).
    Returns ``(AvatarFixture, pin)``; the pin is the one just computed.
    """
    from rl_engine.models.vidu_s3 import streaming as S

    spec = spec or FIXTURES[name]
    blocks, globals_ = load_tensors(root, spec)
    actual = compute_pin(spec, blocks, globals_)
    if pin is not None:
        expected = pin if isinstance(pin, Mapping) else json.loads(pathlib.Path(pin).read_text())
        bad = verify_pin(expected, actual)
        if bad:
            raise ValueError(f"fixture {name} does not match its pin: {bad[:4]}")
    fx = S.build_fixture(spec.cfg, blocks, globals_, layer_ids=spec.layer_ids, device=device)
    return fx, actual
