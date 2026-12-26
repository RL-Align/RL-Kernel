# SPDX-License-Identifier: Apache-2.0
"""Pinned Miles files the strict hooks patch (plan 6.4: every hook checks its target first).

New for Muse (the [I] ae646522b bootstrap had no sha256 check; the idea is [I]'s
``inkling2_recipe.MILES_REVISION`` + "tracked modifications" refusal, made per hooked file).
Values: sha256 of the files at Miles release/v0.2.1 ``95d7d277`` (``~/rlk-muse/miles-v021``,
computed 2026-12-24). A hook whose target differs refuses to patch (raises), so a Miles re-pin is
a deliberate change of this table. Torch-free.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from types import ModuleType

MILES_REVISION = "95d7d2776a342765ba2fa59a020f5cdb7417ad5b"
SGLANG_REVISION = "0a126aaf944d68baded99c1299d29327ca77eb9f"
TORCHTITAN_REVISION = "45e33cd413b64cb37a7840cfd3c9765d3c639ae1"
TORCH_VERSION = "2.15.0+cu134"

# module name -> sha256 of its source at MILES_REVISION
FILES: dict[str, str] = {
    "miles.backends.torchtitan_utils.config": "d9572485728c1d58b6379f5c6d5f86613d2fc6d50069fb4ad0d7297d13c23cc4",
    "miles.backends.torchtitan_utils.arguments": "6453c1306240fbdf2d450254e1c31778de6f67fb7c88d94e98d6c79f5bf7618a",
    "miles.utils.external_utils.command_utils.common": "010e1da1fa4146b88af4e7c9e5a200548cd83b41e232790ae096546fb6dbef5b",
    "miles.backends.torchtitan_utils.hf_weight_iterator": "b80ed7aea841ca1a22449153193029e4ee0061b7d660e770fb6d01c465acec99",
    "miles.backends.training_utils.loss.hub.response_layout": "cc444d605bbbc8e5de4968b6021b5ddf97d3368194c9efaeca30e74ee034a306",
    "miles.backends.training_utils.loss.hub.logit_processors": "7f0dc76a25ce5e9e0220d46df214fd75b5cd80c5d00f54985d83aecca0048da0",
    "miles.backends.training_utils.loss.hub.losses": "aa683dd7dcb72e1aa8a3581468bee6dca882ab50efdb9db46595e70b2f14c58f",
    "miles.backends.torchtitan_utils.actor": "97941f67e1b42c7f90afc24a012b30fa8a9fb9e918bba047a3431216ff53638f",
    "miles.backends.training_utils.torch_native.actor": "c80a240a60abe821193f092dc024ef7131463343b5283778fdecfb1a04766db1",
}


class PinError(RuntimeError):
    """A hooked upstream file is not the pinned one."""


def file_sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def source_path(module: ModuleType | str) -> str:
    if isinstance(module, str):
        spec = importlib.util.find_spec(module)
        if spec is None or not spec.origin:
            raise PinError(f"{module}: not importable, cannot check its pin")
        return spec.origin
    path = getattr(module, "__file__", None)
    if not path:
        raise PinError(f"{module.__name__}: no source file, cannot check its pin")
    return path


def verify(module: ModuleType | str, table: dict[str, str] | None = None) -> str:
    """Raise unless ``module``'s source file has the pinned sha256; return the digest."""
    table = FILES if table is None else table
    name = module if isinstance(module, str) else module.__name__
    want = table.get(name)
    if want is None:
        raise PinError(f"{name}: no pin recorded (a hook may only patch a pinned file)")
    path = source_path(module)
    got = file_sha256(path)
    if got != want:
        raise PinError(f"{name}: {path} sha256 {got} != pinned {want} (Miles {MILES_REVISION[:8]})")
    return got


def verify_all(table: dict[str, str] | None = None) -> dict[str, str]:
    """Every pinned file (contract test on the real install)."""
    table = FILES if table is None else table
    return {name: verify(name, table) for name in table}


def miles_checkout_revision(root: str) -> str | None:
    """The git HEAD of a Miles checkout, read from ``.git`` without running git (None if absent)."""
    head = os.path.join(root, ".git", "HEAD")
    if not os.path.isfile(head):
        return None
    ref = open(head).read().strip()
    if not ref.startswith("ref: "):
        return ref
    path = os.path.join(root, ".git", ref[5:])
    if os.path.isfile(path):
        return open(path).read().strip()
    packed = os.path.join(root, ".git", "packed-refs")
    if os.path.isfile(packed):
        for line in open(packed):
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref[5:]:
                return parts[0]
    return None
