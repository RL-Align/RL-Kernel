# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Load verl ``RLHFDataset._build_messages`` without importing the full verl stack.

QW4-56 mirrors that method in :func:`build_verl_vlm_messages`. This bridge
AST-extracts the upstream implementation from a local FinAgent/verl checkout so
tests can prove structural parity without requiring ``ray`` / ``tensordict`` /
``datasets`` (which ``verl/__init__.py`` pulls in transitively).
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path
from typing import Any

def resolve_verl_rl_dataset_path() -> Path | None:
    """Return ``rl_dataset.py`` from ``RL_KERNEL_VERL_RL_DATASET``, else None.

    No hard-coded personal/fleet paths: callers must pin an explicit file via
    the environment variable (or skip the AST-parity test).
    """
    import os

    override = os.environ.get("RL_KERNEL_VERL_RL_DATASET")
    if not override:
        return None
    path = Path(override)
    return path if path.is_file() else None


def load_verl_build_messages() -> Callable[..., list[dict[str, Any]]] | None:
    """Return an unbound ``_build_messages(self, example, key)`` callable, or None.

    The returned function expects a lightweight ``self`` with attributes
    ``image_key``, ``video_key``, ``audio_key``, and a truthy ``processor``.
    """
    path = resolve_verl_rl_dataset_path()
    if path is None:
        return None

    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    method: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "RLHFDataset":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_build_messages":
                    method = item
                    break
    if method is None:
        raise RuntimeError(f"_build_messages not found in {path}")

    # Reuse the extracted FunctionDef node (keeps type_params on 3.12+).
    method.name = "verl_build_messages"
    method.decorator_list = []
    func = method
    module = ast.Module(
        body=[
            ast.Import(names=[ast.alias("copy", None)]),
            ast.Import(names=[ast.alias("os", None)]),
            ast.Import(names=[ast.alias("re", None)]),
            ast.ImportFrom("io", [ast.alias("BytesIO", None)], level=0),
            ast.ImportFrom("PIL", [ast.alias("Image", None)], level=0),
            func,
        ],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    namespace: dict[str, Any] = {"__name__": "verl_bridge_build_messages"}
    exec(compile(module, str(path), "exec"), namespace)  # noqa: S102 — intentional AST extract
    return namespace["verl_build_messages"]


def make_verl_build_messages_self(
    *,
    image_key: str = "images",
    video_key: str = "videos",
    audio_key: str = "audios",
) -> Any:
    """Minimal stand-in for ``RLHFDataset`` attributes read by ``_build_messages``."""

    class _VerlSelf:
        pass

    obj = _VerlSelf()
    obj.image_key = image_key
    obj.video_key = video_key
    obj.audio_key = audio_key
    obj.processor = object()  # only checked for truthiness
    return obj


def content_type_sequence(messages: list[dict[str, Any]]) -> list[list[str]]:
    """Extract ``type`` sequences from structured message contents."""
    rows: list[list[str]] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            rows.append([str(part.get("type")) for part in content if isinstance(part, dict)])
        else:
            rows.append([])
    return rows
