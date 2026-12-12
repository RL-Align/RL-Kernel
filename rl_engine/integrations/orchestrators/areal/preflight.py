# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Validate launch destinations without creating run artifacts."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Sequence


def validate_output_paths(
    *,
    inputs: Sequence[Path],
    outputs: Sequence[tuple[str, Path]],
    directories: Sequence[tuple[str, Path]] = (),
) -> None:
    """Keep output files distinct and ensure their directory paths can be used."""
    files: list[tuple[str, Path, Path]] = []
    required_directories = list(directories)

    def resolve(path: Path) -> Path:
        try:
            return path.resolve()
        except (OSError, RuntimeError) as error:
            raise SystemExit(f"{path}: cannot resolve path: {error}") from error

    def distinct(label: str, path: Path, resolved: Path) -> None:
        for other_label, other_path, other_resolved in files:
            same = resolved == other_resolved
            if not same:
                try:
                    same = os.path.samefile(path, other_path)
                except (FileNotFoundError, NotADirectoryError):
                    pass
                except OSError as error:
                    raise SystemExit(f"{path}: cannot compare paths: {error}") from error
            if same:
                raise SystemExit(f"{label} ({path}) must differ from {other_label} ({other_path})")

    def check_type(path: Path, label: str, *, directory: bool) -> None:
        try:
            mode = path.stat().st_mode
        except FileNotFoundError:
            return
        except OSError as error:
            raise SystemExit(f"{label} ({path}): {error}") from error
        if directory and not stat.S_ISDIR(mode):
            raise SystemExit(f"{label} ({path}) must be a directory")
        if not directory and not stat.S_ISREG(mode):
            raise SystemExit(f"{label} ({path}) must be a regular file")

    files.extend(("--areal-config", path, resolve(path)) for path in inputs)
    for label, path in outputs:
        resolved = resolve(path)
        distinct(label, path, resolved)
        files.append((label, path, resolved))
        required_directories.append((f"{label} parent", path.parent))

    checked: set[Path] = set()
    for label, path in required_directories:
        resolved = resolve(path)
        distinct(label, path, resolved)
        for parent in (path, *path.parents, resolved, *resolved.parents):
            if parent in checked:
                continue
            if any(parent == file_path for _, _, file_path in files):
                raise SystemExit(f"{label} ({path}) needs a directory at file path {parent}")
            check_type(parent, label, directory=True)
            checked.add(parent)

    for label, path in outputs:
        check_type(path, label, directory=False)
