# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen4 test fixtures."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from tests.models.qwen4.hf526_env import restore_interpreter


@pytest.fixture(scope="module", autouse=True)
def _restore_hf526_after_module() -> Iterator[None]:
    """Undo any transformers>=5.26 venv switch performed by this module."""
    yield
    restore_interpreter()
