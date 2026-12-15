# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""DeepSeek-V4.1-Flash on the DSv4 batch-invariant kernel set (design: dsv41-design.md)."""

from .config import FULL, REINDEX, REUSE, WINDOW, Dsv41Config, LayerRole, release_config, toy_config
from .revisions import (
    DEFAULT_REVISION_TAG,
    OFFICIAL_CONFIG_SHA256,
    OFFICIAL_TOKENIZER_SHA256,
    REVISIONS,
    Dsv41RevisionSpec,
    check_config_bytes,
    get_revision,
    verify_checkpoint_identity,
)

__all__ = [
    "DEFAULT_REVISION_TAG",
    "FULL",
    "OFFICIAL_CONFIG_SHA256",
    "OFFICIAL_TOKENIZER_SHA256",
    "REINDEX",
    "REUSE",
    "REVISIONS",
    "WINDOW",
    "Dsv41Config",
    "Dsv41RevisionSpec",
    "LayerRole",
    "check_config_bytes",
    "get_revision",
    "release_config",
    "toy_config",
    "verify_checkpoint_identity",
]
