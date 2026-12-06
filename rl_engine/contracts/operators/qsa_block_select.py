# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4-35B-A3B QSA block-selection geometry (QW4-23).

See ``docs/contracts/qsa_block_select.md`` for the selection rule.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True)
class QSABlockSelectContract:
    """Top-``block_topk`` selection over blocks of ``compress_ratio`` tokens.

    A query at in-sequence position ``p`` sees the ``(p + 1) // compress_ratio``
    complete blocks before it plus the ``(p + 1) % compress_ratio`` tokens of its
    open block. Position ``-1`` marks a padding row, which sees nothing.
    ``stable_topk`` checks its own ``block_topk`` limit (2048) when selecting.
    """

    block_topk: int
    compress_ratio: int

    def __post_init__(self) -> None:
        if not _is_positive_int(self.block_topk):
            raise ValueError(f"block_topk must be a positive int, got {self.block_topk!r}")
        if not _is_positive_int(self.compress_ratio):
            raise ValueError(f"compress_ratio must be a positive int, got {self.compress_ratio!r}")

    @property
    def selection_width(self) -> int:
        """Token columns per query: the selected blocks plus the open block's tail."""
        return self.block_topk * self.compress_ratio + self.compress_ratio - 1


def qwen4_qsa_block_select_contract(config: Mapping[str, Any]) -> QSABlockSelectContract:
    """Build the contract from a Qwen4 HF ``config.json`` dict or its ``text_config``."""
    if not isinstance(config, Mapping):
        raise ValueError(f"Qwen4 config must be a mapping, got {type(config).__name__}")
    text_config = config.get("text_config", config)
    if not isinstance(text_config, Mapping):
        raise ValueError(f"Qwen4 text_config must be a mapping, got {type(text_config).__name__}")
    missing = [k for k in ("indexer_budget", "indexer_compress_ratio") if k not in text_config]
    if missing:
        raise ValueError(f"Qwen4 text_config is missing QSA fields {missing}")
    budget = text_config["indexer_budget"]
    ratio = text_config["indexer_compress_ratio"]
    if not (_is_positive_int(budget) and _is_positive_int(ratio)) or budget % ratio:
        raise ValueError(
            f"indexer_budget ({budget!r}) must be a positive multiple of "
            f"indexer_compress_ratio ({ratio!r})"
        )
    return QSABlockSelectContract(block_topk=budget // ratio, compress_ratio=ratio)


__all__ = ["QSABlockSelectContract", "qwen4_qsa_block_select_contract"]
