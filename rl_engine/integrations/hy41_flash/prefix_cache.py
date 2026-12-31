# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Keep prefix-cache pages from outliving the adapter that wrote them.

vLLM's block hash holds an adapter's name and path, not its weights, so an adapter
replaced in place (``load_inplace``, or new files under the same path) still hits the
pages of the old one. Two guards:

- :func:`adapter_salt` gives a prompt a ``cache_salt`` derived from the adapter's bytes;
  pages of other weights then never match.
- :class:`PrefixCacheGuard` refuses a request whose unsalted key was last used with
  different weights and no cache reset since.

``PrefixCacheGuard.on_invalidate`` is the one hook for RFC #1408 row 45: it receives each
:class:`CacheInvalidation`, which that row maps to its ``CacheState``.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from collections.abc import Callable
from dataclasses import dataclass


class StalePrefixCacheError(RuntimeError):
    """Prefix-cache pages written with other adapter weights would be reused."""


def adapter_digest(adapter_dir: str | pathlib.Path) -> str:
    """SHA-256 over a PEFT adapter directory's weights and the config that scales them."""
    root = pathlib.Path(adapter_dir)
    config = json.loads((root / "adapter_config.json").read_text())
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    with open(root / "adapter_model.safetensors", "rb") as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_salt(digest: str) -> str:
    """The ``cache_salt`` of prompts run with the adapter of this digest."""
    return f"rlk-hy41:{digest}"


@dataclass(frozen=True)
class CacheInvalidation:
    """All prefix-cache pages were dropped; ``digests`` are the adapters that wrote them."""

    reason: str
    digests: tuple[str, ...]


class PrefixCacheGuard:
    """Tracks which weights wrote the pages of each vLLM cache key (driver side)."""

    def __init__(self, on_invalidate: Callable[[CacheInvalidation], None] | None = None):
        self.on_invalidate = on_invalidate
        self._writers: dict[tuple[str, str, str | None], str] = {}

    def check(self, name: str, path: str, digest: str, cache_salt: str | None = None) -> None:
        """Call before running requests with adapter ``name`` at ``path``."""
        key = (name, path, cache_salt)
        writer = self._writers.setdefault(key, digest)
        if writer != digest:
            raise StalePrefixCacheError(
                f"adapter {name!r} at {path} changed ({writer[:12]} -> {digest[:12]}) but vLLM's "
                "prefix-cache key did not: reset the prefix cache, or pass "
                "cache_salt=adapter_salt(digest)"
            )

    def invalidated(self, reason: str) -> CacheInvalidation:
        """Call after ``reset_prefix_cache`` succeeded."""
        event = CacheInvalidation(reason, tuple(sorted(set(self._writers.values()))))
        self._writers.clear()
        if self.on_invalidate is not None:
            self.on_invalidate(event)
        return event
