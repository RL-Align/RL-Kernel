# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Versioned adapter-only publish, SHA-256 digest verification, and ACK barrier (RFC #1408 row 26).

Coordinates ``v0 -> v1 -> ...`` unmerged PEFT LoRA publication between the ``verl`` +
``mlite_actor`` trainer (row 24) and rollout workers (row 25 / PR #1470):
1. Computes the exact same SHA-256 ``adapter_digest`` and ``cache_salt`` as PR #1470's
   ``prefix_cache.py`` so publish metadata and vLLM prefix-cache invalidation stay aligned.
2. Blocks sampling fail-closed until EVERY expected rollout rank has loaded the version,
   invalidated stale prefix-cache pages, and returned a digest-verified :class:`RankAck`.
3. Refuses version replays, duplicate/stale digests published as a new version, merged
   weights (``modules_to_save``), base-model digest drift, and unsalted stale cache reuse.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONTRACT = "hy41-i4-adapter-publish-v1"
PEFT_EXPORT_MANIFEST_SCHEMA = "hy41-peft-export-manifest-v1"
RFC1408_MANIFEST_SCHEMA = "hy41-adapter-manifest-v1"
SUPPORTED_MANIFEST_SCHEMAS: tuple[str, ...] = (
    PEFT_EXPORT_MANIFEST_SCHEMA,
    RFC1408_MANIFEST_SCHEMA,
)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFETENSORS_DTYPE_TO_TORCH: dict[str, str] = {
    "BF16": "torch.bfloat16",
    "F32": "torch.float32",
    "F16": "torch.float16",
    "F64": "torch.float64",
}
_SAFETENSORS_DTYPE_BYTES: dict[str, int] = {
    "BF16": 2,
    "F32": 4,
    "F16": 2,
    "F64": 8,
}


def _require_non_bool_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PublishBarrierError(f"{name} must be an int, got {value!r}.")
    return value


class PublishBarrierError(RuntimeError):
    """Fail-closed error on missing ACK, digest mismatch, replay, or stale prefix cache."""


def compute_adapter_digest(adapter_dir: str | Path) -> str:
    """SHA-256 over ``adapter_config.json`` + ``adapter_model.safetensors``.

    Matches ``rl_engine.integrations.hy41_flash.prefix_cache.adapter_digest`` (PR #1470)
    byte-for-byte.
    """
    try:
        from rl_engine.integrations.hy41_flash.prefix_cache import adapter_digest

        return str(adapter_digest(adapter_dir))
    except ImportError:
        pass

    root = Path(adapter_dir)
    config = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8"))
    with open(root / "adapter_model.safetensors", "rb") as f:
        while chunk := f.read(1 << 22):
            digest.update(chunk)
    return digest.hexdigest()


def compute_safetensors_pair_checksums(weights_path: str | Path) -> dict[str, str]:
    """Compute #1504's canonical ``adapter_pair_checksum`` per target directly from safetensors."""
    try:
        raw = Path(weights_path).read_bytes()
    except OSError as exc:
        raise PublishBarrierError(
            f"Failed reading adapter_model.safetensors at {weights_path}: {exc}"
        ) from exc
    if len(raw) < 8:
        raise PublishBarrierError(
            f"Malformed adapter_model.safetensors at {weights_path}: file shorter than 8 bytes."
        )
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    if hdr_len == 0 or 8 + hdr_len > len(raw):
        raise PublishBarrierError(
            f"Malformed adapter_model.safetensors header at {weights_path} (hdr_len={hdr_len})."
        )
    try:
        header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    except Exception as exc:
        raise PublishBarrierError(
            f"Malformed adapter_model.safetensors JSON header at {weights_path}: {exc}"
        ) from exc
    if not isinstance(header, dict):
        raise PublishBarrierError(f"Malformed safetensors header at {weights_path}.")

    data_offset = 8 + hdr_len
    pairs: dict[str, dict[str, tuple[tuple[int, int], str, bytes]]] = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        m = re.fullmatch(r"(?:base_model\.model\.)?(.+)\.lora_([AB])\.weight", str(key))
        if m is None:
            raise PublishBarrierError(
                f"Adapter safetensors at {weights_path} contains forbidden non-LoRA key {key!r}."
            )
        if not isinstance(meta, dict):
            raise PublishBarrierError(f"Malformed tensor metadata for {key!r} in {weights_path}.")
        raw_dt = meta.get("dtype")
        dt_str = _SAFETENSORS_DTYPE_TO_TORCH.get(str(raw_dt))
        if dt_str is None:
            raise PublishBarrierError(f"Unsupported safetensors dtype {raw_dt!r} for {key!r}.")
        itemsize = _SAFETENSORS_DTYPE_BYTES[str(raw_dt)]
        raw_shape = meta.get("shape")
        if (
            not isinstance(raw_shape, list)
            or len(raw_shape) != 2
            or any(type(d) is not int or d <= 0 for d in raw_shape)
        ):
            raise PublishBarrierError(
                f"LoRA tensor {key!r} must have positive 2D int shape, got {raw_shape!r}."
            )
        shape = (raw_shape[0], raw_shape[1])
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or type(offsets[0]) is not int
            or type(offsets[1]) is not int
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or data_offset + offsets[1] > len(raw)
        ):
            raise PublishBarrierError(f"Invalid data_offsets for {key!r} in {weights_path}.")
        expected_nbytes = shape[0] * shape[1] * itemsize
        if offsets[1] - offsets[0] != expected_nbytes:
            raise PublishBarrierError(
                f"Tensor byte-size mismatch for {key!r}: offsets span "
                f"{offsets[1] - offsets[0]} bytes, expected {expected_nbytes} for "
                f"shape={shape} dtype={raw_dt}."
            )
        target, slot = m.group(1), m.group(2)
        target_slots = pairs.setdefault(target, {})
        if slot in target_slots:
            raise PublishBarrierError(
                f"Duplicate LoRA {slot} tensor for target {target!r} in {weights_path}."
            )
        tensor_bytes = raw[data_offset + offsets[0] : data_offset + offsets[1]]
        target_slots[slot] = (shape, dt_str, tensor_bytes)

    if not pairs:
        raise PublishBarrierError(
            f"Adapter safetensors at {weights_path} contains zero LoRA pairs."
        )

    checksums: dict[str, str] = {}
    for target, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            raise PublishBarrierError(
                f"Incomplete LoRA pair for {target!r} in {weights_path} (missing lora_A or lora_B)."
            )
        shape_a = ab["A"][0]
        shape_b = ab["B"][0]
        if shape_a[0] != shape_b[1]:
            raise PublishBarrierError(
                f"LoRA rank mismatch for {target!r} in {weights_path}: "
                f"A={shape_a}, B={shape_b}."
            )
        h = hashlib.sha256()
        for tag, slot in ((b"A:", "A"), (b"B:", "B")):
            shape, dt_str, tbytes = ab[slot]
            h.update(tag)
            h.update(str(shape).encode("ascii"))
            h.update(dt_str.encode("ascii"))
            h.update(tbytes)
        checksums[target] = h.hexdigest()
    return checksums


def make_adapter_cache_salt(digest: str) -> str:
    """Return the canonical ``rlk-hy41:<digest>`` prefix-cache salt (PR #1470 parity)."""
    try:
        from rl_engine.integrations.hy41_flash.prefix_cache import adapter_salt

        return str(adapter_salt(digest))
    except ImportError:
        return f"rlk-hy41:{digest}"


class _FallbackPrefixCacheGuard:
    """Standalone equivalent of PR #1470's ``PrefixCacheGuard`` when row 25 is absent."""

    def __init__(self, on_invalidate: Callable[[Any], None] | None = None) -> None:
        self.on_invalidate = on_invalidate
        self._writers: dict[tuple[str, str, str | None], str] = {}

    def check(self, name: str, path: str, digest: str, cache_salt: str | None = None) -> None:
        key = (name, path, cache_salt)
        writer = self._writers.setdefault(key, digest)
        if writer != digest:
            raise PublishBarrierError(
                f"Stale prefix cache for adapter {name!r} at {path}: "
                f"cached writer {writer[:12]} != active {digest[:12]} "
                "without reset_prefix_cache or updated cache_salt."
            )

    def invalidated(self, reason: str) -> tuple[str, ...]:
        digests = tuple(sorted(set(self._writers.values())))
        self._writers.clear()
        if self.on_invalidate is not None:
            self.on_invalidate({"reason": reason, "digests": digests})
        return digests


def _default_prefix_cache_guard() -> Any:
    try:
        from rl_engine.integrations.hy41_flash.prefix_cache import PrefixCacheGuard

        return PrefixCacheGuard()
    except ImportError:
        return _FallbackPrefixCacheGuard()


@dataclass(frozen=True)
class PublishedAdapterArtifact:
    """Immutable descriptor of a versioned adapter-only publish payload."""

    adapter_version: int
    adapter_name: str
    adapter_dir: str
    adapter_digest: str
    base_model_digest: str
    cache_salt: str
    targets: tuple[str, ...]
    unmerged: bool = True
    published_at_step: int = 0


@dataclass(frozen=True)
class RankAck:
    """Per-rank acknowledgment binding live worker weights, version, salt, and base identity.

    Each worker rank independently verifies and reports:
    - ``adapter_version``: derived from the rank's active LoRA slot/config (not echoed blindly).
    - ``adapter_digest``: SHA-256 over ``adapter_config.json`` + ``adapter_model.safetensors``.
    - ``cache_salt``: derived independently on the worker from ``adapter_digest``.
    - ``base_model_digest``: frozen base-model digest checked against the published manifest.
    - ``installed_weights_digest``: SHA-256 read back from live GPU LoRA slot buffers on that rank.
    - ``worker_base_weights_digest``: SHA-256 read back from live non-LoRA base parameters on that
      rank's GPU (checked invariant against boot-time snapshot to prove zero base mutation/merge).
    """

    rank: int
    adapter_version: int
    adapter_digest: str
    base_model_digest: str
    cache_invalidated: bool
    cache_salt: str
    unmerged: bool = True
    executed_mode: str = ""
    installed_weights_digest: str = ""
    worker_base_weights_digest: str = ""


@dataclass(frozen=True)
class PublishReceipt:
    """Committed barrier receipt after every expected rollout rank has ACKed."""

    artifact: PublishedAdapterArtifact
    acks: tuple[RankAck, ...]
    invalidated_digests: tuple[str, ...]
    barrier_complete: bool


class AdapterPublishCoordinator:
    """Monotonic versioned adapter-only publisher with strict per-rank ACK barrier."""

    def __init__(
        self,
        *,
        expected_ranks: Sequence[int],
        base_model_digest: str,
        prefix_cache_guard: Any = None,
    ) -> None:
        ranks = tuple(sorted(int(r) for r in expected_ranks))
        if not ranks or len(set(ranks)) != len(ranks):
            raise PublishBarrierError(
                f"expected_ranks must be a non-empty unique sequence, got {expected_ranks!r}"
            )
        if not str(base_model_digest):
            raise PublishBarrierError("base_model_digest must be non-empty.")

        self.expected_ranks: tuple[int, ...] = ranks
        self.base_model_digest = str(base_model_digest)
        self.prefix_cache_guard = (
            prefix_cache_guard if prefix_cache_guard is not None else _default_prefix_cache_guard()
        )

        self._pending: PublishedAdapterArtifact | None = None
        self._pending_acks: dict[int, RankAck] = {}
        self._committed: PublishReceipt | None = None
        self._history: list[PublishReceipt] = []
        self._seen_digests: dict[str, int] = {}

    @property
    def active_receipt(self) -> PublishReceipt | None:
        return self._committed

    @property
    def pending_artifact(self) -> PublishedAdapterArtifact | None:
        return self._pending

    @property
    def history(self) -> tuple[PublishReceipt, ...]:
        return tuple(self._history)

    def missing_ack_ranks(self) -> tuple[int, ...]:
        if self._pending is None:
            return ()
        return tuple(r for r in self.expected_ranks if r not in self._pending_acks)

    def _validate_adapter_dir(
        self,
        adapter_dir: str | Path,
        *,
        adapter_version: int,
    ) -> tuple[str, tuple[str, ...]]:
        root = Path(adapter_dir)
        cfg_path = root / "adapter_config.json"
        weights_path = root / "adapter_model.safetensors"
        if not cfg_path.is_file() or not weights_path.is_file():
            raise PublishBarrierError(
                f"Adapter directory {str(root)!r} must contain adapter_config.json "
                "and adapter_model.safetensors."
            )
        try:
            peft_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise PublishBarrierError(
                f"Failed to parse adapter_config.json in {str(root)!r}: {exc}"
            ) from exc
        if not isinstance(peft_cfg, dict):
            raise PublishBarrierError("adapter_config.json must contain a JSON object.")
        if peft_cfg.get("peft_type") != "LORA":
            raise PublishBarrierError(
                f"Expected PEFT LORA adapter, got peft_type={peft_cfg.get('peft_type')!r}."
            )
        if peft_cfg.get("modules_to_save"):
            raise PublishBarrierError(
                "Adapter-only publish refuses modules_to_save / merged full weights."
            )
        if peft_cfg.get("hy41_unmerged") is False:
            raise PublishBarrierError("Adapter-only publish requires unmerged LoRA weights.")
        raw_peft_targets = peft_cfg.get("target_modules")
        if (
            not isinstance(raw_peft_targets, list)
            or not raw_peft_targets
            or not all(isinstance(t, str) and t for t in raw_peft_targets)
        ):
            raise PublishBarrierError("Refusing publish of adapter with empty target_modules.")
        if len(set(raw_peft_targets)) != len(raw_peft_targets):
            raise PublishBarrierError("Duplicate target_modules in adapter_config.json.")
        peft_target_set = set(raw_peft_targets)

        # Validate safetensors structure, reject non-LoRA keys, and verify 1-to-1 target coverage.
        pair_checksums = compute_safetensors_pair_checksums(weights_path)
        if set(pair_checksums.keys()) != peft_target_set:
            extra_st = sorted(set(pair_checksums.keys()) - peft_target_set)
            missing_st = sorted(peft_target_set - set(pair_checksums.keys()))
            raise PublishBarrierError(
                f"Safetensors targets mismatch adapter_config.json target_modules: "
                f"extra={extra_st[:5]}, missing={missing_st[:5]}."
            )

        digest = compute_adapter_digest(root)
        manifest_path = root / "adapter_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise PublishBarrierError(
                    f"Failed to parse adapter_manifest.json in {str(root)!r}: {exc}"
                ) from exc
            if not isinstance(manifest, dict):
                raise PublishBarrierError("adapter_manifest.json must contain a JSON object.")
            schema_ver = manifest.get("schema_version")
            if schema_ver not in SUPPORTED_MANIFEST_SCHEMAS:
                raise PublishBarrierError(
                    f"Unsupported adapter manifest schema_version={schema_ver!r}; "
                    f"expected one of {SUPPORTED_MANIFEST_SCHEMAS}."
                )
            if schema_ver == RFC1408_MANIFEST_SCHEMA:
                entries = manifest.get("entries")
                if not isinstance(entries, list) or not entries:
                    raise PublishBarrierError(
                        "RFC #1408 adapter manifest must contain a non-empty 'entries' list."
                    )
                m_digest = str(manifest.get("adapter_digest") or "")
                if not m_digest or m_digest != digest:
                    raise PublishBarrierError(
                        f"RFC #1408 adapter manifest missing or mismatched adapter_digest: "
                        f"manifest={m_digest!r} vs computed={digest!r}."
                    )
                m_ver = _require_non_bool_int("manifest.version", manifest.get("version"))
                if m_ver != int(adapter_version):
                    raise PublishBarrierError(
                        f"Adapter manifest version {m_ver} != "
                        f"requested publish version {adapter_version}."
                    )
                m_base = str(manifest.get("frozen_base_digest") or "")
                if not m_base or m_base != self.base_model_digest:
                    raise PublishBarrierError(
                        f"Base model digest mismatch: adapter built on {m_base[:12]!r} "
                        f"vs rollout base {self.base_model_digest[:12]!r}."
                    )
                seen_targets: set[str] = set()
                for idx, entry in enumerate(entries):
                    if not isinstance(entry, dict):
                        raise PublishBarrierError(
                            f"RFC #1408 adapter manifest entry[{idx}] must be an object."
                        )
                    if entry.get("unmerged") is not True:
                        raise PublishBarrierError(
                            "RFC #1408 adapter manifest entries must all have unmerged=True."
                        )
                    target = str(entry.get("target") or "")
                    if not target:
                        raise PublishBarrierError(
                            f"RFC #1408 adapter manifest entry[{idx}] is missing target."
                        )
                    if target in seen_targets:
                        raise PublishBarrierError(
                            f"Duplicate target {target!r} in RFC #1408 adapter manifest entries."
                        )
                    if "version" in entry:
                        e_ver = _require_non_bool_int(
                            f"entry[{target!r}].version", entry["version"]
                        )
                        if e_ver != int(adapter_version):
                            raise PublishBarrierError(
                                f"RFC #1408 entry {target!r} version {e_ver} != "
                                f"requested publish version {adapter_version}."
                            )
                    e_base = entry.get("frozen_base_digest")
                    if e_base is not None and str(e_base) != self.base_model_digest:
                        raise PublishBarrierError(
                            f"RFC #1408 entry {target!r} frozen_base_digest mismatch."
                        )
                    checksum = str(entry.get("checksum") or "")
                    if not _SHA256_HEX_RE.fullmatch(checksum):
                        raise PublishBarrierError(
                            f"RFC #1408 entry {target!r} must carry a valid 64-char SHA-256 "
                            f"checksum, got {checksum!r}."
                        )
                    expected_checksum = pair_checksums.get(target)
                    if expected_checksum is None:
                        raise PublishBarrierError(
                            f"RFC #1408 entry {target!r} not found in adapter_model.safetensors."
                        )
                    if checksum != expected_checksum:
                        raise PublishBarrierError(
                            f"RFC #1408 entry {target!r} checksum mismatch: "
                            f"manifest={checksum[:12]} vs safetensors={expected_checksum[:12]}."
                        )
                    seen_targets.add(target)
                if seen_targets != set(pair_checksums.keys()):
                    unmanifested = sorted(set(pair_checksums.keys()) - seen_targets)
                    raise PublishBarrierError(
                        f"RFC #1408 adapter manifest omits safetensors target(s): "
                        f"{unmanifested[:5]}."
                    )
                targets = tuple(sorted(seen_targets))
            else:
                if manifest.get("unmerged") is not True:
                    raise PublishBarrierError(
                        "Adapter manifest must have unmerged=True (boolean); refusing publish."
                    )
                if manifest.get("adapter_digest") != digest:
                    raise PublishBarrierError(
                        f"Adapter manifest digest mismatch: "
                        f"manifest={manifest.get('adapter_digest')} vs computed={digest}."
                    )
                m_ver = _require_non_bool_int(
                    "manifest.adapter_version", manifest.get("adapter_version")
                )
                if m_ver != int(adapter_version):
                    raise PublishBarrierError(
                        f"Adapter manifest version {m_ver} != "
                        f"requested publish version {adapter_version}."
                    )
                m_base = str(manifest.get("base_model_digest") or "")
                if not m_base or m_base != self.base_model_digest:
                    raise PublishBarrierError(
                        f"Base model digest mismatch: adapter built on {m_base[:12]!r} "
                        f"vs rollout base {self.base_model_digest[:12]!r}."
                    )
                raw_m_targets = manifest.get("targets")
                if (
                    not isinstance(raw_m_targets, list)
                    or not raw_m_targets
                    or not all(isinstance(t, str) and t for t in raw_m_targets)
                ):
                    raise PublishBarrierError(
                        "Adapter manifest must carry a non-empty list of target names."
                    )
                if len(set(raw_m_targets)) != len(raw_m_targets):
                    raise PublishBarrierError("Duplicate targets in adapter_manifest.json.")
                if set(raw_m_targets) != peft_target_set:
                    raise PublishBarrierError(
                        "Adapter manifest targets do not match adapter_config.json target_modules."
                    )
                m_pairs = manifest.get("pair_checksums")
                if m_pairs is not None:
                    if not isinstance(m_pairs, dict):
                        raise PublishBarrierError("Adapter manifest pair_checksums must be a dict.")
                    if m_pairs:
                        if set(m_pairs.keys()) != peft_target_set:
                            raise PublishBarrierError(
                                "Adapter manifest pair_checksums keys mismatch targets."
                            )
                        for t, exp_c in pair_checksums.items():
                            got_c = str(m_pairs.get(t) or "")
                            if got_c != exp_c:
                                raise PublishBarrierError(
                                    f"Adapter manifest pair_checksum mismatch on {t!r}: "
                                    f"manifest={got_c[:12]!r} vs safetensors={exp_c[:12]!r}."
                                )
                targets = tuple(raw_m_targets)
        else:
            targets = tuple(raw_peft_targets)

        return digest, targets

    def publish_version(
        self,
        adapter_dir: str | Path,
        *,
        adapter_version: int,
        adapter_name: str = "hy41_lora",
        step: int = 0,
        allow_unchanged_digest: bool = False,
    ) -> PublishedAdapterArtifact:
        """Stage a new adapter version; sampling stays blocked until every rank ACKs."""
        if self._pending is not None:
            raise PublishBarrierError(
                f"Cannot publish v{adapter_version}: previous publish "
                f"v{self._pending.adapter_version} is still awaiting ACKs from ranks "
                f"{self.missing_ack_ranks()}."
            )
        ver = _require_non_bool_int("adapter_version", adapter_version)
        if ver < 0:
            raise PublishBarrierError(f"adapter_version must be >= 0, got {ver}.")
        if self._committed is not None and ver <= self._committed.artifact.adapter_version:
            raise PublishBarrierError(
                f"Version replay refused: requested v{ver} <= committed "
                f"v{self._committed.artifact.adapter_version}."
            )

        digest, targets = self._validate_adapter_dir(adapter_dir, adapter_version=ver)
        if not allow_unchanged_digest and digest in self._seen_digests:
            prev_ver = self._seen_digests[digest]
            raise PublishBarrierError(
                f"Digest replay refused: v{ver} carries identical adapter digest "
                f"{digest[:12]} already published at v{prev_ver}."
            )

        artifact = PublishedAdapterArtifact(
            adapter_version=ver,
            adapter_name=str(adapter_name),
            adapter_dir=str(Path(adapter_dir).resolve()),
            adapter_digest=digest,
            base_model_digest=self.base_model_digest,
            cache_salt=make_adapter_cache_salt(digest),
            targets=targets,
            unmerged=True,
            published_at_step=int(step),
        )
        self._pending = artifact
        self._pending_acks = {}
        return artifact

    def acknowledge_rank(self, ack: RankAck) -> PublishReceipt | None:
        """Record a rank's ACK; commits barrier and returns receipt once all ranks ACK."""
        if self._pending is None:
            raise PublishBarrierError(
                f"Unexpected ACK from rank {ack.rank} for v{ack.adapter_version}: "
                "no publish is currently pending."
            )
        art = self._pending
        if ack.rank not in self.expected_ranks:
            raise PublishBarrierError(
                f"Unexpected rank {ack.rank}; expected ranks {self.expected_ranks}."
            )
        if ack.rank in self._pending_acks:
            raise PublishBarrierError(
                f"Duplicate ACK from rank {ack.rank} for v{art.adapter_version}."
            )
        if not ack.unmerged:
            raise PublishBarrierError(
                f"Rank {ack.rank} reported merged weights (unmerged=False); refusing ACK."
            )
        if ack.adapter_version != art.adapter_version:
            raise PublishBarrierError(
                f"Rank {ack.rank} ACK version mismatch: got v{ack.adapter_version}, "
                f"expected v{art.adapter_version}."
            )
        if ack.adapter_digest != art.adapter_digest:
            raise PublishBarrierError(
                f"Rank {ack.rank} ACK digest mismatch: got {ack.adapter_digest[:12]}, "
                f"expected {art.adapter_digest[:12]}."
            )
        if ack.base_model_digest != self.base_model_digest:
            raise PublishBarrierError(
                f"Rank {ack.rank} base_model_digest mismatch: "
                f"{ack.base_model_digest[:12]} != {self.base_model_digest[:12]}."
            )
        if ack.cache_salt != art.cache_salt:
            raise PublishBarrierError(
                f"Rank {ack.rank} cache_salt mismatch: {ack.cache_salt!r} != {art.cache_salt!r}."
            )
        # Transitioning from an earlier committed version requires explicit cache invalidation.
        if self._committed is not None and not ack.cache_invalidated:
            raise PublishBarrierError(
                f"Rank {ack.rank} ACK for v{art.adapter_version} did not invalidate "
                f"prefix cache from v{self._committed.artifact.adapter_version}."
            )

        if len(self._pending_acks) + 1 < len(self.expected_ranks):
            self._pending_acks[ack.rank] = ack
            return None

        # All ranks ACKed: invalidate driver-side prefix-cache guard BEFORE committing so a
        # callback failure does not leave _pending_acks mutated/wedged.
        invalidated_digests: tuple[str, ...] = ()
        if self._committed is not None:
            prev_ver = self._committed.artifact.adapter_version
            invalidated_digests = self.reset_prefix_cache(
                f"adapter_publish:v{prev_ver}->v{art.adapter_version}"
            )

        self._pending_acks[ack.rank] = ack
        receipt = PublishReceipt(
            artifact=art,
            acks=tuple(self._pending_acks[r] for r in self.expected_ranks),
            invalidated_digests=invalidated_digests,
            barrier_complete=True,
        )
        self._committed = receipt
        self._history.append(receipt)
        self._seen_digests[art.adapter_digest] = art.adapter_version
        self._pending = None
        self._pending_acks = {}
        return receipt

    def reset_prefix_cache(self, reason: str) -> tuple[str, ...]:
        """Notify the prefix-cache guard that rollout cache pages were dropped."""
        event = self.prefix_cache_guard.invalidated(reason)
        if hasattr(event, "digests"):
            return tuple(event.digests)
        return tuple(event)

    def assert_ready_for_sampling(
        self,
        *,
        expected_version: int | None = None,
        cache_salt: str | None = None,
        adapter_path_override: str | None = None,
    ) -> PublishReceipt:
        """Fail-closed sampling gate: blocks if any ACK is missing or cache key is stale."""
        if self._pending is not None:
            raise PublishBarrierError(
                f"Sampling blocked: publish v{self._pending.adapter_version} is awaiting "
                f"ACK from rank(s) {self.missing_ack_ranks()}."
            )
        if self._committed is None or not self._committed.barrier_complete:
            raise PublishBarrierError("Sampling blocked: no adapter version has been committed.")

        art = self._committed.artifact
        if expected_version is not None and int(expected_version) != art.adapter_version:
            raise PublishBarrierError(
                f"Sampling blocked: caller requested v{expected_version}, "
                f"but committed version is v{art.adapter_version}."
            )
        if cache_salt is not None and cache_salt != art.cache_salt:
            raise PublishBarrierError(
                f"Sampling blocked: stale cache_salt {cache_salt!r} != active {art.cache_salt!r}."
            )
        effective_path = adapter_path_override or art.adapter_dir
        try:
            self.prefix_cache_guard.check(
                art.adapter_name,
                effective_path,
                art.adapter_digest,
                cache_salt=cache_salt,
            )
        except PublishBarrierError:
            raise
        except Exception as exc:
            # Wraps PR #1470's StalePrefixCacheError into PublishBarrierError cleanly.
            raise PublishBarrierError(str(exc)) from exc
        return self._committed

    def publish_and_apply_to_workers(
        self,
        workers: Iterable[Any],
        adapter_dir: str | Path,
        *,
        adapter_version: int,
        adapter_name: str = "hy41_lora",
        step: int = 0,
        allow_unchanged_digest: bool = False,
    ) -> PublishReceipt:
        """Publish to all rollout workers, collect ACKs, and verify complete barrier."""
        artifact = self.publish_version(
            adapter_dir,
            adapter_version=adapter_version,
            adapter_name=adapter_name,
            step=step,
            allow_unchanged_digest=allow_unchanged_digest,
        )
        receipt: PublishReceipt | None = None
        for worker in workers:
            acks = worker.apply_adapter_and_invalidate(artifact)
            if isinstance(acks, RankAck):
                receipt = self.acknowledge_rank(acks)
            else:
                for ack in acks:
                    receipt = self.acknowledge_rank(ack)
        if receipt is None:
            raise PublishBarrierError(
                f"Publish barrier incomplete for v{adapter_version}: missing ACK from "
                f"rank(s) {self.missing_ack_ranks()}."
            )
        return receipt


__all__ = [
    "CONTRACT",
    "PEFT_EXPORT_MANIFEST_SCHEMA",
    "RFC1408_MANIFEST_SCHEMA",
    "SUPPORTED_MANIFEST_SCHEMAS",
    "AdapterPublishCoordinator",
    "PublishBarrierError",
    "PublishReceipt",
    "PublishedAdapterArtifact",
    "RankAck",
    "compute_adapter_digest",
    "compute_safetensors_pair_checksums",
    "make_adapter_cache_salt",
]
