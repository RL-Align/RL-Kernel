# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Compatibility fallback for exact rollout/train log-probability consistency stats.

AReaL#3 (RL-Align/AReaL#3 head ``a62d183d``) adds
:func:`log_rollout_train_consistency_stats` to ``areal.trainer.ppo.stats`` and
calls it from ``PPOActor``. Older AReaL checkouts do not log these metrics.
This module installs a post-import hook on ``areal.trainer.ppo.actor`` that
records the same keys and values from the actor's existing log-probability
comparison. Observation logging is best-effort: failures warn once and never
fail training.
"""

from __future__ import annotations

import functools
import importlib
import logging
import sys
from collections.abc import Callable, Mapping
from types import ModuleType
from typing import Any

import torch

logger = logging.getLogger(__name__)

_ACTOR_MODULE = "areal.trainer.ppo.actor"
_STATS_MODULE = "areal.trainer.ppo.stats"
_ORIGINAL_ATTR = "__rl_kernel_consistency_stats_original__"
_FINDER_MARKER = "_rl_kernel_consistency_stats_post_import"
_WARNED: set[str] = set()

# Cumulative |train logp - rollout logp| thresholds. Fixed values keep metric
# keys and the cross-worker reduction identical on every rank, and the
# fractions form an empirical CDF from which percentiles can be read.
_LOGP_ABS_DIFF_THRESHOLDS = (
    ("0", 0.0),
    ("1e_6", 1e-6),
    ("1e_4", 1e-4),
    ("1e_2", 1e-2),
    ("1", 1.0),
)


def _warn_once(message: str) -> None:
    """Log ``message`` once per process without letting logging raise."""
    if message in _WARNED:
        return
    _WARNED.add(message)
    try:
        logger.warning(message)
    except Exception:
        pass


def _rows(value: torch.Tensor) -> torch.Tensor:
    return value.unsqueeze(0) if value.ndim == 1 else value


def rollout_train_version_masks(
    versions: torch.Tensor,
    current_version: int,
    mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Split supervised tokens by the policy version that generated them.

    ``versions`` is next-token aligned, with negative values for tokens that
    were not generated (prompts, padding). Only ``same_version`` tokens compare
    two log-probabilities from identical weights; ``stale`` tokens also include
    genuine policy change. ``mixed_seq_same_version`` are same-version tokens in
    sequences that span several versions, i.e. generation was interrupted by a
    weight update and resumed.
    """
    versions = versions.to(device=mask.device, dtype=torch.int64)
    generated = mask & (versions >= 0)
    same = generated & (versions == int(current_version))
    stale = generated & (versions < int(current_version))
    rows_generated = _rows(generated)
    rows_versions = _rows(versions)
    high = torch.where(rows_generated, rows_versions, torch.iinfo(torch.int64).min)
    low = torch.where(rows_generated, rows_versions, torch.iinfo(torch.int64).max)
    mixed_rows = rows_generated.any(dim=-1) & (high.amax(dim=-1) > low.amin(dim=-1))
    mixed = (rows_generated & mixed_rows.unsqueeze(-1)).reshape(generated.shape)
    return {
        "same_version": same,
        "stale": stale,
        "mixed_seq_same_version": same & mixed,
    }


def _validate_shapes(
    train_logp: torch.Tensor,
    rollout_logp: torch.Tensor,
    mask: torch.Tensor,
) -> bool:
    """Return True when all three tensors align, else warn once and return False."""
    if train_logp.shape == rollout_logp.shape == mask.shape:
        return True
    _warn_once(
        "Skipping rollout/train consistency metrics due to shape mismatch: "
        f"train_logp={tuple(train_logp.shape)}, rollout_logp={tuple(rollout_logp.shape)}, "
        f"loss_mask={tuple(mask.shape)}."
    )
    return False


def _validate_version_shape(versions: torch.Tensor, mask: torch.Tensor) -> bool:
    """Return True when versions aligns with mask, else warn once and return False."""
    if versions.shape == mask.shape:
        return True
    _warn_once(
        "Skipping the version split of rollout/train consistency metrics due to "
        f"shape mismatch: versions={tuple(versions.shape)}, "
        f"loss_mask={tuple(mask.shape)}."
    )
    return False


def _emit_split_stats(
    split: torch.Tensor,
    name: str,
    *,
    ones: torch.Tensor,
    mismatch: torch.Tensor,
    finite: torch.Tensor,
    finite_ratio: torch.Tensor,
    abs_delta: torch.Tensor,
    ratio_dev: torch.Tensor,
) -> None:
    """Emit counts, magnitude summaries and threshold fractions for one split."""
    from areal.utils import stats_tracker
    from areal.utils.stats_tracker import ReduceType

    prefix = f"{name}_" if name else ""
    if name:
        stats_tracker.stat_compact(
            split,
            ReduceType.SUM,
            **{
                f"n_{name}_tokens": ones,
                f"{name}_mismatch_tokens": mismatch,
            },
        )
    stats_tracker.stat_compact(
        split & finite,
        ReduceType.AVG_MIN_MAX,
        **{f"{prefix}logp_abs_diff": abs_delta},
    )
    stats_tracker.stat_compact(
        split & finite_ratio,
        ReduceType.AVG_MIN_MAX,
        **{f"{prefix}importance_ratio_abs_dev": ratio_dev},
    )
    stats_tracker.stat_compact(
        split & finite,
        ReduceType.AVG,
        **{
            f"{prefix}logp_abs_diff_le_{tag}_fraction": (abs_delta <= threshold).double()
            for tag, threshold in _LOGP_ABS_DIFF_THRESHOLDS
        },
    )


def _emit_rollout_train_consistency_stats(
    train_logp: torch.Tensor,
    rollout_logp: torch.Tensor,
    mask: torch.Tensor,
    versions: torch.Tensor | None = None,
    current_version: int | None = None,
) -> None:
    if not _validate_shapes(train_logp, rollout_logp, mask):
        return
    if versions is not None and current_version is not None:
        if not torch.is_tensor(versions):
            _warn_once(
                "Skipping the version split of rollout/train consistency metrics "
                "because versions is not a tensor."
            )
            versions = None
        elif not _validate_version_shape(versions, mask):
            versions = None

    mask = mask.bool()
    delta = train_logp.detach().double() - rollout_logp.detach().double()
    finite = torch.isfinite(delta)
    abs_delta = torch.where(finite, delta.abs(), 0.0)
    ratio_dev = torch.where(finite, delta.expm1().abs(), 0.0)
    finite_ratio = finite & torch.isfinite(ratio_dev)
    ones = torch.ones_like(delta)
    # NaN != 0, so non-finite tokens also count as mismatches.
    mismatch = (delta != 0).double()

    splits: dict[str, torch.Tensor] = {"": mask}
    if versions is not None and current_version is not None:
        splits.update(rollout_train_version_masks(versions, current_version, mask))

    from areal.utils import stats_tracker
    from areal.utils.stats_tracker import ReduceType

    with stats_tracker.scope("compute_logp"):
        with stats_tracker.scope("consistency"):
            stats_tracker.stat_compact(
                mask,
                ReduceType.SUM,
                n_valid_tokens=ones,
                mismatch_tokens=mismatch,
                nonfinite_tokens=(~finite).double(),
            )
            for name, split in splits.items():
                _emit_split_stats(
                    split,
                    name,
                    ones=ones,
                    mismatch=mismatch,
                    finite=finite,
                    finite_ratio=finite_ratio,
                    abs_delta=abs_delta,
                    ratio_dev=ratio_dev,
                )


def log_rollout_train_consistency_stats(
    train_logp: torch.Tensor,
    rollout_logp: torch.Tensor,
    mask: torch.Tensor,
    versions: torch.Tensor | None = None,
    current_version: int | None = None,
) -> None:
    """Log exact train/rollout log-probability agreement, split by policy version.

    Mirrors AReaL#3's metric computation while treating all failures as
    observation-only: shape or runtime errors warn once and return.
    """
    try:
        if not all(torch.is_tensor(value) for value in (train_logp, rollout_logp, mask)):
            raise TypeError("train_logp, rollout_logp, and mask must be tensors")
        _emit_rollout_train_consistency_stats(
            train_logp,
            rollout_logp,
            mask,
            versions=versions,
            current_version=current_version,
        )
    except Exception as error:
        _warn_once(
            f"Skipping rollout/train consistency metrics after {type(error).__name__}: {error}"
        )


def _actor_current_version(actor: Any) -> Any:
    engine = getattr(actor, "engine", None)
    get_version = getattr(engine, "get_version", None)
    return get_version() if callable(get_version) else None


def _record_actor_consistency_stats(actor: Any, train_logp: Any, data: Any) -> None:
    try:
        if train_logp is None or not torch.is_tensor(train_logp):
            return
        if not isinstance(data, Mapping):
            return
        if "logprobs" not in data or "loss_mask" not in data:
            return
        raw_logprobs = data["logprobs"]
        raw_mask = data["loss_mask"]
        if not torch.is_tensor(raw_logprobs) or not torch.is_tensor(raw_mask):
            return

        rollout_logp = torch.roll(raw_logprobs, shifts=-1, dims=-1).to(train_logp.device)
        loss_mask = torch.roll(raw_mask.bool(), shifts=-1, dims=-1).to(train_logp.device)
        if loss_mask.ndim > 0 and loss_mask.shape[-1] > 0:
            loss_mask[..., -1] = False
        if not _validate_shapes(train_logp, rollout_logp, loss_mask):
            return

        versions = data.get("versions")
        if torch.is_tensor(versions):
            versions = torch.roll(versions, shifts=-1, dims=-1).to(train_logp.device)
            if versions.ndim > 0 and versions.shape[-1] > 0:
                versions[..., -1] = -1
            if not _validate_version_shape(versions, loss_mask):
                versions = None
        else:
            versions = None
        log_rollout_train_consistency_stats(
            train_logp,
            rollout_logp,
            loss_mask,
            versions=versions,
            current_version=_actor_current_version(actor),
        )
    except Exception as error:
        _warn_once(
            f"Skipping rollout/train consistency metrics after {type(error).__name__}: {error}"
        )


def _argument(args: tuple[Any, ...], kwargs: Mapping[str, Any], name: str, index: int) -> Any:
    """Read an actor-call argument by keyword, falling back to its positional slot."""
    if name in kwargs:
        return kwargs[name]
    return args[index] if len(args) > index else None


def _wrap_actor_method(
    original: Callable[..., Any],
    *,
    train_logp_is_result: bool,
) -> Callable[..., Any]:
    """Wrap an actor method: upstream errors propagate; observation is best-effort."""

    @functools.wraps(original)
    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        # Never guard the upstream call: its exceptions must propagate untouched.
        result = original(self, *args, **kwargs)
        try:
            train_logp = (
                result if train_logp_is_result else _argument(args, kwargs, "train_logp", 0)
            )
            data_index = 0 if train_logp_is_result else 1
            data = _argument(args, kwargs, "data", data_index)
            _record_actor_consistency_stats(self, train_logp, data)
        except Exception as error:
            _warn_once(
                f"Skipping rollout/train consistency metrics after {type(error).__name__}: {error}"
            )
        return result

    setattr(wrapper, _ORIGINAL_ATTR, original)
    return wrapper


def _wrap_log_r3_stats(original: Callable[..., Any]) -> Callable[..., Any]:
    return _wrap_actor_method(original, train_logp_is_result=False)


def _wrap_compute_logp(original: Callable[..., Any]) -> Callable[..., Any]:
    return _wrap_actor_method(original, train_logp_is_result=True)


def _patch_actor_module(actor_module: ModuleType) -> None:
    try:
        stats_module = importlib.import_module(_STATS_MODULE)
    except ImportError as error:
        _warn_once(
            "Importing areal.trainer.ppo.stats failed; skipping rollout/train "
            f"consistency stats: {error}"
        )
        return
    except Exception as error:
        _warn_once(
            "Importing areal.trainer.ppo.stats failed; skipping rollout/train "
            f"consistency stats: {type(error).__name__}: {error}"
        )
        return
    if hasattr(stats_module, "log_rollout_train_consistency_stats"):
        return

    actor_class = getattr(actor_module, "PPOActor", None)
    if actor_class is None:
        _warn_once(
            "areal.trainer.ppo.actor does not define PPOActor; skipping consistency stats fallback."
        )
        return

    log_r3 = getattr(actor_class, "_log_r3_rollout_train_logp_stats", None)
    if callable(log_r3):
        if getattr(log_r3, _ORIGINAL_ATTR, None) is not None:
            return
        actor_class._log_r3_rollout_train_logp_stats = _wrap_log_r3_stats(log_r3)
        return

    compute_logp = getattr(actor_class, "_compute_logp", None)
    if callable(compute_logp):
        if getattr(compute_logp, _ORIGINAL_ATTR, None) is not None:
            return
        actor_class._compute_logp = _wrap_compute_logp(compute_logp)
        return

    _warn_once(
        "PPOActor has neither _log_r3_rollout_train_logp_stats nor _compute_logp; "
        "skipping consistency stats fallback."
    )


class _ConsistencyStatsLoader:
    def __init__(self, loader: Any, callback: Callable[[ModuleType], None]) -> None:
        self._loader = loader
        self._callback = callback

    def create_module(self, spec: Any) -> Any:
        create = getattr(self._loader, "create_module", None)
        return create(spec) if callable(create) else None

    def exec_module(self, module: ModuleType) -> None:
        self._loader.exec_module(module)
        try:
            self._callback(module)
        except Exception as error:
            _warn_once(
                f"Post-import consistency stats patch failed: {type(error).__name__}: {error}"
            )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)


class _ConsistencyStatsPostImportFinder:
    _rl_kernel_consistency_stats_post_import = True

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname != _ACTOR_MODULE:
            return None
        try:
            spec = None
            for finder in tuple(sys.meta_path):
                if finder is self or getattr(finder, _FINDER_MARKER, False):
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if not callable(find_spec):
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None:
                    break
            if spec is None or spec.loader is None:
                return spec
            if not callable(getattr(spec.loader, "exec_module", None)):
                return spec
            spec.loader = _ConsistencyStatsLoader(spec.loader, _patch_actor_module)
            return spec
        except Exception as error:
            _warn_once(
                f"Consistency stats post-import finder failed: {type(error).__name__}: {error}"
            )
            return None


_FINDER = _ConsistencyStatsPostImportFinder()


def install_consistency_stats_fallback() -> None:
    """Install the post-import actor hook (idempotent per process)."""
    try:
        if not any(getattr(finder, _FINDER_MARKER, False) for finder in sys.meta_path):
            sys.meta_path.insert(0, _FINDER)
        actor_module = sys.modules.get(_ACTOR_MODULE)
        if actor_module is not None:
            _patch_actor_module(actor_module)
    except Exception as error:
        _warn_once(
            "Installing the AReaL consistency stats fallback failed: "
            f"{type(error).__name__}: {error}"
        )


__all__ = [
    "install_consistency_stats_fallback",
    "log_rollout_train_consistency_stats",
    "rollout_train_version_masks",
]
