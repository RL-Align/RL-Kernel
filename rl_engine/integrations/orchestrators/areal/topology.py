# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The parallelism both sides of one run have to agree on.

A strict run compares the training engine's log-probabilities with the rollout
engine's token by token.  That comparison is only meaningful if both sides reduce
in the same order.  The canonical-TP kernels exist for exactly this: a side of
physical TP2 can behave like a TP4 tree, and every strict site reads the one value
that says so -- ``RL_KERNEL_STRICT_CANONICAL_TP`` -- *defaulting to its own
physical TP* when the variable is unset.

Left at that default, a run with training TP4 and rollout TP2 passes every
per-site check, because each site only compares the value against its own TP, and
then produces different numbers with no error at all.  Nothing in the run notices,
and a mismatch count looks like a numerical problem instead of a configuration
one.  This module is where the run notices.

It reads the two topologies the AReaL configuration already declares, derives the
one canonical value both channels must carry, and refuses the pair when they
cannot share a tree.  Nothing here imports AReaL or Megatron: the configuration
is the source, and the decision is a pure function over it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from rl_engine.integrations.common.layout import CANONICAL_TP_ENV, CANONICAL_VOCAB_ENV

#: Dimensions AReaL's allocation grammar allows on a single allocation.
_DIMENSION = re.compile(r"([dptce])([1-9][0-9]*)")
_REFERENCE = re.compile(r"^\$\{([^}]+)\}$")


class ParallelismError(ValueError):
    """A run whose two sides cannot be compared bitwise as configured."""


@dataclass(frozen=True)
class Topology:
    """The parallelism one allocation declares, as AReaL spells it.

    Only ``tp`` enters the canonical decision today; the other dimensions are
    parsed so a string that says something unexpected is refused instead of
    silently reduced to its TP.
    """

    dp: int = 1
    pp: int = 1
    tp: int = 1
    cp: int = 1
    source: str = ""

    @property
    def world_size(self) -> int:
        return self.dp * self.pp * self.tp * self.cp

    def describe(self, role: str) -> str:
        return f"{role} (TP={self.tp}, from {self.source!r})"


def parse_backend(value: Any, *, role: str) -> Topology:
    """Read the topology out of one AReaL backend string.

    ``megatron:d4p1t1``, ``vllm[rollout]:d1p1t2`` and the bare ``t4`` form are
    accepted.  Anything else -- a colocated (``|``) or disaggregated (``+``)
    expression, a hybrid attention/FFN split, a reference that was not resolved,
    a dimension repeated or written with a zero -- is refused, because a guess
    here is what produces two different reduction trees.
    """
    text = str(value).strip()
    if not text:
        raise ParallelismError(f"{role}: backend is empty, so its TP cannot be read")
    if "|" in text or "+" in text:
        raise ParallelismError(
            f"{role}: backend {text!r} is a colocated or disaggregated expression. "
            "This adapter reads one allocation per side; a run whose sides are placed "
            "by one expression is issue #872 task 23"
        )
    if "${" in text or "$ref" in text:
        raise ParallelismError(
            f"{role}: backend {text!r} is a reference the launcher did not resolve, "
            "so its TP cannot be read"
        )
    _, separator, dimensions = text.partition(":")
    if not separator:
        dimensions = text
    if not dimensions:
        raise ParallelismError(f"{role}: backend {text!r} names no parallelism dimensions")
    if not _continuous_dims(dimensions):
        raise ParallelismError(
            f"{role}: backend {text!r} is not a plain dimension string "
            "(expected something like 'd1p1t4'); refusing to guess its TP"
        )
    values: dict[str, int] = {}
    for dimension, size in _DIMENSION.findall(dimensions):
        if dimension in values:
            raise ParallelismError(f"{role}: backend {text!r} repeats dimension {dimension!r}")
        values[dimension] = int(size)
    return Topology(
        dp=values.get("d", 1),
        pp=values.get("p", 1),
        tp=values.get("t", 1),
        cp=values.get("c", 1),
        source=text,
    )


def _continuous_dims(dimensions: str) -> bool:
    """Whether ``dimensions`` is one or more dimension tokens and nothing else."""
    index = 0
    while index < len(dimensions):
        match = _DIMENSION.match(dimensions, index)
        if match is None:
            return False
        index = match.end()
    return index == len(dimensions)


def resolve_reference(document: Mapping[str, Any], value: Any) -> Any:
    """Follow ``${a.b.c}`` references to the value they name in ``document``.

    AReaL resolves these references when it loads the file; the wrapper sees the
    raw document, where ``ref.backend: ${actor.backend}`` is still a string and
    one reference may name another.  A value that is not a reference comes back
    unchanged; a reference that leaves the document, or comes back to itself,
    is refused rather than guessed at.
    """
    _, resolved = resolve_reference_chain(document, value)
    return resolved


def resolve_reference_chain(
    document: Mapping[str, Any], value: Any, *, allow_unresolved: bool = False
) -> tuple[list[str], Any]:
    """Return the reference paths and their value, or the last unresolved reference."""
    chain: list[str] = []
    while isinstance(value, str):
        match = _REFERENCE.match(value.strip())
        if match is None:
            break
        path = match.group(1)
        if path in chain:
            if allow_unresolved:
                return chain, value
            trail = _describe_references([*chain, path])
            raise ParallelismError(f"reference {trail} is circular, so it names no value")
        chain.append(path)
        node: Any = document
        for part in path.replace("[", ".").replace("]", "").split("."):
            try:
                node = node[int(part)] if isinstance(node, list) else node[part]
            except (KeyError, IndexError, TypeError, ValueError):
                if allow_unresolved:
                    return chain, value
                trail = _describe_references(chain)
                raise ParallelismError(
                    f"reference {trail} does not resolve in this configuration"
                ) from None
        value = node
    return chain, value


def _describe_references(chain: Iterable[str]) -> str:
    return " -> ".join(f"${{{step}}}" for step in chain)


def resolve_scheduler_type(document: Mapping[str, Any]) -> str | None:
    """Resolve the scheduler discriminator without evaluating its other fields."""
    scheduler_type = select_leaf(document, "scheduler.type", throw_on_missing=False)
    return scheduler_type if isinstance(scheduler_type, str) else None


def select_leaf(
    document: Mapping[str, Any], path: str, *, default: Any = None, throw_on_missing: bool = True
) -> Any:
    try:
        root = document if isinstance(document, DictConfig) else OmegaConf.create(dict(document))
        return OmegaConf.select(root, path, default=default, throw_on_missing=throw_on_missing)
    except OmegaConfBaseException as error:
        raise ParallelismError(f"cannot resolve {path}: {error}") from error


def reference_enabled(document: Mapping[str, Any]) -> bool:
    kl_ctl = select_leaf(document, "actor.kl_ctl", default=0.1)
    if kl_ctl is None:
        return False
    try:
        weight = float(kl_ctl)
    except (TypeError, ValueError) as error:
        raise ParallelismError(f"actor.kl_ctl must be numeric, got {kl_ctl!r}") from error
    return weight > 0 and bool(select_leaf(document, "ref"))


def training_topologies(document: Mapping[str, Any], roles: Iterable[str]) -> list[Topology]:
    """The topology of every role this integration rewrites.

    ``actor`` is required: a strict run without a training allocation is a
    configuration error, not a run to guess about.  ``ref`` participates only when
    it declares its own backend; the examples share the actor's.
    """
    root = document if isinstance(document, DictConfig) else OmegaConf.create(dict(document))
    topologies: list[Topology] = []
    for role in roles:
        if role == "ref" and not reference_enabled(root):
            continue
        if role == "actor" and not isinstance(select_leaf(root, "actor"), Mapping):
            raise ParallelismError(
                "the configuration has no actor section, so the training TP cannot be read"
            )
        backend = select_leaf(root, f"{role}.backend")
        if backend is None:
            if role == "actor":
                raise ParallelismError(
                    "actor.backend is missing, so the training TP cannot be read; set it "
                    "(for example 'megatron:d1p1t1') or run with mode=observe"
                )
            continue
        topologies.append(parse_backend(backend, role=role))
    return topologies


def worker_counts(document: Mapping[str, Any], *, local: bool) -> dict[str, int]:
    training = training_topologies(document, ("actor",))
    count = training[0].world_size
    rollout_backend = select_leaf(document, "rollout.backend")
    if rollout_backend is None:
        raise ParallelismError("rollout.backend is required to determine worker counts")
    rollout = parse_backend(rollout_backend, role="rollout")
    if rollout.cp != 1:
        raise ParallelismError("rollout does not support context-parallel worker counts")

    if local and reference_enabled(document):
        ref = parse_backend(select_leaf(document, "ref.backend"), role="ref")
        prefix = "ref.scheduling_strategy"
        shared_ranks = (
            select_leaf(document, f"{prefix}.type") == "colocation"
            and select_leaf(document, f"{prefix}.target") == "actor"
            and select_leaf(document, f"{prefix}.fork", default=True) is False
        )
        if shared_ranks:
            if ref.world_size != count:
                raise ParallelismError("colocated actor and ref must have the same worker count")
        else:
            count += ref.world_size
    return {"training": count, "rollout": rollout.world_size}


def canonical_tp(
    training: Iterable[Topology],
    rollout: Topology,
    *,
    explicit: int | None = None,
) -> int:
    """One canonical TP for both sides, or a refusal explaining why there is none.

    ``explicit`` is the operator's own claim, from ``--canonical-tp`` or
    ``RL_KERNEL_STRICT_CANONICAL_TP``.  It is honoured when it is a common multiple
    of both physical TPs with power-of-two chunks, which is the shape the strict
    kernels can form.  Without it, the two sides must use the same TP: a
    heterogeneous run is only allowed once someone has said so out loud, because
    the kernels can express it but no run on this stack has qualified it.

    Context parallelism has no canonical form: no strict site reads a canonical
    CP, and AReaL's inference grammar cannot even express one.  So a differing CP
    is refused rather than reconciled -- the same silent divergence, one
    dimension over, with no knob that could make it comparable.
    """
    declared = list(training)
    train_tp = _single_training_tp(declared)
    _check_context_parallel(declared, rollout)
    rollout_tp = int(rollout.tp)
    if explicit is not None:
        return _check_canonical(int(explicit), train_tp=train_tp, rollout_tp=rollout_tp)
    if train_tp == rollout_tp:
        return train_tp
    raise ParallelismError(
        "strict mode needs one reduction tree, but this run declares two: "
        f"training TP={train_tp}, rollout TP={rollout_tp}. Each side would read "
        f"{CANONICAL_TP_ENV} with its own TP as the default, both would pass their own "
        "checks, and the log-probabilities would differ with no error. Heterogeneous "
        "parallelism is issue #872 task 23; until it is qualified, pass --canonical-tp "
        f"(or set {CANONICAL_TP_ENV}) explicitly to accept the layout, or run with mode=observe"
    )


def _check_context_parallel(declared: list[Topology], rollout: Topology) -> None:
    """Refuse a run whose sequence layout differs between the two sides."""
    observed = {topology.cp for topology in declared}
    if len(observed) > 1:
        described = ", ".join(f"CP={topology.cp} ({topology.source})" for topology in declared)
        raise ParallelismError(
            f"the training roles disagree on CP: {described}. One run cannot install two "
            "sequence layouts"
        )
    train_cp = observed.pop()
    rollout_cp = int(rollout.cp)
    if train_cp != rollout_cp:
        raise ParallelismError(
            "strict mode needs one sequence layout, but this run declares two: "
            f"training CP={train_cp}, rollout CP={rollout_cp} (AReaL's inference grammar "
            "has no context-parallel dimension, so a rollout side cannot declare one). "
            "No strict kernel reads a canonical CP, so this pair cannot be compared -- "
            "heterogeneous context parallelism is issue #872 task 23"
        )


def _single_training_tp(declared: list[Topology]) -> int:
    if not declared:
        raise ParallelismError(
            "no training role declares a backend, so the training TP cannot be read"
        )
    tps = {topology.tp for topology in declared}
    if len(tps) > 1:
        described = ", ".join(f"TP={topology.tp} ({topology.source})" for topology in declared)
        raise ParallelismError(
            f"the training roles disagree on TP: {described}. One run cannot install two "
            "training reduce trees"
        )
    return tps.pop()


def _check_canonical(value: int, *, train_tp: int, rollout_tp: int) -> int:
    if value < 1:
        raise ParallelismError(f"{CANONICAL_TP_ENV} must be positive, got {value}")
    for label, physical in (("training", train_tp), ("rollout", rollout_tp)):
        if value < physical or value % physical:
            raise ParallelismError(
                f"{CANONICAL_TP_ENV}={value} must be a positive multiple of {label} TP={physical}"
            )
        chunks = value // physical
        if chunks & (chunks - 1):
            raise ParallelismError(
                f"{CANONICAL_TP_ENV}={value} gives {label} TP={physical} {chunks} canonical "
                "chunks; the strict kernels pair them in a balanced binary tree, so the "
                "count must be a power of two"
            )
    return value


__all__ = [
    "CANONICAL_TP_ENV",
    "CANONICAL_VOCAB_ENV",
    "ParallelismError",
    "Topology",
    "canonical_tp",
    "parse_backend",
    "resolve_scheduler_type",
    "resolve_reference",
    "resolve_reference_chain",
    "training_topologies",
    "worker_counts",
]
