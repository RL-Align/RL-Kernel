# SPDX-License-Identifier: Apache-2.0
"""Read backend and fallback evidence from operator dispatch provenance."""

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any, TypeVar

_FALLBACK_KEYS = {"fallback", "fallback_used", "split_kv_fallback", "used_fallback"}
_Answer = TypeVar("_Answer")


class SettledProvenance(dict[str, Any]):
    """Provenance that no one changes after it is published.

    An operator that runs once per layer returns the same object while its evidence stays the
    same, so every question about the nested record is answered once instead of once per layer.
    """

    __slots__ = ("_answers",)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._answers: dict[tuple[Any, ...], Any] = {}

    def answer(self, question: Callable[..., _Answer], *args: Any) -> _Answer:
        key = (question, *args)
        if key not in self._answers:
            self._answers[key] = question(self, *args)
        return self._answers[key]


def read_evidence(question: Callable[..., _Answer], provenance: object, *args: Any) -> _Answer:
    """Ask ``question(provenance, *args)``, reusing the answer of settled provenance."""
    if isinstance(provenance, SettledProvenance):
        return provenance.answer(question, *args)
    return question(provenance, *args)


def _provenance_records(value: object) -> Iterator[Mapping[object, object]]:
    children: Iterable[object]
    if isinstance(value, Mapping):
        yield value
        children = value.values()
    elif isinstance(value, (list, tuple)):
        children = value
    else:
        return
    for child in children:
        if isinstance(child, (Mapping, list, tuple)):
            yield from _provenance_records(child)


def resolve_backend_evidence(
    provenance: object, backend_id: str | None, framework: str | None, module: str
) -> tuple[str | None, bool]:
    """Return the observed backend and whether the provenance conflicts."""
    ignored = {"", f"{framework}.production.{module}", f"rlkernel.{module}.unidentified"}
    candidates = set()
    for record in _provenance_records(provenance):
        backend = record.get("actual_backend")
        if isinstance(backend, str):
            candidates.add(backend.strip())
    candidates -= ignored
    if not candidates:
        return (None if backend_id in ignored else backend_id), False
    if len(candidates) > 1:
        return None, True
    return candidates.pop(), False


def resolve_observed_phase(target: str | None, *records: object) -> str | None:
    """Use the same phase labels for live executions and legacy readbacks."""
    if target == "training":
        return "train"
    for record in records:
        if not isinstance(record, Mapping):
            continue
        phase = record.get("phase") or record.get("attention_mode")
        if phase in ("train", "prefill", "decode"):
            return phase
    return None


def fallback_reasons(provenance: object) -> tuple[str | None, ...]:
    """Return deduplicated reasons, with None for an unexplained fallback."""
    observed = False
    reasons = set()
    for record in _provenance_records(provenance):
        if not any(
            str(key).strip().lower() in _FALLBACK_KEYS and value not in (False, None, "", 0)
            for key, value in record.items()
        ):
            continue
        observed = True
        reason = record.get("fallback_reason")
        if isinstance(reason, str) and reason.strip():
            reasons.add(reason)
    if reasons:
        return tuple(sorted(reasons))
    return (None,) if observed else ()
