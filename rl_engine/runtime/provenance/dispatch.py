# SPDX-License-Identifier: Apache-2.0
"""Read backend and fallback evidence from operator dispatch provenance."""

from collections.abc import Iterator, Mapping


def _backend_ids(value: object) -> Iterator[str]:
    if isinstance(value, Mapping):
        direct = value.get("actual_backend")
        if isinstance(direct, str) and direct.strip():
            yield direct.strip()
        else:
            for item in value.values():
                yield from _backend_ids(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _backend_ids(item)


def resolve_observed_backend(
    provenance: object, backend_id: str | None, framework: str | None, module: str
) -> str | None:
    """Resolve an unambiguous backend, excluding generated route labels."""
    route_labels = {f"{framework}.production.{module}", f"rlkernel.{module}.unidentified"}
    candidates = set(_backend_ids(provenance)) - route_labels
    if len(candidates) > 1:
        return None
    return next(iter(candidates), None if backend_id in route_labels else backend_id)


def _fallback_records(value: object) -> Iterator[Mapping[object, object]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).strip().lower() in {
                "fallback",
                "fallback_used",
                "split_kv_fallback",
                "used_fallback",
            } and item not in (False, None, "", 0):
                yield value
                break
        for item in value.values():
            if isinstance(item, (Mapping, list, tuple)):
                yield from _fallback_records(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _fallback_records(item)


def fallback_reasons(provenance: object) -> tuple[str | None, ...]:
    """Return deduplicated reasons, with None for an unexplained fallback."""
    observed = False
    reasons = set()
    for record in _fallback_records(provenance):
        observed = True
        reason = record.get("fallback_reason")
        if isinstance(reason, str) and reason.strip():
            reasons.add(reason)
    if reasons:
        return tuple(sorted(reasons))
    return (None,) if observed else ()
