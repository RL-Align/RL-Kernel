# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""M0, the common contract of the DSv4.1 ROCm port: pins, layer roles and reduced-layer specs.

What this module pins:

* the official 1017 config (``OFFICIAL_CONFIG_SHA256``, model id, revision),
* the runtime stack measured on MI300X (``RUNTIME_PINS``) and a checker for it,
* the per-layer roles of the 40 backbone layers (``layer_roles``), following the CUDA release
  (``Dsv41Config.layer_role`` on ``main``: modes ``window`` / ``full`` / ``reindex`` / ``reuse``),
* the reduced-layer tiers 4+4 / 10+10 / 15+15 / 20+20 of the roadmap (original layer numbers
  are kept; training and inference use the same spec), with the four layer-reduction rules.

Every check fails closed: a violated contract raises ``ValueError`` (or returns a problem list
for ``check_runtime``, which the preflight script turns into a failure). Pure Python; no GPU.
The parser in ``config.py`` is reused, not modified.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import MODEL_ID, OFFICIAL_REVISION, DeepSeekV41Config

__all__ = [
    "MODEL_ID",
    "OFFICIAL_REVISION",
    "OFFICIAL_CONFIG_SHA256",
    "RUNTIME_PINS",
    "TIERS",
    "SPEC_SCHEMA",
    "LayerRoleRocm",
    "collect_runtime",
    "check_runtime",
    "check_config_bytes",
    "decoder_start",
    "layer_roles",
    "model_roles",
    "check_layer_ids",
    "reduced_spec",
    "load_reduced_spec",
]

OFFICIAL_CONFIG_SHA256 = "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"
SPEC_SCHEMA = "dsv41-rocm-reduced-v1"

_MI300X = "MI300X, examples/operators/dsv41_4l/results/mi300x_model_20261120/runtime.json"


def _pin(value: str, kind: str, source: str) -> dict[str, str]:
    return {"value": value, "kind": kind, "source": source}


RUNTIME_PINS: dict[str, dict[str, str]] = {
    "torch": _pin("2.13.0+rocm10.0.0", "exact", _MI300X),
    "hip": _pin("7.15.26333", "exact", _MI300X),
    "triton": _pin("3.8.0", "exact", _MI300X),
    "aiter": _pin("0.1.29", "exact", _MI300X),
    "rccl": _pin("2.30.4", "exact", _MI300X),
    "gcn_arch": _pin("gfx942", "exact", _MI300X + " (prefix before ':')"),
    "vllm": _pin("0.31", "min", "roadmap: vLLM ROCm >= 0.31"),
    "ck": _pin("", "unpinned", "composable-kernel: record at the first MI300X run"),
    "verl": _pin("", "unpinned", "RL-Align/verl fork commit: record at the first MI300X run"),
    "megatron": _pin("", "not-used", "the CUDA design replaces Megatron with the RL-Kernel engine"),
}


# ---------------------------------------------------------------------------- runtime


def _dist_version(*names: str) -> str | None:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except Exception:  # noqa: BLE001 - missing or broken metadata means "not installed"
            continue
    return None


def collect_runtime() -> dict[str, str | None]:
    """Versions of the actual stack, keyed like ``RUNTIME_PINS``. Never raises; missing -> None."""
    out: dict[str, str | None] = {
        "torch": None,
        "hip": None,
        "triton": None,
        "aiter": _dist_version("aiter", "amd-aiter"),
        "rccl": None,
        "gcn_arch": None,
        "vllm": _dist_version("vllm"),
        "ck": _dist_version("composable-kernel", "composable_kernel", "ck"),
        "verl": _dist_version("verl"),
        "megatron": _dist_version("megatron-core", "megatron_core"),
    }
    try:
        import torch

        out["torch"] = str(torch.__version__)
        hip = getattr(torch.version, "hip", None)
        out["hip"] = str(hip) if hip else None
        if hip:
            try:
                out["rccl"] = ".".join(str(p) for p in torch.cuda.nccl.version())
            except Exception:  # noqa: BLE001
                pass
        try:
            if torch.cuda.is_available():
                arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
                out["gcn_arch"] = str(arch) if arch else None
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass
    try:
        import triton

        out["triton"] = str(triton.__version__)
    except Exception:  # noqa: BLE001
        pass
    return out


def _int_tuple(text: str) -> tuple[int, ...]:
    parts = []
    for piece in text.split("+")[0].split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _below(actual: str, minimum: str) -> bool:
    """``actual < minimum``, numerically (``packaging`` if available, else int tuples)."""
    try:
        from packaging.version import Version

        return Version(actual) < Version(minimum)
    except Exception:  # noqa: BLE001 - packaging missing or version unparsable
        a, m = _int_tuple(actual), _int_tuple(minimum)
        n = max(len(a), len(m))
        return a + (0,) * (n - len(a)) < m + (0,) * (n - len(m))


def check_runtime(
    actual: dict[str, str | None],
    pins: dict[str, dict[str, str]] = RUNTIME_PINS,
    *,
    require_all: bool = False,
) -> list[str]:
    """Problems of ``actual`` against ``pins``; an empty list means the stack matches."""
    problems: list[str] = []
    for name, pin in pins.items():
        kind, want = pin["kind"], pin["value"]
        have = actual.get(name)
        if kind == "not-used":
            continue
        if kind == "unpinned":
            if require_all:
                problems.append(f"{name}: no pin recorded (--require-all-pins); have {have!r}")
            continue
        if kind not in ("exact", "min"):
            problems.append(f"{name}: unknown pin kind {kind!r}")
            continue
        if have is None:
            problems.append(f"{name}: missing (want {'>= ' if kind == 'min' else ''}{want})")
            continue
        if kind == "exact":
            if name == "gcn_arch":
                have = have.split(":")[0]
            if have != want:
                problems.append(f"{name}: have {have}, want exactly {want}")
        elif _below(have, want):
            problems.append(f"{name}: have {have}, want >= {want}")
    return problems


def check_config_bytes(data: bytes) -> None:
    """Raise unless ``data`` is the official 1017 ``config.json`` (LF bytes, no normalization)."""
    digest = hashlib.sha256(data).hexdigest()
    if digest != OFFICIAL_CONFIG_SHA256:
        raise ValueError(
            f"config.json sha256 {digest} != official {OFFICIAL_CONFIG_SHA256} "
            f"({MODEL_ID} @ {OFFICIAL_REVISION})"
        )


# ---------------------------------------------------------------------------- layer roles

WINDOW, FULL, REINDEX, REUSE = "window", "full", "reindex", "reuse"


@dataclass(frozen=True)
class LayerRoleRocm:
    """What one backbone layer owns and reads (mirrors ``LayerRole`` on main)."""

    layer: int
    part: str  # "encoder" (below decoder_start) or "decoder"
    ratio: int  # 0 window only, 1 or 2 compressed
    mode: str  # window / full (KV + index source) / reindex (index source) / reuse
    kv_source: int | None
    index_source: int | None
    candidate_source: bool  # publishes candidate blocks
    uses_candidates: bool  # an index source after the candidate source
    engram: int | None  # index into engram_layer_ids
    routing: str  # "hash" if layer < num_hash_layers else "scored"
    dspark_tap: bool


def _as_config(config: Any) -> DeepSeekV41Config:
    if isinstance(config, DeepSeekV41Config):
        return config
    if isinstance(config, dict):
        return DeepSeekV41Config(config)
    if isinstance(config, (str, Path)):
        return DeepSeekV41Config.from_json(config)
    raise TypeError(f"expected DeepSeekV41Config, dict or path, got {type(config).__name__}")


def decoder_start(config: Any) -> int:
    """KV source of the last backbone layer: layers below it are the encoder."""
    cfg = _as_config(config)
    last = cfg.text["num_hidden_layers"] - 1
    start = cfg.layer_plan(last).kv_source_layer_id
    if start is None:
        raise ValueError("the last backbone layer has no KV source; cannot split encoder/decoder")
    return start


def layer_roles(config: Any) -> tuple[LayerRoleRocm, ...]:
    """Roles of the backbone layers, in order."""
    cfg = _as_config(config)
    t = cfg.text
    n = t["num_hidden_layers"]
    start = decoder_start(cfg)
    kv_ids, index_ids = t["kv_source_layer_ids"], t["index_source_layer_ids"]
    engram_ids, taps = t["engram_layer_ids"], set(t.get("dspark_target_layer_ids", ()))
    c = t["candidate_source_layer_id"]
    candidates_on = c >= 0 and t["candidate_topk_blocks"] > 0
    num_hash = t.get("num_hash_layers", 0)  # absent in the 1017 config: no hash layers
    roles = []
    for layer in range(n):
        ratio = t["compress_ratios"][layer]
        engram = engram_ids.index(layer) if layer in engram_ids else None
        if ratio == 0:
            mode, kv, idx, is_cand, uses = WINDOW, None, None, False, False
        else:
            is_kv, is_index = layer in kv_ids, layer in index_ids
            mode = FULL if is_kv else REINDEX if is_index else REUSE
            kv = max((i for i in kv_ids if i <= layer), default=None)
            idx = max((i for i in index_ids if i <= layer), default=None)
            is_cand = candidates_on and layer == c
            uses = candidates_on and is_index and 0 <= c < layer
        roles.append(
            LayerRoleRocm(
                layer=layer,
                part="encoder" if layer < start else "decoder",
                ratio=ratio,
                mode=mode,
                kv_source=kv,
                index_source=idx,
                candidate_source=is_cand,
                uses_candidates=uses,
                engram=engram,
                routing="hash" if layer < num_hash else "scored",
                dspark_tap=layer in taps,
            )
        )
    return tuple(roles)


def model_roles(config: Any) -> dict[str, Any]:
    """Model-level contract: image token, multimodal opt-in, DSpark and next-n layers."""
    cfg = _as_config(config)
    image = cfg.to_dict().get("image_token_id")
    if type(image) is not int:
        raise ValueError("config has no integer image_token_id")
    t = cfg.text
    return {
        "image_token_id": image,
        # Roadmap M5: multimodal is supported but off by default. Opt in with
        # ``DeepSeekV41TextModel(vision=True)`` plus a ``Dsv41VisionTower``; image tokens route
        # with ``gate.bias_vl`` and take no Engram.
        "multimodal": "opt-in",
        "vision_default": False,
        "image_routing_bias": "bias_vl",
        "image_engram": False,
        "dspark_supported": False,  # CUDA D9
        "dspark_target_layer_ids": list(t.get("dspark_target_layer_ids", [])),
        "num_nextn_predict_layers": t["num_nextn_predict_layers"],
    }


# ---------------------------------------------------------------------------- reduced tiers

TIERS: dict[str, int] = {"4+4": 4, "10+10": 10, "15+15": 15, "20+20": 20}


def _rule1(cfg: DeepSeekV41Config, roles, layer_ids: tuple[int, ...]) -> None:
    """Rule 1: every kept layer's kv / index / candidate source is kept."""
    kept = set(layer_ids)
    candidate = cfg.text["candidate_source_layer_id"]
    for layer in layer_ids:
        r = roles[layer]
        needed = [("kv source", r.kv_source), ("index source", r.index_source)]
        if r.uses_candidates:
            needed.append(("candidate source", candidate))
        for what, src in needed:
            if src is not None and src not in kept:
                raise ValueError(f"rule 1: layer {layer} needs {what} {src}, which is not kept")
    cfg.plan_layers(layer_ids)  # the parser's own check; raises on a missing source


def _rule2_ok(roles, decoder_ids) -> bool:
    return any(roles[i].uses_candidates for i in decoder_ids) and any(
        roles[i].mode == REUSE for i in decoder_ids
    )


def _rule2_error(decoder_ids) -> ValueError:
    return ValueError(
        f"rule 2: kept decoder layers {list(decoder_ids)} need an index source that uses "
        "candidates and a reuse layer"
    )


def _rule3(roles, layer_ids, start: int, candidate: int) -> None:
    """Rule 3: PP2 stages are (encoder, decoder); sources lie in the layer's own stage."""
    for layer in layer_ids:
        r = roles[layer]
        srcs = [("kv source", r.kv_source), ("index source", r.index_source)]
        if r.uses_candidates:
            srcs.append(("candidate source", candidate))
        for what, src in srcs:
            if src is not None and (src < start) != (layer < start):
                raise ValueError(
                    f"rule 3: layer {layer} ({r.part}) has {what} {src} in the other PP2 stage"
                )


def check_layer_ids(config: Any, layer_ids) -> tuple[int, ...]:
    """Rules 1-3 on an arbitrary selection, without substitution (for debugging selections).

    Rule 2 is applied when the selection has decoder layers.
    """
    cfg = _as_config(config)
    ids = tuple(layer_ids)
    roles = layer_roles(cfg)
    start = decoder_start(cfg)
    if not ids or any(type(i) is not int for i in ids) or list(ids) != sorted(set(ids)):
        raise ValueError("select nonempty unique ascending original layer IDs")
    if ids[0] < 0 or ids[-1] >= len(roles):
        raise ValueError(f"layer IDs must be backbone layers 0..{len(roles) - 1}")
    _rule1(cfg, roles, ids)
    decoder_ids = [i for i in ids if i >= start]
    if decoder_ids and not _rule2_ok(roles, decoder_ids):
        raise _rule2_error(decoder_ids)
    _rule3(roles, ids, start, cfg.text["candidate_source_layer_id"])
    return ids


def _fingerprint(spec: dict[str, Any]) -> str:
    body = {k: v for k, v in spec.items() if k != "fingerprint"}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def reduced_spec(config: Any, tier: str, *, dspark: bool = False) -> dict[str, Any]:
    """The JSON-serialisable layer-reduction spec of ``tier`` (see the module docstring)."""
    cfg = _as_config(config)
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {sorted(TIERS)}")
    if dspark and tier != "20+20":
        raise ValueError(f"rule 4: DSpark taps (layers 37-39) only exist in 20+20, not {tier}")
    if dspark:
        raise ValueError("DSpark is unsupported (CUDA D9)")
    roles = layer_roles(cfg)
    start = decoder_start(cfg)
    n = TIERS[tier]
    if n > start or start + n > len(roles):
        raise ValueError(f"tier {tier} does not fit the backbone")
    encoder = list(range(0, n))
    decoder = list(range(start, start + n))
    substitutions: list[dict[str, int]] = []
    if not _rule2_ok(roles, decoder):
        pick = next(
            (
                i
                for i in cfg.text["index_source_layer_ids"]
                if i > start and roles[i].uses_candidates and i not in decoder
            ),
            None,
        )
        if pick is None:
            raise _rule2_error(decoder)
        substitutions.append({"replaced": decoder[-1], "with": pick, "rule": 2})
        decoder = decoder[:-1] + [pick]
        if not _rule2_ok(roles, decoder):
            raise _rule2_error(decoder)
    layer_ids = tuple(encoder + decoder)
    _rule1(cfg, roles, layer_ids)
    _rule3(roles, layer_ids, start, cfg.text["candidate_source_layer_id"])
    spec: dict[str, Any] = {
        "schema": SPEC_SCHEMA,
        "model_id": MODEL_ID,
        "revision": OFFICIAL_REVISION,
        "config_sha256": OFFICIAL_CONFIG_SHA256,
        "tier": tier,
        "layer_ids": list(layer_ids),
        "encoder_layer_ids": encoder,
        "decoder_layer_ids": decoder,
        "pp2_stages": [encoder, decoder],
        "substitutions": substitutions,
        "dspark": False,
        "roles": [asdict(roles[i]) for i in layer_ids],
    }
    spec["fingerprint"] = _fingerprint(spec)
    return spec


def load_reduced_spec(
    spec: dict[str, Any] | str | Path, config: Any, *, config_bytes: bytes | None = None
) -> dict[str, Any]:
    """Validate a stored spec against ``config``; fail closed on any mismatch or tampering."""
    if isinstance(spec, (str, Path)):
        spec = json.loads(Path(spec).read_text())
    if not isinstance(spec, dict):
        raise ValueError("reduced spec must be a JSON object")
    if spec.get("schema") != SPEC_SCHEMA:
        raise ValueError(f"unsupported spec schema {spec.get('schema')!r}")
    if spec.get("model_id") != MODEL_ID:
        raise ValueError(f"spec model_id {spec.get('model_id')!r} != {MODEL_ID}")
    if spec.get("revision") != OFFICIAL_REVISION:
        raise ValueError(f"spec revision {spec.get('revision')!r} != {OFFICIAL_REVISION}")
    if spec.get("fingerprint") != _fingerprint(spec):
        raise ValueError("spec fingerprint mismatch: the spec was modified")
    if config_bytes is not None:
        digest = hashlib.sha256(config_bytes).hexdigest()
        if spec.get("config_sha256") != digest:
            raise ValueError(f"spec config_sha256 {spec.get('config_sha256')} != config {digest}")
    try:
        expected = reduced_spec(config, spec["tier"], dspark=spec["dspark"])
    except KeyError as exc:
        raise ValueError(f"spec is missing {exc}") from exc
    if expected != spec:
        raise ValueError("spec does not match the layer plan recomputed from the config")
    return spec
