# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Vidu S3 architecture fingerprint (RFC #1015 row 03, ``vidu_arch_fingerprint``).

Machine-checks a released checkpoint directory against the presets in
:mod:`rl_engine.models.vidu_s3.config` before any strict operator trusts it. Six
checkpoints are covered: the four BF16 backbones (``avatar-pro``,
``avatar-mini``, ``editing-pro``, ``editing-mini``) and the two int8 refiners
(``refiner-avatar``, ``refiner-editing``). For each one the check compares

* ``config.json`` with the expected dictionary, key for key (an extra, missing
  or different field is a mismatch; nothing is ignored);
* the safetensors index key set with the key set derived from the preset: the
  stream set (``x``/``a``/``c``), dense block 0 versus MoE blocks 1..28 of the
  Pro backbones, the FFN sizes, the dropped last-block conditioning keys, and
  the absence of the dropped ``final_layer.a_*`` keys;
* the tensor count and ``total_size`` against ``export_manifest.json``;
* for every shard present on disk, the dtype and shape of each tensor, read
  from the safetensors header only (stored TP4 shapes must unshard to the
  logical shape).

Only names, shapes and dtypes are read; no tensor data is touched, and nothing
here stores weights or weight-derived values. A variant that does not match
raises :class:`FingerprintMismatch` listing every violation (fail closed).
"""

from __future__ import annotations

import json
import pathlib
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

from rl_engine.models.vidu_s3.config import ViduS3Config, preset
from rl_engine.models.vidu_s3.loader import _partition_axis

BACKBONES = ("avatar-pro", "avatar-mini", "editing-pro", "editing-mini")
REFINERS = ("refiner-avatar", "refiner-editing")
ALL_CHECKPOINTS = BACKBONES + REFINERS

DROPPED_FINAL_KEYS = (
    "final_layer.a_adaln_modulation.1.bias",
    "final_layer.a_adaln_modulation.1.weight",
    "final_layer.a_linear.bias",
    "final_layer.a_linear.weight",
)
TP = 4  # released Pro tensors are stored pre-sharded for TP4
_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "I8": torch.int8, "F16": torch.float16}
Spec = tuple[tuple[int, ...] | None, torch.dtype | None]  # (logical shape, dtype); None = unchecked


class FingerprintMismatch(ValueError):
    """The checkpoint is not the architecture the preset describes."""

    def __init__(self, name: str, violations: list[str]):
        self.name, self.violations = name, violations
        head = "; ".join(violations[:6])
        more = f" (+{len(violations) - 6} more)" if len(violations) > 6 else ""
        super().__init__(f"{name}: {len(violations)} violation(s): {head}{more}")


# ----------------------------------------------------------------------------- expected
def _variant_of(name: str) -> str:
    if name not in BACKBONES:
        raise KeyError(f"{name!r} is not a backbone; expected one of {BACKBONES}")
    return name


def expected_config(name: str) -> dict[str, Any]:
    """The exact ``config.json`` of a released checkpoint, derived from the preset."""
    if name in REFINERS:
        task = name.split("-", 1)[1]
        cfg: dict[str, Any] = dict(
            hidden_size=4096,
            video_channels=48,
            num_attention_heads=32,
            num_layers=24,
            ffn_hidden_size=10880,
            gemm_backend="int8",
            task=task,
            upscaler_channels=256,
            upscaler_blocks=4,
        )
        if task == "avatar":
            cfg.update(dac_channels=64, rope_interpolate_factor=25 / 3)
        return cfg
    p = preset(_variant_of(name))  # type: ignore[arg-type]
    out: dict[str, Any] = dict(
        hidden_size=p.hidden_size,
        video_channels=p.video_channels,
        num_attention_heads=p.num_attention_heads,
        num_layers=p.num_layers,
        ffn_hidden_size=p.ffn_hidden_size,
        gemm_backend="bf16",
        task=name.split("-", 1)[0],
        text_dim=p.text_dim,
        caption_length=p.caption_length,
    )
    if p.is_avatar:
        out.update(
            dac_channels=p.dac_channels,
            rope_interpolate_factor=p.rope_interpolate_factor,
            speech_channels=p.speech_channels,
            reference_embeddings=p.reference_embeddings,
        )
    if p.is_moe:
        out.update(
            num_experts=p.num_experts,
            expert_hidden_size=p.expert_hidden_size,
            top_k=p.top_k,
            condition_ffn_hidden_size=p.condition_ffn_hidden_size,
        )
    return out


def editing_block_specs(cfg: ViduS3Config, layer: int) -> dict[str, Spec]:
    """Checkpoint key -> (shape, dtype) of one Editing block (``x`` and ``c`` streams)."""
    hd, d, bf = cfg.hidden_size, cfg.head_dim, torch.bfloat16
    last = layer == cfg.num_layers - 1
    p = "self_attention."
    s: dict[str, Spec] = {}
    streams = ("x",) if last else ("x", "c")
    for stream in ("x", "c"):
        s[f"{p}{stream}_qkv.weight"] = ((3 * hd, hd), bf)
        s[f"{stream}_adamod.modulate_proj.weight"] = ((4 * hd, hd), bf)
        s[f"{stream}_adamod.modulate_proj.bias"] = ((4 * hd,), bf)
    s[f"{p}x_proj.weight"] = ((hd, hd), bf)
    if not last:
        s[f"{p}c_proj.weight"] = ((hd, hd), bf)
    for n in ("q", "k", "c_q", "c_k"):
        s[f"{p}{n}_layernorm.weight"] = ((d,), bf)
    if cfg.is_pro:
        if cfg.is_moe_layer(layer):
            e, eh = cfg.num_experts, cfg.expert_hidden_size
            s["x_mlp.router.proj.weight"] = ((hd, hd), bf)
            s["x_mlp.router.gate.weight"] = ((e, hd), bf)
            s["x_mlp.router.expert_bias"] = ((e,), torch.float32)
            s["x_mlp.experts.linear_fc1.weight"] = ((e, hd, eh), bf)
            s["x_mlp.experts.linear_fc2.weight"] = ((e, eh, hd), bf)
        else:
            s["x_mlp.linear_fc1.weight"] = ((cfg.ffn_hidden_size, hd), bf)
            s["x_mlp.linear_fc2.weight"] = ((hd, cfg.ffn_hidden_size), bf)
        if "c" in streams:
            cf = cfg.condition_ffn_hidden_size
            s["c_mlp.linear_fc1.weight"] = ((cf, hd), bf)
            s["c_mlp.linear_fc2.weight"] = ((hd, cf), bf)
    else:
        f = cfg.ffn_hidden_size
        for stream in streams:
            s[f"{stream}_mlp.linear_fc1.weight"] = ((2 * f, hd), bf)
            s[f"{stream}_mlp.linear_fc2.weight"] = ((hd, f), bf)
    return s


def _global_specs(cfg: ViduS3Config) -> dict[str, Spec]:
    h, c, bf = cfg.hidden_size, cfg.video_channels, torch.bfloat16
    s: dict[str, Spec] = {
        "patch_embed.0.weight": ((h, c), bf),
        "patch_embed.0.bias": ((h,), bf),
        "patch_embed.1.weight": ((h,), bf),
        "final_layer.linear.weight": ((c, h), bf),
        "final_layer.linear.bias": ((c,), bf),
        "final_layer.adaln_modulation.1.weight": ((h, h), bf),
        "final_layer.adaln_modulation.1.bias": ((h,), bf),
        "timestep_embed.linear1.weight": ((h, 256), bf),
        "timestep_embed.linear1.bias": ((h,), bf),
        "timestep_embed.linear2.weight": ((h, h), bf),
        "timestep_embed.linear2.bias": ((h,), bf),
        # the learned caption-null embedding is kept in fp32 on the Pro backbones
        "c_embed.y_embedding": (
            (cfg.caption_length, cfg.text_dim),
            torch.float32 if cfg.is_pro else bf,
        ),
        "c_embed.y_proj.weight": ((h, cfg.text_dim), bf),
        "c_embed.y_proj.bias": ((h,), bf),
    }
    if cfg.is_avatar:
        s["a_embed.0.weight"] = ((h, cfg.speech_channels + cfg.dac_channels), bf)
        s["a_embed.0.bias"] = ((h,), bf)
        s["a_embed.1.weight"] = ((h,), bf)
    return s


def _refiner_specs(task: str) -> dict[str, Spec]:
    """Refiner key set (int8 weights carry a ``_scale``); shapes are not pinned."""
    avatar = task == "avatar"
    s: dict[str, Spec] = {}
    none: Spec = (None, None)
    for name in (
        "patch_embed.0.weight",
        "patch_embed.0.bias",
        "patch_embed.1.weight",
        "final_layer.linear.weight",
        "final_layer.linear.bias",
        "final_layer.adaln_modulation.1.weight",
        "final_layer.adaln_modulation.1.bias",
        "timestep_embed.linear1.weight",
        "timestep_embed.linear1.bias",
        "timestep_embed.linear2.weight",
        "timestep_embed.linear2.bias",
        "upscaler.initial_conv.weight",
        "upscaler.initial_conv.bias",
        "upscaler.initial_norm.weight",
        "upscaler.initial_norm.bias",
        "upscaler.upsampler.conv.weight",
        "upscaler.upsampler.conv.bias",
        "upscaler.final_conv.weight",
        "upscaler.final_conv.bias",
    ):
        s[name] = none
    if avatar:
        for name in ("a_embed.0.weight", "a_embed.0.bias", "a_embed.1.weight"):
            s[name] = none
    for group in ("res_blocks", "post_upsample_res_blocks"):
        for i in range(4):
            for part in ("conv1", "conv2", "norm1", "norm2"):
                for leaf in ("weight", "bias"):
                    s[f"upscaler.{group}.{i}.{part}.{leaf}"] = none
    streams = ("x", "a") if avatar else ("x",)
    for layer in range(24):
        p = f"vidu_blocks.{layer}."
        for stream in streams:
            s[p + f"{stream}_adamod.modulate_proj.weight"] = none
            s[p + f"{stream}_adamod.modulate_proj.bias"] = none
            s[p + f"self_attention.{stream}_qkv.weight"] = none
            s[p + f"self_attention.{stream}_qkv.weight_scale"] = none
            s[p + f"self_attention.{stream}_proj.weight"] = none
            s[p + f"self_attention.{stream}_proj.weight_scale"] = none
            for fc in ("linear_fc1", "linear_fc2"):
                s[p + f"{stream}_mlp.{fc}.weight"] = none
                s[p + f"{stream}_mlp.{fc}.weight_scale"] = none
        s[p + "self_attention.q_layernorm.weight"] = none
        s[p + "self_attention.k_layernorm.weight"] = none
        if avatar:
            s[p + "self_attention.a_q_layernorm.weight"] = none
            s[p + "self_attention.a_k_layernorm.weight"] = none
    return s


def expected_keys(name: str) -> dict[str, Spec]:
    """Full checkpoint key -> (logical shape, dtype) for ``name``."""
    if name in REFINERS:
        return _refiner_specs(name.split("-", 1)[1])
    from rl_engine.reference.vidu_s3.block import block_weight_shapes

    cfg = preset(_variant_of(name))  # type: ignore[arg-type]
    out: dict[str, Spec] = dict(_global_specs(cfg))
    for layer in range(cfg.num_layers):
        blk = block_weight_shapes(cfg, layer) if cfg.is_avatar else editing_block_specs(cfg, layer)
        out.update({f"vidu_blocks.{layer}.{k}": v for k, v in blk.items()})
    return out


def expected_moe_layers(name: str) -> list[int]:
    p = preset(_variant_of(name))  # type: ignore[arg-type]
    return [i for i in range(p.num_layers) if p.is_moe_layer(i)]


# ----------------------------------------------------------------------------- reading
def checkpoint_dir(root: str | pathlib.Path, name: str) -> pathlib.Path:
    """Directory holding ``config.json`` and the index for ``name`` under a snapshot root."""
    r = pathlib.Path(root)
    if name in REFINERS:
        return r / "refiner" / name.split("-", 1)[1] / "quantized"
    return r / name / "backbone" / "bf16"


def read_header(path: pathlib.Path) -> dict[str, Any]:
    """The JSON header of one safetensors file (no tensor data is read)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n > 1 << 30:
            raise ValueError(f"{path.name}: implausible safetensors header length {n}")
        return json.loads(f.read(n))


def _stored_matches(name: str, stored: tuple[int, ...], logical: tuple[int, ...]) -> bool:
    if stored == logical:
        return True
    axis = _partition_axis(name)
    if axis is None or len(stored) != len(logical) + 1 or stored[0] != TP:
        return False
    rest = list(stored[1:])
    rest[axis] *= stored[0]
    return tuple(rest) == logical


@dataclass
class FingerprintReport:
    name: str
    config: dict[str, Any]
    tensors: int
    total_size: int
    layers: int
    moe_layers: list[int]
    shards_total: int
    shards_checked: int
    tensors_shape_checked: int
    violations: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "ok": self.ok,
            "tensors": self.tensors,
            "total_size": self.total_size,
            "layers": self.layers,
            "moe_layers": self.moe_layers,
            "shards_total": self.shards_total,
            "shards_checked": self.shards_checked,
            "tensors_shape_checked": self.tensors_shape_checked,
            "violations": self.violations,
        }


def check_checkpoint(
    root: str | pathlib.Path,
    name: str,
    *,
    check_headers: bool = True,
    require_all_shards: bool = False,
    strict: bool = True,
) -> FingerprintReport:
    """Fingerprint ``name`` under ``root``; raises :class:`FingerprintMismatch` if ``strict``."""
    if name not in ALL_CHECKPOINTS:
        raise KeyError(f"unknown checkpoint {name!r}; expected one of {ALL_CHECKPOINTS}")
    d = checkpoint_dir(root, name)
    bad: list[str] = []

    # 1. config.json, key for key
    cfg_raw = json.loads((d / "config.json").read_text(encoding="utf-8"))
    want_cfg = expected_config(name)
    for k in sorted(set(cfg_raw) | set(want_cfg)):
        if k not in cfg_raw:
            bad.append(f"config: missing {k}")
        elif k not in want_cfg:
            bad.append(f"config: unexpected {k}={cfg_raw[k]!r}")
        elif cfg_raw[k] != want_cfg[k]:
            bad.append(f"config: {k}={cfg_raw[k]!r}, expected {want_cfg[k]!r}")

    # 2. index key set
    index = json.loads((d / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weight_map: dict[str, str] = index["weight_map"]
    want = expected_keys(name)
    missing, extra = sorted(set(want) - set(weight_map)), sorted(set(weight_map) - set(want))
    if missing:
        bad.append(f"keys: {len(missing)} missing, e.g. {missing[:3]}")
    if extra:
        bad.append(f"keys: {len(extra)} unexpected, e.g. {extra[:3]}")
    dropped = [k for k in DROPPED_FINAL_KEYS if k in weight_map]
    if dropped:
        bad.append(f"keys: dropped final_layer.a_* keys present: {dropped}")
    layers = {
        int(k.split(".")[1])
        for k in weight_map
        if k.startswith("vidu_blocks.") and k.count(".") > 2
    }
    n_layers = want_cfg["num_layers"]
    if layers != set(range(n_layers)):
        bad.append(f"layers: found {len(layers)} blocks, expected 0..{n_layers - 1}")
    moe = sorted(
        i for i in layers if f"vidu_blocks.{i}.x_mlp.experts.linear_fc1.weight" in weight_map
    )
    if name in REFINERS:
        want_moe: list[int] = []
    else:
        want_moe = expected_moe_layers(name)
    if moe != want_moe:
        bad.append(
            f"moe: MoE blocks {moe[:3]}..({len(moe)}), expected {want_moe[:3]}..({len(want_moe)})"
        )

    # 3. tensor count / bytes vs export manifest
    total = index.get("metadata", {}).get("total_size", -1)
    manifest_path = d / "export_manifest.json"
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        if man.get("tensors") != len(weight_map):
            bad.append(f"manifest: tensors {man.get('tensors')} != index {len(weight_map)}")
        mbytes = man.get("tensor_bytes")
        if mbytes != total:
            bad.append(f"manifest: tensor_bytes {mbytes} != index total_size {total}")
        for key, val in (("task", want_cfg["task"]), ("gemm_backend", want_cfg["gemm_backend"])):
            if key in man and man[key] != val:
                bad.append(f"manifest: {key}={man[key]!r}, expected {val!r}")
        if name in BACKBONES:
            kind = "pro" if name.endswith("pro") else "mini"
            if man.get("kind") != kind:
                bad.append(f"manifest: kind={man.get('kind')!r}, expected {kind!r}")
            md = sorted(man.get("dropped_source_keys") or [])
            want_dropped = sorted(DROPPED_FINAL_KEYS) if name.startswith("avatar") else []
            if md != want_dropped:
                bad.append(f"manifest: dropped_source_keys {md}, expected {want_dropped}")
    elif strict and check_headers:
        bad.append("manifest: export_manifest.json missing")

    # 4. headers of the shards present
    shards = sorted(set(weight_map.values()))
    checked_shards = checked_tensors = 0
    header_bytes = 0
    if check_headers:
        for shard in shards:
            path = d / shard
            if not path.exists():
                if require_all_shards:
                    bad.append(f"shard: {shard} missing")
                continue
            hdr = read_header(path)
            checked_shards += 1
            for key, meta in hdr.items():
                if key == "__metadata__":
                    continue
                if weight_map.get(key) != shard:
                    bad.append(f"shard: {key} in {shard} but index says {weight_map.get(key)}")
                    continue
                spec = want.get(key)
                if spec is None:
                    continue
                shape, dtype = spec
                got_dtype = _DTYPES.get(meta["dtype"])
                if dtype is not None and got_dtype != dtype:
                    bad.append(f"dtype: {key} is {meta['dtype']}, expected {dtype}")
                if shape is not None:
                    if not _stored_matches(key, tuple(meta["shape"]), shape):
                        bad.append(f"shape: {key} stored {meta['shape']}, expected {list(shape)}")
                checked_tensors += 1
                lo, hi = meta["data_offsets"]
                header_bytes += hi - lo
        if checked_shards == len(shards) and header_bytes != total:
            bad.append(f"bytes: shard payloads {header_bytes} != total_size {total}")

    rep = FingerprintReport(
        name=name,
        config=cfg_raw,
        tensors=len(weight_map),
        total_size=total,
        layers=len(layers),
        moe_layers=moe,
        shards_total=len(shards),
        shards_checked=checked_shards,
        tensors_shape_checked=checked_tensors,
        violations=bad,
    )
    if bad and strict:
        raise FingerprintMismatch(name, bad)
    return rep


def check_all(
    root: str | pathlib.Path, names: tuple[str, ...] = ALL_CHECKPOINTS, **kw: Any
) -> Mapping[str, FingerprintReport]:
    """Fingerprint several checkpoints; never raises, inspect ``report.ok``."""
    return {n: check_checkpoint(root, n, strict=False, **kw) for n in names}
