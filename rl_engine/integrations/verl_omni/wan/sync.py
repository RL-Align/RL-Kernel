# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Full snapshots of unmerged Wan parameters for the colocated VeRL-Omni sender."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from rl_engine.moe.contract import tensor_sha256


def _canonical(name: str) -> str:
    name = name.removeprefix("base_model.model.").removeprefix("transformer.")
    for src, dst in (
        (".base_layer.", "."),
        (".lora_A.default.", ".lora_A."),
        (".lora_B.default.", ".lora_B."),
        (".to_out.0.", ".to_out."),
        (".ffn.net.0.", ".ffn.net_0."),
        (".ffn.net.2.", ".ffn.net_2."),
    ):
        name = name.replace(src, dst)
    if name == "scale_shift_table":
        return "output_scale_shift_prepare.scale_shift_table"
    return name


def _index(names):
    result = {}
    for name in names:
        key = _canonical(name)
        if key in result:
            raise ValueError(f"duplicate parameter alias: {key}")
        result[key] = name
    return result


def export_weights(weights, shapes, *, adapter=False):
    """Match the worker's advertised names, packing only full self-attention QKV."""
    sources = _index(weights)
    _index(shapes)
    result = {}
    for name, shape in shapes.items():
        key = _canonical(name)
        parts = [key]
        if not adapter and ".attn1.to_qkv." in key and key not in sources:
            parts = [key.replace(".to_qkv.", f".to_{letter}.") for letter in "qkv"]
        tensors = []
        for part in parts:
            if part not in sources:
                raise ValueError(f"missing parameter: {part}")
            tensor = weights[sources.pop(part)]
            if tensor.dtype != (torch.float32 if adapter else torch.bfloat16):
                raise ValueError(f"wrong precision: {part}")
            if len(parts) == 3 and tuple(tensor.shape) != (shape[0] // 3, *shape[1:]):
                raise ValueError(f"wrong QKV shape: {part}")
            tensors.append(tensor.detach())
        value = tensors[0].clone() if len(parts) == 1 else torch.cat(tensors)
        if tuple(value.shape) != tuple(shape):
            raise ValueError(f"wrong shape: {name}")
        result[name] = value.contiguous()
    if sources:
        raise ValueError(f"unexpected parameters: {sorted(sources)}")
    return result


def _adapter_layers(shapes):
    layers = {name.rsplit(".lora_", 1)[0] for name in shapes}
    if set(shapes) != {f"{layer}.lora_{side}.weight" for layer in layers for side in "AB"}:
        raise ValueError("incomplete adapter specification")
    return layers


def _checked_scale(scale):
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale):
        raise ValueError("invalid LoRA scale")
    return float(scale)


def export_lora(factors, scales, shapes):
    """Keep A/B independent, including output and feed-forward projections."""
    if not shapes:
        raise ValueError("no adapter targets")
    layers = _adapter_layers(shapes)
    source = _index(f"{name}.weight" for name in scales)
    targets = _index(f"{name}.weight" for name in layers)
    if source.keys() != targets.keys():
        raise ValueError("adapter scales do not cover the target layers")
    mapped = {}
    for key, name in targets.items():
        scale = scales[source[key].removesuffix(".weight")]
        mapped[name.removesuffix(".weight")] = _checked_scale(scale)
    return export_weights(factors, shapes, adapter=True), mapped


@dataclass(frozen=True)
class Snapshot:
    version: int | None
    digests: Mapping[str, str]
    scales: Mapping[str, float]

    def verify(self, reports, world_size):
        if len(reports) != world_size or world_size < 1:
            raise ValueError("missing replica")
        ranks = set()
        for row in reports:
            rank = row["rank"]
            if type(rank) is not int or rank not in range(world_size) or rank in ranks:
                raise ValueError("invalid replica rank")
            ranks.add(rank)
            if (
                type(row["version"]) is not type(self.version)
                or row["version"] != self.version
                or row["digests"] != self.digests
                or row["scales"] != self.scales
            ):
                raise ValueError(f"stale or partial snapshot on rank {rank}")


class WanSync:
    """One trainer session. The worker owns binding, native loading and replica atomicity."""

    def __init__(self, report, world_size, checkpoint):
        self._report = report
        self._world_size = world_size
        reports = report(include_specs=True, verify_weights=True)
        if not reports or any(r["specs"] != reports[0]["specs"] for r in reports):
            raise ValueError("inconsistent replica specifications")
        specs = reports[0]["specs"]
        self._base = {k: tuple(v) for k, v in specs["base"].items()}
        self._lora = {k: tuple(v) for k, v in specs["lora"].items()}
        if not self._base or self._base.keys() & self._lora.keys():
            raise ValueError("invalid base specification")
        base = export_weights(checkpoint, self._base)
        scales = specs.get("scales", {})
        if not isinstance(scales, Mapping) or _adapter_layers(self._lora) != scales.keys():
            raise ValueError("adapter scales do not cover the target layers")
        self._scales = {name: _checked_scale(value) for name, value in scales.items()}
        self._state = Snapshot(None, {k: tensor_sha256(t) for k, t in base.items()}, {})
        self._state.verify(reports, world_size)
        self._ready = True
        self._verified_rollout: Snapshot | None = None

    def finish_rollout(self):
        """Read live weights once, after sampling and before sleep_replicas."""
        if not self._ready:
            raise RuntimeError("unverified engine weights")
        self._ready = False
        self._state.verify(self._report(verify_weights=True), self._world_size)
        self._verified_rollout = self._state
        self._ready = True

    def before_replay(self):
        """The engine may have unmapped the weights. Only consult trainer state."""
        if not self._ready:
            raise RuntimeError("unverified engine weights")
        if self._verified_rollout is None or self._verified_rollout.version != self._state.version:
            raise RuntimeError("rollout not verified before sleep")

    async def update(self, sender, *, version, base=None, lora=None, scales=None):
        """Use ServerAdapter.update_weights with one complete IPC snapshot."""
        if not self._ready:
            raise RuntimeError("unverified engine weights")
        if (
            type(version) is not int
            or version < 0
            or (self._state.version is not None and version <= self._state.version)
        ):
            raise ValueError("stale version")
        if (lora is None) != (scales is None) or (
            lora is None and (base is None or self._state.scales)
        ):
            raise ValueError("expected complete update with active adapter")
        payload = {} if base is None else export_weights(base, self._base)
        options: dict[str, object] = {"rlk_version": version}
        mapped = {}
        if lora is not None:
            factors, mapped = export_lora(lora, scales, self._lora)
            if self._scales != mapped:
                raise ValueError("unexpected adapter scales")
            payload.update(factors)
            options["rlk_scales"] = mapped
        expected = Snapshot(
            version,
            {
                **self._state.digests,
                **{name: tensor_sha256(tensor) for name, tensor in payload.items()},
            },
            dict(mapped),
        )
        self._ready = False
        self._verified_rollout = None
        await sender.update_weights(iter(payload.items()), **options)
        expected.verify(self._report(verify_weights=True), self._world_size)
        self._state = expected
        self._ready = True
