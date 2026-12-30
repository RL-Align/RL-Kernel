# SPDX-License-Identifier: Apache-2.0
"""Checkpoint weights for the INK-56 strict model.

Names follow the released checkpoint (``model.llm.*``), which Miles'
``Inkling2StateDictAdapter`` maps one-to-one onto the TorchTitan tree. Tensors
keep their stored dtype (BF16 projections, FP32 residual queries and router
bias). The fused expert ``w13`` stays in the checkpoint's interleaved layout:
row ``2f`` is gate ``f`` and row ``2f + 1`` is up ``f``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable

import torch

from .config import StrictInkling2Config

_PREFIX = "model.llm."
_CONTROLLER_STREAMS = ("attn", "k", "v", "mlp")


@dataclass
class ControllerWeights:
    down: torch.Tensor  # [rank, 2 * hidden]
    gain: torch.Tensor  # [hidden, rank]
    forget: torch.Tensor  # [hidden, rank]


@dataclass
class LayerWeights:
    layer: int
    is_local: bool
    wq: torch.Tensor
    wk: torch.Tensor
    wv: torch.Tensor
    wr: torch.Tensor
    gate: torch.Tensor
    sink: torch.Tensor
    wo: torch.Tensor
    q_scale: torch.Tensor  # [H, Dh]
    rel_scale: torch.Tensor  # [H, d_rel]
    rel_proj: torch.Tensor  # [d_rel, extent]
    # local: static [kv_dim, 1, 4] kernels; full: static_w [4, kv_dim] + weight_proj
    k_sconv: torch.Tensor
    v_sconv: torch.Tensor
    k_sconv_proj: torch.Tensor | None
    v_sconv_proj: torch.Tensor | None
    input_norms: tuple[torch.Tensor, ...]  # local: (attn_norm,), full: (q, k, v)
    mlp_norm: torch.Tensor
    attn_sconv: torch.Tensor  # [hidden, 1, 4]
    mlp_sconv: torch.Tensor  # [hidden, 1, 4]
    router: torch.Tensor  # [E, hidden]
    router_bias: torch.Tensor  # [E] FP32
    w13: torch.Tensor  # [E, 2F, hidden], interleaved gate/up rows
    w2: torch.Tensor  # [E, hidden, F]
    attn_query: torch.Tensor | None  # [hidden] local, [3, hidden] full, None for layer 0
    mlp_query: torch.Tensor  # [hidden]
    controllers: dict[str, ControllerWeights] | None = None


@dataclass
class StrictInkling2Weights:
    config: StrictInkling2Config
    embed: torch.Tensor
    embed_norm: torch.Tensor
    norm: torch.Tensor
    unembed: torch.Tensor
    output_query: torch.Tensor
    loop_queries: torch.Tensor  # [2 * core, hidden]: (attn, mlp) per core layer
    loop_kv_queries: torch.Tensor  # [2 * core, hidden]: (k, v) per core layer
    layers: list[LayerWeights] = field(default_factory=list)
    source_sha256: str | None = None

    def parameters(self) -> list[torch.Tensor]:
        tensors = [
            self.embed,
            self.embed_norm,
            self.norm,
            self.unembed,
            self.output_query,
            self.loop_queries,
            self.loop_kv_queries,
        ]
        for layer in self.layers:
            for value in vars(layer).values():
                if isinstance(value, torch.Tensor):
                    tensors.append(value)
                elif isinstance(value, tuple):
                    tensors.extend(v for v in value if isinstance(v, torch.Tensor))
                elif isinstance(value, dict):
                    for controller in value.values():
                        tensors.extend((controller.down, controller.gain, controller.forget))
        return tensors


def build_weights(
    config: StrictInkling2Config, get: Callable[[str], torch.Tensor]
) -> StrictInkling2Weights:
    """Assemble weights from ``get(name)`` (checkpoint names without ``model.llm.``).

    Tensors are kept by reference (no copies, no dtype or layout change), so
    an engine can pass views of its own parameters and update them in place.
    Expert ``w13`` must use the checkpoint's interleaved gate/up row layout and
    residual queries must be the raw FP32 values (no ``hidden ** -0.5``).
    """
    layers = []
    for i in range(config.num_layers):
        p = f"layers.{i}."
        local = config.is_local(i)
        if local:
            k_sconv, v_sconv = get(p + "attn.k_sconv.weight"), get(p + "attn.v_sconv.weight")
            k_proj = v_proj = None
            norms: tuple[torch.Tensor, ...] = (get(p + "attn_norm.weight"),)
        else:
            k_sconv, v_sconv = get(p + "attn.k_sconv.static_w"), get(p + "attn.v_sconv.static_w")
            k_proj = get(p + "attn.k_sconv.weight_proj")
            v_proj = get(p + "attn.v_sconv.weight_proj")
            norms = tuple(get(p + f"{s}_input_norm.weight") for s in ("q", "k", "v"))
        controllers = None
        if config.core_start <= i < config.core_end:
            controllers = {
                s: ControllerWeights(
                    get(p + f"controllers.{s}.down_weight"),
                    get(p + f"controllers.{s}.gain_weight"),
                    get(p + f"controllers.{s}.forget_weight"),
                )
                for s in _CONTROLLER_STREAMS
            }
        layers.append(
            LayerWeights(
                layer=i,
                is_local=local,
                wq=get(p + "attn.wq_du.weight"),
                wk=get(p + "attn.wk_dv.weight"),
                wv=get(p + "attn.wv_dv.weight"),
                wr=get(p + "attn.wr_du.weight"),
                gate=get(p + "attn.gate_attn.weight"),
                sink=get(p + "attn.attn_sink_proj.weight"),
                wo=get(p + "attn.wo_ud.weight"),
                q_scale=get(p + "attn.q_l2_clip.scale"),
                rel_scale=get(p + "attn.rel_l2_clip.scale"),
                rel_proj=get(p + "attn.rel_logits_proj.proj"),
                k_sconv=k_sconv,
                v_sconv=v_sconv,
                k_sconv_proj=k_proj,
                v_sconv_proj=v_proj,
                input_norms=norms,
                mlp_norm=get(p + "mlp_norm.weight"),
                attn_sconv=get(p + "attn_sconv.weight"),
                mlp_sconv=get(p + "mlp_sconv.weight"),
                router=get(p + "mlp.gate.weight"),
                router_bias=get(p + "mlp.gate.bias"),
                w13=get(p + "mlp.experts.w13_weight"),
                w2=get(p + "mlp.experts.w2_weight"),
                attn_query=None if i == 0 else get(f"attn_res.attn_queries.{i - 1}"),
                mlp_query=get(f"attn_res.mlp_queries.{i}"),
                controllers=controllers,
            )
        )
    return StrictInkling2Weights(
        config=config,
        embed=get("embed.weight"),
        embed_norm=get("embed_norm.weight"),
        norm=get("norm.weight"),
        unembed=get("unembed.weight"),
        output_query=get("attn_res.output_query"),
        loop_queries=get("middle_cycle_cross_pass_queries"),
        loop_kv_queries=get("middle_cycle_cross_pass_kv_queries"),
        layers=layers,
    )


def load_hf_weights(
    path: str | os.PathLike,
    *,
    device: torch.device | str = "cuda",
    config: StrictInkling2Config | None = None,
) -> StrictInkling2Weights:
    """Load the text decoder (``model.llm.*``) of a BF16 safetensors checkpoint."""
    from safetensors import safe_open

    root = os.fspath(path)
    config = config or StrictInkling2Config.from_hf(root)
    with open(os.path.join(root, "model.safetensors.index.json")) as handle:
        weight_map: dict[str, str] = json.load(handle)["weight_map"]
    by_file: dict[str, list[str]] = {}
    for key, filename in weight_map.items():
        if key.startswith(_PREFIX):
            by_file.setdefault(filename, []).append(key)
    tensors: dict[str, torch.Tensor] = {}
    for filename, keys in sorted(by_file.items()):
        with safe_open(os.path.join(root, filename), framework="pt", device=str(device)) as f:
            for key in keys:
                tensors[key[len(_PREFIX) :]] = f.get_tensor(key)
    used: set[str] = set()

    def get(name: str) -> torch.Tensor:
        used.add(name)
        return tensors[name]

    weights = build_weights(config, get)
    unused = sorted(set(tensors) - used)
    if unused:
        raise ValueError(f"unconsumed checkpoint tensors: {unused[:8]}")
    return weights


def random_weights(
    config: StrictInkling2Config,
    *,
    device: torch.device | str = "cuda",
    seed: int = 0,
) -> StrictInkling2Weights:
    """Deterministic random weights with checkpoint shapes/dtypes (tests, tiny configs)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    D, E, F = config.hidden, config.num_experts, config.moe_hidden
    H, Hkv, Dh, R = config.n_heads, config.n_kv_heads, config.head_dim, config.d_rel
    shapes: dict[str, tuple[tuple[int, ...], torch.dtype, float]] = {}

    def add(name: str, shape: tuple[int, ...], scale: float, dtype=torch.bfloat16) -> None:
        shapes[name] = (shape, dtype, scale)

    add("embed.weight", (config.vocab_size, D), 1.0)
    add("unembed.weight", (config.vocab_size, D), D**-0.5)
    for name in ("embed_norm.weight", "norm.weight"):
        add(name, (D,), -1.0)
    add("attn_res.output_query", (D,), 0.5, torch.float32)
    add("middle_cycle_cross_pass_queries", (2 * config.num_core, D), 0.5, torch.float32)
    add("middle_cycle_cross_pass_kv_queries", (2 * config.num_core, D), 0.5, torch.float32)
    for i in range(config.num_layers):
        p = f"layers.{i}."
        local = config.is_local(i)
        add(p + "attn.wq_du.weight", (H * Dh, D), D**-0.5)
        add(p + "attn.wk_dv.weight", (Hkv * Dh, D), D**-0.5)
        add(p + "attn.wv_dv.weight", (Hkv * Dh, D), D**-0.5)
        add(p + "attn.wr_du.weight", (H * R, D), D**-0.5)
        add(p + "attn.gate_attn.weight", (H * Dh, D), D**-0.5)
        add(p + "attn.attn_sink_proj.weight", (H, D), D**-0.5)
        add(p + "attn.wo_ud.weight", (D, H * Dh), (H * Dh) ** -0.5)
        add(p + "attn.q_l2_clip.scale", (H, Dh), -1.0)
        add(p + "attn.rel_l2_clip.scale", (H, R), -1.0)
        add(p + "attn.rel_logits_proj.proj", (R, config.rel_extent), 0.3)
        if local:
            add(p + "attn.k_sconv.weight", (Hkv * Dh, 1, config.sconv_kernel), 0.3)
            add(p + "attn.v_sconv.weight", (Hkv * Dh, 1, config.sconv_kernel), 0.3)
            add(p + "attn_norm.weight", (D,), -1.0)
        else:
            for s in ("k", "v"):
                add(p + f"attn.{s}_sconv.static_w", (config.sconv_kernel, Hkv * Dh), 0.3)
                add(p + f"attn.{s}_sconv.weight_proj", (Hkv * config.sconv_kernel, D), 0.02)
            for s in ("q", "k", "v"):
                add(p + f"{s}_input_norm.weight", (D,), -1.0)
        add(p + "mlp_norm.weight", (D,), -1.0)
        add(p + "attn_sconv.weight", (D, 1, config.sconv_kernel), 0.3)
        add(p + "mlp_sconv.weight", (D, 1, config.sconv_kernel), 0.3)
        add(p + "mlp.gate.weight", (E, D), D**-0.5)
        add(p + "mlp.gate.bias", (E,), 0.01, torch.float32)
        add(p + "mlp.experts.w13_weight", (E, 2 * F, D), D**-0.5)
        add(p + "mlp.experts.w2_weight", (E, D, F), F**-0.5)
        if i:
            shape: tuple[int, ...] = (D,) if local else (3, D)
            add(f"attn_res.attn_queries.{i - 1}", shape, 0.5, torch.float32)
        add(f"attn_res.mlp_queries.{i}", (D,), 0.5, torch.float32)
        if config.core_start <= i < config.core_end:
            for s in _CONTROLLER_STREAMS:
                add(p + f"controllers.{s}.down_weight", (config.gate_rank, 2 * D), 0.02)
                add(p + f"controllers.{s}.gain_weight", (D, config.gate_rank), 0.1)
                add(p + f"controllers.{s}.forget_weight", (D, config.gate_rank), 0.1)

    def get(name: str) -> torch.Tensor:
        shape, dtype, scale = shapes[name]
        if scale < 0:  # norm gains / clip scales: around one
            value = 1.0 + 0.1 * torch.randn(shape, generator=gen)
        else:
            value = scale * torch.randn(shape, generator=gen)
        return value.to(dtype=dtype, device=device)

    return build_weights(config, get)
