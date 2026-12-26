# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Which Hy4.1-flash modules take LoRA in the vLLM rollout, and the adapter check.

vLLM checks an adapter's module names by suffix only and skips every module it cannot
match, so an adapter for a missing layer or a renamed module would train without ever
reaching the rollout. Here each tensor must resolve to one supported target of this
checkpoint, with that target's shape; anything else raises :class:`LoraTargetError`.

Names are the release checkpoint's (``model.layers.N.self_attn.q_a_proj``), with PEFT's
``base_model.model.`` prefix. Supported targets, by layer kind:

========================  =====================================  ===========================
layer                     target                                 vLLM module
========================  =====================================  ===========================
all                       ``self_attn.q_a_proj``                 ``fused_qkv_a_proj`` slice 0
all                       ``self_attn.kv_a_proj_with_mqa``       ``fused_qkv_a_proj`` slice 1
all                       ``self_attn.{q_b_proj,kv_b_proj,       same name
                          linear_gate,o_proj}``
dense                     ``mlp.{gate_proj,up_proj}``            ``gate_up_proj`` slices 0, 1
dense                     ``mlp.down_proj``                      same name
MoE                       ``mlp.shared_experts.{gate_proj,       as the dense MLP
                          up_proj,down_proj}``
MoE                       ``mlp.routed_expert_{down,up}_proj``   same name
MoE                       ``mlp.experts.E.{gate_proj,            ``experts`` (all experts and
                          down_proj,up_proj}``                   projections together)
========================  =====================================  ===========================
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

EXPERT_PROJECTIONS = ("gate_proj", "down_proj", "up_proj")  # vLLM's w1, w2, w3

# (pattern of the name below ``model.``, why it is refused)
_REJECTED = (
    (r"(.*\.)?(lm_head|embed_tokens)", "the head and the embedding are frozen"),
    (r"layers\.\d+\.self_attn\.(compressed_)?indexer\..+", "the IndexPool indexer is frozen"),
    (r"layers\.\d+\.mlp\.gate", "the router is frozen"),
    (r"layers\.\d+\.engram_layer\..+", "Engram is frozen"),
    (r"(layers\.\d+\.hc_\w+|hc_head)(\..+)?", "the iHC gates are frozen"),
    (r"(dfly_layers|mtp_layers)\..+", "draft layers do not run in the rollout"),
    (r"(vit|visual|vision_tower)\..+", "the vision tower is frozen"),
    (
        r"layers\.\d+\.mlp\.experts(\.gate_up_proj|\.down_proj)?",
        "packed expert adapters are not supported; name each expert (experts.E.gate_proj)",
    ),
    (
        r"layers\.\d+\.self_attn\.gate_proj",
        "this is Transformers' name; the release name is self_attn.linear_gate",
    ),
    (
        r"layers\.\d+\.mlp\.(pre|post)_expert_proj",
        "this is Transformers' name; the release name is mlp.routed_expert_down_proj / _up_proj",
    ),
    (r"language_model\..+", "use the release names, which start at model.layers"),
)


class LoraTargetError(ValueError):
    """An adapter names a module the rollout cannot apply, or applies only partly."""


@dataclass(frozen=True)
class LoraTarget:
    """One adapted projection: its checkpoint name, shape and place in vLLM's model."""

    name: str  # model.layers.N....
    in_features: int
    out_features: int
    module: str  # the vLLM module, below the text model's root
    slice_index: int | None = None  # position in a packed module
    expert: int | None = None


@dataclass(frozen=True)
class FlashLoraLayout:
    """The config fields that decide target names and shapes."""

    hidden: int
    q_rank: int
    kv_rank: int
    rope_dim: int
    nope_dims: tuple[int, ...]  # per layer
    v_dims: tuple[int, ...]  # per layer
    heads: tuple[int, ...]  # per layer
    dense: tuple[bool, ...]  # per layer
    dense_width: int
    expert_width: int
    shared_width: int
    latent: int
    experts: int

    @classmethod
    def from_config(cls, config: Any) -> FlashLoraLayout:
        """From the release ``config.json`` (a dict, nested or flat) or vLLM's config object."""
        if isinstance(config, Mapping):
            config = config.get("text_config") or config
            get = config.get
        else:
            text = getattr(config, "text_config", None) or config

            def get(name, default=None):
                return getattr(text, name, default)

        n = get("num_hidden_layers")
        window = [kind == "sliding_attention" for kind in get("layer_types")]
        kinds = get("mlp_layer_types")
        if kinds is None:
            kinds = ["dense"] * get("first_k_dense_replace", 1)
            kinds += ["sparse"] * (n - len(kinds))
        if len(window) != n or len(kinds) != n:
            raise ValueError(f"layer_types and mlp_layer_types must have {n} entries")

        def per_layer(name):
            base = get(name)
            swa = get(f"swa_{name}")
            return tuple(base if swa is None or not w else swa for w in window)

        return cls(
            hidden=get("hidden_size"),
            q_rank=get("q_lora_rank"),
            kv_rank=get("kv_lora_rank"),
            rope_dim=get("qk_rope_head_dim"),
            nope_dims=per_layer("qk_nope_head_dim"),
            v_dims=per_layer("v_head_dim"),
            heads=per_layer("num_attention_heads"),
            dense=tuple(kind == "dense" for kind in kinds),
            dense_width=get("intermediate_size"),
            expert_width=get("moe_intermediate_size"),
            shared_width=get("moe_intermediate_size") * get("n_shared_experts"),
            latent=get("routed_expert_hidden_size"),
            experts=get("n_routed_experts"),
        )

    def _attention(self, layer: int) -> dict[str, tuple[int, int, str, int | None]]:
        heads, v = self.heads[layer], self.v_dims[layer]
        nope = self.nope_dims[layer]
        return {
            "q_a_proj": (self.hidden, self.q_rank, "fused_qkv_a_proj", 0),
            "kv_a_proj_with_mqa": (
                self.hidden,
                self.kv_rank + self.rope_dim,
                "fused_qkv_a_proj",
                1,
            ),
            "q_b_proj": (self.q_rank, heads * (nope + self.rope_dim), "q_b_proj", None),
            "kv_b_proj": (self.kv_rank, heads * (nope + v), "kv_b_proj", None),
            "linear_gate": (self.hidden, heads * v, "linear_gate", None),
            "o_proj": (heads * v, self.hidden, "o_proj", None),
        }

    def _mlp(self, width: int) -> dict[str, tuple[int, int, str, int | None]]:
        return {
            "gate_proj": (self.hidden, width, "gate_up_proj", 0),
            "up_proj": (self.hidden, width, "gate_up_proj", 1),
            "down_proj": (width, self.hidden, "down_proj", None),
        }

    def layer_targets(self, layer: int) -> list[LoraTarget]:
        """Every supported target of one layer, in checkpoint order."""
        root = f"model.layers.{layer}."
        out = []

        def add(prefix, table):
            for leaf, (n_in, n_out, module, index) in table.items():
                name = f"{root}{prefix}{leaf}"
                out.append(LoraTarget(name, n_in, n_out, f"{root}{prefix}{module}", index))

        add("self_attn.", self._attention(layer))
        if self.dense[layer]:
            add("mlp.", self._mlp(self.dense_width))
            return out
        add("mlp.shared_experts.", self._mlp(self.shared_width))
        add(
            "mlp.",
            {
                "routed_expert_down_proj": (
                    self.hidden,
                    self.latent,
                    "routed_expert_down_proj",
                    None,
                ),
                "routed_expert_up_proj": (self.latent, self.hidden, "routed_expert_up_proj", None),
            },
        )
        for expert in range(self.experts):
            for index, leaf in enumerate(EXPERT_PROJECTIONS):
                dims = (self.latent, self.expert_width)
                n_in, n_out = dims[::-1] if leaf == "down_proj" else dims
                name = f"{root}mlp.experts.{expert}.{leaf}"
                out.append(LoraTarget(name, n_in, n_out, f"{root}mlp.experts", index, expert))
        return out

    def targets(self) -> dict[str, LoraTarget]:
        return {t.name: t for i in range(len(self.dense)) for t in self.layer_targets(i)}


def _reason(name: str) -> str:
    below = name.removeprefix("model.")
    for pattern, reason in _REJECTED:
        if re.fullmatch(pattern, below):
            return reason
    return "this checkpoint has no such module"


def _split_key(key: str) -> tuple[str, str] | None:
    """``(module, "A" | "B")`` of a plain LoRA tensor name, else ``None``."""
    match = re.fullmatch(r"(?:base_model\.model\.)?(.+)\.lora_([AB])\.weight", key)
    return (match[1], match[2]) if match else None


def check_adapter(
    layout: FlashLoraLayout,
    shapes: Mapping[str, Iterable[int]],
    peft_config: Mapping[str, Any] | None = None,
) -> list[LoraTarget]:
    """The targets of an adapter, given its tensor shapes by name.

    Raises :class:`LoraTargetError`, listing every problem, if any tensor or any
    ``target_modules`` entry of ``peft_config`` would not take full effect.
    """
    known = layout.targets()
    problems: list[str] = []
    pairs: dict[str, dict[str, tuple[int, ...]]] = {}
    for key, shape in shapes.items():
        split = _split_key(key)
        if split is None:
            problems.append(f"{key}: not a lora_A / lora_B weight")
        elif split[0] not in known:
            problems.append(f"{split[0]}: {_reason(split[0])}")
        else:
            pairs.setdefault(split[0], {})[split[1]] = tuple(shape)

    ranks: dict[str, int] = {}
    for name, pair in pairs.items():
        target = known[name]
        if len(pair) != 2:
            problems.append(f"{name}: only lora_{next(iter(pair))} is present")
            continue
        (a, b), rank = (pair["A"], pair["B"]), pair["A"][0]
        want = ((rank, target.in_features), (target.out_features, rank))
        if (a, b) != want:
            # vLLM copies a short lora_B into the first rows of its buffer.
            problems.append(f"{name}: lora_A {a}, lora_B {b}; expected {want[0]}, {want[1]}")
        ranks[name] = rank

    # vLLM packs a layer's experts into one tensor per projection, all or nothing.
    layers = {t.module for t in (known[n] for n in pairs) if t.expert is not None}
    for module in sorted(layers):
        for leaf in EXPERT_PROJECTIONS:
            names = [f"{module}.{e}.{leaf}" for e in range(layout.experts)]
            missing = [n for n in names if n not in pairs]
            if missing:
                problems.append(
                    f"{module}: {len(missing)} of {len(names)} {leaf} adapters are missing (first "
                    f"{missing[0]}); give every expert all of {', '.join(EXPERT_PROJECTIONS)}, "
                    "with a zero lora_B where unused"
                )
            elif len({ranks.get(n) for n in names}) != 1:
                problems.append(f"{module}: the experts' {leaf} adapters have different ranks")

    config = peft_config or {}
    if config.get("modules_to_save"):
        problems.append(f"modules_to_save={config['modules_to_save']}: full weights are refused")
    requested = config.get("target_modules")
    if isinstance(requested, (list, tuple, set)):
        for item in sorted(requested):
            if not any(name == item or name.endswith(f".{item}") for name in pairs):
                problems.append(f"target_modules entry {item!r} has no tensors in the adapter")
    if not pairs and not problems:
        problems.append("the adapter has no LoRA tensors")
    if problems:
        shown = "\n  ".join(problems[:12])
        more = f"\n  ... and {len(problems) - 12} more" if len(problems) > 12 else ""
        raise LoraTargetError(f"Hy4.1-flash LoRA adapter refused:\n  {shown}{more}")
    return [known[name] for name in pairs]
