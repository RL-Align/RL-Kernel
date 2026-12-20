# SPDX-License-Identifier: Apache-2.0
"""Parse the released composite config without silently applying V4 defaults."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MODEL_ID = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
OFFICIAL_REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"

# (encoder layers, decoder layers), taken from the start of each segment.
REDUCED_PROFILES = {"4+4": (4, 4), "10+10": (10, 10), "15+15": (15, 15), "20+20": (20, 20)}


@dataclass(frozen=True)
class LayerPlan:
    original_layer_id: int
    compress_ratio: int
    engram: bool
    kv_source_layer_id: int | None
    index_source_layer_id: int | None
    candidate_source_layer_id: int | None
    segment: str
    dspark_tap: bool

    @property
    def owns_kv(self) -> bool:
        return self.kv_source_layer_id == self.original_layer_id

    @property
    def owns_index(self) -> bool:
        return self.index_source_layer_id == self.original_layer_id

    @property
    def produces_candidates(self) -> bool:
        return self.candidate_source_layer_id == self.original_layer_id

    @property
    def selects_in_candidates(self) -> bool:
        return (
            self.owns_index
            and self.candidate_source_layer_id is not None
            and not self.produces_candidates
        )

    @property
    def reuses_selection(self) -> bool:
        return self.compress_ratio != 0 and not self.owns_index

    @property
    def role(self) -> str:
        if not self.compress_ratio:
            return "swa_only"
        if self.owns_kv:
            return "kv_source"
        if self.owns_index:
            return "index_source"
        return "consumer"


@dataclass(frozen=True)
class ReducedProfile:
    """A validated original-layer subset shared verbatim by training and rollout."""

    name: str
    encoder_layer_ids: tuple[int, ...]
    decoder_layer_ids: tuple[int, ...]

    @property
    def layer_ids(self) -> tuple[int, ...]:
        return self.encoder_layer_ids + self.decoder_layer_ids

    @property
    def pp2_stages(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return self.encoder_layer_ids, self.decoder_layer_ids

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": MODEL_ID,
            "revision": OFFICIAL_REVISION,
            "name": self.name,
            "encoder_layer_ids": list(self.encoder_layer_ids),
            "decoder_layer_ids": list(self.decoder_layer_ids),
        }

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


class DeepSeekV41Config:
    """Validated official HF configuration, including non-text metadata.

    Layer IDs always refer to the released backbone. Selecting four layers never
    renumbers them or replaces source dependencies with fabricated empty caches.
    """

    def __init__(self, config: dict[str, Any]):
        raw = copy.deepcopy(config)
        if raw.get("model_type") != "deepseek_v41":
            raise ValueError("expected composite deepseek_v41 config, not a V4 config")
        text = raw.get("text_config", {})
        if text.get("model_type") != "deepseek_v41_text":
            raise ValueError("missing deepseek_v41_text text_config")
        required = (
            "num_hidden_layers",
            "hidden_size",
            "vocab_size",
            "num_attention_heads",
            "num_key_value_heads",
            "head_dim",
            "qk_rope_head_dim",
            "q_lora_rank",
            "o_lora_rank",
            "o_groups",
            "rms_norm_eps",
            "moe_intermediate_size",
            "n_routed_experts",
            "n_shared_experts",
            "num_experts_per_tok",
            "scoring_func",
            "topk_method",
            "norm_topk_prob",
            "routed_scaling_factor",
            "swiglu_limit",
            "sliding_window",
            "compress_ratios",
            "kv_source_layer_ids",
            "index_source_layer_ids",
            "index_n_heads",
            "index_head_dim",
            "index_topk",
            "candidate_source_layer_id",
            "candidate_topk_blocks",
            "candidate_block_size",
            "engram_layer_ids",
            "engram_num_embeddings",
            "engram_max_ngram_size",
            "engram_vocab_size",
            "engram_n_heads",
            "engram_head_dim",
            "engram_pad_token_id",
            "engram_compressed_vocab_size",
            "hc_mult",
            "hc_eps",
            "hc_sinkhorn_iters",
            "num_nextn_predict_layers",
            "rope_theta",
            "compress_rope_theta",
            "rope_scaling",
        )
        for key in required:
            if key not in text:
                raise ValueError(f"missing text_config.{key}")
        layers = text["num_hidden_layers"]
        if not isinstance(layers, int) or layers <= 0:
            raise ValueError("num_hidden_layers must be positive")
        ratios = text["compress_ratios"]
        if len(ratios) != layers + text["num_nextn_predict_layers"]:
            raise ValueError("compress_ratios must include backbone and MTP layers")
        if any(type(r) is not int or r not in (0, 1, 2) for r in ratios):
            raise ValueError("V4.1 compression profiles are 0, 1 and 2")
        for key in ("kv_source_layer_ids", "index_source_layer_ids", "engram_layer_ids"):
            ids = text[key]
            if ids != sorted(set(ids)) or any(
                type(i) is not int or not 0 <= i < layers for i in ids
            ):
                raise ValueError(f"{key} must contain unique ordered backbone IDs")
        kv_ids = text["kv_source_layer_ids"]
        index_ids = text["index_source_layer_ids"]
        if not set(kv_ids) <= set(index_ids):
            raise ValueError("every KV source must also produce index keys")
        for layer, ratio in enumerate(ratios[:layers]):
            if not ratio:
                continue
            source = max((i for i in kv_ids if i <= layer), default=None)
            index = max((i for i in index_ids if i <= layer), default=None)
            if source is None or index is None or ratios[source] != ratio or ratios[index] != ratio:
                raise ValueError(f"layer {layer} has no compatible KV/index source")
        if len(text["engram_layer_ids"]) != len(text["engram_num_embeddings"]):
            raise ValueError("each Engram layer needs a table size")
        # The config has no CED field; the decoder starts at the candidate source.
        decoder_start = text["candidate_source_layer_id"]
        c1_layers = [i for i, r in enumerate(ratios[:layers]) if r == 1]
        if not (
            type(decoder_start) is int
            and 0 < decoder_start < layers
            and kv_ids
            and kv_ids[-1] == decoder_start
            and c1_layers
            and c1_layers[0] == decoder_start
        ):
            raise ValueError("cannot derive the encoder/decoder boundary from the config")
        if any(i >= decoder_start for i in text["engram_layer_ids"]):
            raise ValueError("Engram layers are expected in the encoder only")
        taps = text.get("dspark_target_layer_ids", [])
        if any(type(i) is not int or not decoder_start <= i < layers for i in taps):
            raise ValueError("DSpark taps must be decoder backbone layers")
        eps = text["rms_norm_eps"]
        if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("rms_norm_eps must be finite and positive")
        quant = raw.get("quantization_config", {})
        expected = {
            "quant_method": "fp8",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
            "activation_scheme": "dynamic",
        }
        for key, value in expected.items():
            if quant.get(key) != value:
                raise ValueError(f"unsupported quantization_config.{key}: {quant.get(key)!r}")
        self._raw = raw

    @classmethod
    def from_json(cls, path: str | Path) -> DeepSeekV41Config:
        return cls(json.loads(Path(path).read_text()))

    @property
    def text(self) -> dict[str, Any]:
        return copy.deepcopy(self._raw["text_config"])

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._raw)

    @property
    def decoder_start(self) -> int:
        return self._raw["text_config"]["candidate_source_layer_id"]

    def role_table(self) -> list[dict[str, Any]]:
        rows = []
        for i in range(self._raw["text_config"]["num_hidden_layers"]):
            p = self.layer_plan(i)
            rows.append(
                {
                    "layer": i,
                    "segment": p.segment,
                    "compress_ratio": p.compress_ratio,
                    "role": p.role,
                    "engram": p.engram,
                    "kv_source": p.kv_source_layer_id,
                    "index_source": p.index_source_layer_id,
                    "candidate_source": p.candidate_source_layer_id,
                    "produces_candidates": p.produces_candidates,
                    "selects_in_candidates": p.selects_in_candidates,
                    "reuses_selection": p.reuses_selection,
                    "dspark_tap": p.dspark_tap,
                }
            )
        return rows

    def reduced_profile(self, name: str) -> ReducedProfile:
        if name not in REDUCED_PROFILES:
            raise ValueError(f"unknown reduced profile {name!r}; expected {list(REDUCED_PROFILES)}")
        n_enc, n_dec = REDUCED_PROFILES[name]
        start = self.decoder_start
        layers = self._raw["text_config"]["num_hidden_layers"]
        if n_enc > start or n_dec > layers - start:
            raise ValueError(f"profile {name} exceeds the released encoder/decoder sizes")
        encoder = tuple(range(n_enc))
        decoder = list(range(start, start + n_dec))
        # Rule 2: swap the last decoder layer for the first candidate-restricted selector.
        if not any(self.layer_plan(i).selects_in_candidates for i in decoder):
            first = next(
                (i for i in range(start + 1, layers) if self.layer_plan(i).selects_in_candidates),
                None,
            )
            if first is None:
                raise ValueError("config has no candidate-restricted index source")
            decoder[-1] = first
        return self.validate_reduced(encoder, tuple(decoder), name=name)

    def validate_reduced(
        self,
        encoder_layer_ids: tuple[int, ...],
        decoder_layer_ids: tuple[int, ...],
        *,
        name: str = "custom",
    ) -> ReducedProfile:
        encoder, decoder = tuple(encoder_layer_ids), tuple(decoder_layer_ids)
        if not encoder or not decoder:
            raise ValueError("a reduced profile needs at least one encoder and one decoder layer")
        if any(self.layer_plan(i).segment != "encoder" for i in encoder):
            raise ValueError("encoder_layer_ids contains decoder layers")
        if any(self.layer_plan(i).segment != "decoder" for i in decoder):
            raise ValueError("decoder_layer_ids contains encoder layers")
        plans = self.plan_layers(encoder + decoder)
        dec = [p for p in plans if p.segment == "decoder"]
        if not any(p.selects_in_candidates for p in dec):
            raise ValueError("decoder needs an index source that selects inside L20 candidates")
        if not any(p.reuses_selection for p in dec):
            raise ValueError("decoder needs a layer that reuses a selection")
        return ReducedProfile(name, encoder, decoder)

    def layer_plan(self, layer_id: int) -> LayerPlan:
        t = self._raw["text_config"]
        if type(layer_id) is not int or not 0 <= layer_id < t["num_hidden_layers"]:
            raise ValueError(f"not a backbone layer ID: {layer_id}")
        ratio = t["compress_ratios"][layer_id]

        def source(key):
            return max((i for i in t[key] if i <= layer_id), default=None) if ratio else None

        candidate = t["candidate_source_layer_id"]
        return LayerPlan(
            layer_id,
            ratio,
            layer_id in t["engram_layer_ids"],
            source("kv_source_layer_ids"),
            source("index_source_layer_ids"),
            candidate if ratio and 0 <= candidate <= layer_id else None,
            "decoder" if layer_id >= candidate else "encoder",
            layer_id in t.get("dspark_target_layer_ids", []),
        )

    def plan_layers(self, layer_ids: tuple[int, ...]) -> tuple[LayerPlan, ...]:
        if not layer_ids or list(layer_ids) != sorted(set(layer_ids)):
            raise ValueError("select nonempty unique ascending original layer IDs")
        plans = tuple(self.layer_plan(i) for i in layer_ids)
        selected = set(layer_ids)
        for p in plans:
            for source in (
                p.kv_source_layer_id,
                p.index_source_layer_id,
                p.candidate_source_layer_id,
            ):
                if source is not None and source not in selected:
                    raise ValueError(f"layer {p.original_layer_id} requires source layer {source}")
        return plans

    def validate_topology(
        self,
        *,
        tp: int = 1,
        pp: int = 1,
        dp: int = 1,
        ep: int = 1,
        cp: int = 1,
        world_size: int = 1,
    ) -> None:
        """Validate arithmetic only; this does not advertise execution support."""
        if any(type(n) is not int or n <= 0 for n in (tp, pp, dp, ep, cp, world_size)):
            raise ValueError("parallel sizes must be positive integers")
        if tp * pp * dp * cp != world_size or dp % ep:
            raise ValueError("world_size must be TP*PP*DP*CP and EP must divide DP")
        t = self._raw["text_config"]
        for key in ("num_attention_heads", "index_n_heads", "o_groups", "n_routed_experts"):
            if t[key] % tp:
                raise ValueError(f"TP{tp} does not divide {key}")
        if t["n_routed_experts"] % ep:
            raise ValueError("EP must divide expert count")
