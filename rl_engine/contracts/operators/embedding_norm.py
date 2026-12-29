# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 embedding and RMSNorm contract; see docs/contracts/embedding_norm.md."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import torch

EMBEDDING_NORM_PROFILE = "k31-embedding-norm-v1"

# ``round_then_weight``: y = w * bf16(x_f32 * rstd)   (HF / NeMo ``KimiRMSNorm`` order)
# ``fp32_epilogue``:     y = bf16(x_f32 * rstd * w_f32) (single rounding; SGLang default order)
CAST_ORDERS = ("round_then_weight", "fp32_epilogue")
# Strict default: correctly rounded (one rounding), the existing CUDA kernel's native order and the
# SGLang rollout default. ``round_then_weight`` is kept for parity with the NeMo / HF trainer.
DEFAULT_CAST_ORDER = "fp32_epilogue"

# ``KimiRMSNorm.__init__`` default. The MLA ``q_a_layernorm`` / ``kv_a_layernorm`` are built
# without an explicit eps in the NeMo AutoModel K3 model (and in the HF Kimi-Linear
# predecessor), so they use 1e-6 while every other K3.1 norm uses ``rms_norm_eps`` (1e-5).
KIMI_RMSNORM_DEFAULT_EPS = 1e-6

# Pinned upstream revisions the contract was derived from.
K31_CHECKPOINT = "moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
NEMO_REFERENCE = "NVIDIA-NeMo/Automodel@6797b5e9579a:nemo_automodel/components/models/kimi_k3"
SGLANG_REFERENCE = "sgl-project/sglang@9e29fd260f8b:python/sglang/srt/models/kimi_k3.py"
# Prefix of the text-decoder keys in model.safetensors.index.json.
K31_TEXT_PREFIX = "language_model."

# Config keys that would mean an embedding multiplier. K3.1 has none; their presence means the
# checkpoint is not the one this contract was qualified for.
_EMBEDDING_SCALE_KEYS = (
    "embedding_multiplier",
    "embedding_scale",
    "scale_emb",
    "emb_scale",
    "mup_embedding_multiplier",
    "normalize_embedding",
)

_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _check_positive_int(name: str, value) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


@dataclass(frozen=True)
class RMSNormContract:
    """Row-wise RMSNorm with a fixed FP32 statistic and a declared output cast order.

    ``rstd = rsqrt(mean_f32(x^2) + eps)`` per row; the row is never split across blocks, so the
    bytes of a row do not depend on the other rows, the batch size or the packed offset.
    ``cast_order`` selects where the single BF16 rounding of ``x * rstd`` happens relative to
    the weight multiply (see ``CAST_ORDERS``). The two orders differ by up to one BF16 ulp and
    are separate profiles: a run must use one order on both the trainer and the rollout.
    """

    hidden: int
    eps: float
    cast_order: str = DEFAULT_CAST_ORDER
    act_dtype: torch.dtype = torch.bfloat16
    weight_dtype: torch.dtype = torch.bfloat16
    profile: str = EMBEDDING_NORM_PROFILE

    def __post_init__(self) -> None:
        _check_positive_int("hidden", self.hidden)
        if isinstance(self.eps, bool) or not isinstance(self.eps, (int, float)):
            raise ValueError(f"eps must be a float, got {self.eps!r}")
        if not 0.0 < float(self.eps) < 1.0:
            raise ValueError(f"eps must be in (0, 1), got {self.eps}")
        if self.cast_order not in CAST_ORDERS:
            raise ValueError(f"cast_order must be one of {CAST_ORDERS}, got {self.cast_order!r}")
        if self.act_dtype not in _FLOAT_DTYPES or self.weight_dtype not in _FLOAT_DTYPES:
            raise ValueError("act_dtype and weight_dtype must be bf16, fp16 or fp32")
        if self.cast_order == "round_then_weight" and self.weight_dtype != self.act_dtype:
            # ``w * x.to(act_dtype)`` would type-promote to the weight dtype; that is a different
            # contract (e.g. the FP32-weight KDA ``o_norm``), not this one.
            raise ValueError("round_then_weight requires weight_dtype == act_dtype")
        if self.profile != EMBEDDING_NORM_PROFILE:
            raise ValueError(f"profile must be {EMBEDDING_NORM_PROFILE!r}")

    def validate(self, x: torch.Tensor, weight: torch.Tensor) -> None:
        """Check shape, dtype and device of the activation and the weight."""
        if x.ndim < 1 or x.shape[-1] != self.hidden:
            raise ValueError(f"x must end in hidden={self.hidden}, got {tuple(x.shape)}")
        if x.dtype != self.act_dtype:
            raise ValueError(f"x must be {self.act_dtype}, got {x.dtype}")
        if weight.shape != (self.hidden,):
            raise ValueError(f"weight must be [{self.hidden}], got {tuple(weight.shape)}")
        if weight.dtype != self.weight_dtype:
            raise ValueError(f"weight must be {self.weight_dtype}, got {weight.dtype}")
        if weight.device != x.device:
            raise ValueError(f"weight must be on {x.device}, got {weight.device}")


@dataclass(frozen=True)
class EmbeddingContract:
    """Exact row gather with no multiplier; deterministic FP32 weight gradient.

    Forward is a pure copy of ``weight[ids]`` in the table dtype (bitwise exact on every
    backend). Ids outside ``[0, vocab_size)`` fail closed instead of being dropped or clamped.
    Backward accumulates each vocabulary row in FP32 as a left fold over its occurrences in
    flattened token order, then casts once; ``padding_idx`` receives no gradient, matching
    ``torch.nn.Embedding(padding_idx=...)`` used by the NeMo / HF reference.
    """

    vocab_size: int
    hidden: int
    padding_idx: int | None
    scale: float = 1.0
    dtype: torch.dtype = torch.bfloat16
    profile: str = EMBEDDING_NORM_PROFILE

    def __post_init__(self) -> None:
        _check_positive_int("vocab_size", self.vocab_size)
        _check_positive_int("hidden", self.hidden)
        if self.padding_idx is not None:
            if isinstance(self.padding_idx, bool) or not isinstance(self.padding_idx, int):
                raise ValueError("padding_idx must be an integer or None")
            if not 0 <= self.padding_idx < self.vocab_size:
                raise ValueError(f"padding_idx must be in [0, {self.vocab_size})")
        if self.scale != 1.0:
            raise ValueError("embedding scale != 1.0 is unqualified for this contract")
        if self.dtype not in _FLOAT_DTYPES:
            raise ValueError("dtype must be bf16, fp16 or fp32")
        if self.profile != EMBEDDING_NORM_PROFILE:
            raise ValueError(f"profile must be {EMBEDDING_NORM_PROFILE!r}")

    def validate(
        self, token_ids: torch.Tensor, weight: torch.Tensor, *, check_ids: bool = True
    ) -> None:
        """Check ids/weight dtype, shape and device; ``check_ids`` range-checks (device sync)."""
        if token_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"token_ids must be int32/int64, got {token_ids.dtype}")
        if weight.shape != (self.vocab_size, self.hidden):
            raise ValueError(
                f"weight must be [{self.vocab_size}, {self.hidden}], got {tuple(weight.shape)}"
            )
        if weight.dtype != self.dtype:
            raise ValueError(f"weight must be {self.dtype}, got {weight.dtype}")
        if token_ids.device != weight.device:
            raise ValueError(f"token_ids must be on {weight.device}, got {token_ids.device}")
        if check_ids and token_ids.numel():
            if bool(((token_ids < 0) | (token_ids >= self.vocab_size)).any()):
                raise ValueError(f"token ids must lie in [0, {self.vocab_size})")


@dataclass(frozen=True)
class NormSite:
    """One RMSNorm role in the checkpoint: its contract, weight key pattern and layer indices.

    ``layers`` are the 0-based decoder layer indices that substitute ``{i}`` in ``weight_key``
    (empty for a key without ``{i}``, such as the final norm). They are not ``range(count)``:
    the MLA norms exist only on the DSA layers and the latent-MoE norm starts after the dense
    layers. Keys are relative to the text decoder (``K31_TEXT_PREFIX`` in the checkpoint).
    """

    name: str
    weight_key: str
    count: int
    contract: RMSNormContract
    note: str = ""
    layers: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        templated = "{i}" in self.weight_key
        if templated and len(self.layers) != self.count:
            raise ValueError(f"{self.name}: {self.count} instances but {len(self.layers)} layers")
        if not templated and (self.layers or self.count != 1):
            raise ValueError(f"{self.name}: a key without {{i}} is a single instance")

    def keys(self, prefix: str = "") -> tuple[str, ...]:
        """Concrete checkpoint keys, in layer order."""
        if "{i}" not in self.weight_key:
            return (prefix + self.weight_key,)
        return tuple(prefix + self.weight_key.format(i=i) for i in self.layers)


@dataclass(frozen=True)
class K31EmbeddingNormContract:
    """Item 08 contract for the whole text decoder: embedding plus every in-scope RMSNorm site."""

    embedding: EmbeddingContract
    norms: Mapping[str, NormSite]
    excluded: Mapping[str, str] = field(default_factory=dict)
    checkpoint: str = K31_CHECKPOINT

    def norm(self, site: str) -> RMSNormContract:
        if site in self.excluded:
            raise KeyError(f"norm site {site!r} is not covered by item 08: {self.excluded[site]}")
        if site not in self.norms:
            raise KeyError(
                f"unknown norm site {site!r}; covered: {sorted(self.norms)}, "
                f"owned by other items: {sorted(self.excluded)}"
            )
        return self.norms[site].contract


# Norms in the K3.1 checkpoint owned by other RFC #924 items; listed so a caller cannot
# silently bind them to this contract.
K31_EXCLUDED_NORM_SITES = MappingProxyType(
    {
        "kda_o_norm": (
            "self_attn.o_norm: gated RMSNorm with an FP32 [128] weight inside KDA (items 11-13)"
        ),
        "attn_res_norm": (
            "self_attention_res_norm / mlp_res_norm / output_attn_res_norm: AttnRes (item 24)"
        ),
        "dsa_indexer_k_norm": (
            "self_attn.indexer.k_norm: biased LayerNorm in the DSA indexer (item 15)"
        ),
    }
)


def _is_embedding_scaling(value) -> bool:
    """True if a config value enables an embedding multiplier or normalisation.

    Booleans are handled before the numeric test because ``True == 1`` in Python: a boolean
    switch such as ``normalize_embedding: true`` must count as enabled, not as a unit scale.
    """
    if value is None or value is False:
        return False
    if isinstance(value, bool):
        return True
    try:
        return float(value) != 1.0
    except (TypeError, ValueError):
        return True  # an unrecognised value is not qualified


def _text_config(config: Mapping) -> Mapping:
    if "text_config" not in config:
        return config
    tc = config["text_config"]
    if not isinstance(tc, Mapping):
        raise ValueError("text_config must be a mapping")
    return tc


def kimi_k31_embedding_norm_contract(
    config: Mapping, *, cast_order: str = DEFAULT_CAST_ORDER
) -> K31EmbeddingNormContract:
    """Build the contract from the pinned K3.1 ``config.json`` (top level or ``text_config``).

    Fails closed on anything the qualification did not cover: tied embeddings, an embedding
    multiplier, a missing ``rms_norm_eps`` (the config class default 1e-6 differs from the
    pinned 1e-5) or a non-BF16 checkpoint.
    """
    tc = _text_config(config)
    if tc.get("tie_word_embeddings", config.get("tie_word_embeddings", False)):
        raise ValueError("tied embeddings are unqualified: K3.1 has an independent lm_head")
    present = [k for k in _EMBEDDING_SCALE_KEYS if _is_embedding_scaling(tc.get(k))]
    if present:
        raise ValueError(f"embedding multiplier keys {present} are unqualified for K3.1")
    if "rms_norm_eps" not in tc:
        raise ValueError("rms_norm_eps must be pinned in the config; refusing the class default")
    # Fall back to the top-level config like the other keys, so a non-BF16 dtype declared only
    # there still fails closed.
    dtype_name = "bfloat16"
    for source in (tc, config):
        for key in ("dtype", "torch_dtype"):
            if source.get(key) is not None:
                dtype_name = str(source[key])
                break
        else:
            continue
        break
    if dtype_name not in ("bfloat16", "torch.bfloat16"):
        raise ValueError(f"only bfloat16 checkpoints are qualified, got {dtype_name}")

    hidden = int(tc["hidden_size"])
    eps = float(tc["rms_norm_eps"])
    layers = int(tc["num_hidden_layers"])
    pad = tc.get("pad_token_id")
    if pad is None:
        pad = config.get("pad_token_id")
    if pad is not None and (isinstance(pad, bool) or not isinstance(pad, int)):
        raise ValueError(f"pad_token_id must be an integer or None, got {pad!r}")
    embedding = EmbeddingContract(
        vocab_size=int(tc["vocab_size"]),
        hidden=hidden,
        padding_idx=pad,
    )

    def site(name, key, idx, width, site_eps, note=""):
        idx = tuple(idx)
        return name, NormSite(
            name=name,
            weight_key=key,
            count=len(idx) if "{i}" in key else 1,
            contract=RMSNormContract(hidden=width, eps=site_eps, cast_order=cast_order),
            note=note,
            layers=idx,
        )

    # ``full_attn_layers`` / ``dsa_layers`` are 1-based in the K3.1 config ([4, 8, ..., 92, 93]);
    # the checkpoint keys are 0-based (layers 3, 7, ..., 91, 92 carry the MLA norms).
    # A JSON null block reads as an empty one (no MLA sites), not as an AttributeError.
    blocks = {}
    for key in ("linear_attn_config", "dsa_config"):
        block = tc.get(key)
        if block is None:
            block = {}
        if not isinstance(block, Mapping):
            raise ValueError(f"config.{key} must be a mapping, got {type(block).__name__}")
        blocks[key] = block
    full_attn = blocks["linear_attn_config"].get("full_attn_layers")
    if full_attn is None:
        full_attn = blocks["dsa_config"].get("dsa_layers")
    if full_attn is None:
        full_attn = []
    if not isinstance(full_attn, (list, tuple)):
        raise ValueError("full_attn_layers / dsa_layers must be a list of layer numbers")
    if any(
        isinstance(i, bool) or not isinstance(i, int) or not 1 <= i <= layers for i in full_attn
    ):
        raise ValueError(
            f"full_attn_layers / dsa_layers must be 1-based integer layer numbers in [1, {layers}]"
        )
    mla_idx = sorted(i - 1 for i in full_attn)
    all_idx = range(layers)
    sites = [
        site("input_layernorm", "model.layers.{i}.input_layernorm.weight", all_idx, hidden, eps),
        site(
            "post_attention_layernorm",
            "model.layers.{i}.post_attention_layernorm.weight",
            all_idx,
            hidden,
            eps,
        ),
        site("final_norm", "model.norm.weight", (), hidden, eps),
    ]
    mla_layers = len(mla_idx)
    if mla_layers:
        mla_note = "built without eps in the reference model: KimiRMSNorm default 1e-6"
        if tc.get("q_lora_rank"):
            sites.append(
                site(
                    "q_a_layernorm",
                    "model.layers.{i}.self_attn.q_a_layernorm.weight",
                    mla_idx,
                    int(tc["q_lora_rank"]),
                    KIMI_RMSNORM_DEFAULT_EPS,
                    mla_note,
                )
            )
        sites.append(
            site(
                "kv_a_layernorm",
                "model.layers.{i}.self_attn.kv_a_layernorm.weight",
                mla_idx,
                int(tc["kv_lora_rank"]),
                KIMI_RMSNORM_DEFAULT_EPS,
                mla_note,
            )
        )
    if tc.get("latent_moe_use_norm"):
        if int(tc.get("moe_layer_freq", 1)) != 1:
            raise ValueError("moe_layer_freq != 1 is unqualified")
        first_moe = int(tc.get("first_k_dense_replace", 0))
        sites.append(
            site(
                "routed_expert_norm",
                "model.layers.{i}.block_sparse_moe.routed_expert_norm.weight",
                range(first_moe, layers),
                int(tc["routed_expert_hidden_size"]),
                eps,
                "latent MoE norm on the routed-expert latent (latent_moe_use_norm)",
            )
        )
    return K31EmbeddingNormContract(
        embedding=embedding,
        norms=MappingProxyType(dict(sites)),
        excluded=K31_EXCLUDED_NORM_SITES,
    )


__all__ = [
    "CAST_ORDERS",
    "DEFAULT_CAST_ORDER",
    "EMBEDDING_NORM_PROFILE",
    "EmbeddingContract",
    "K31EmbeddingNormContract",
    "K31_CHECKPOINT",
    "K31_EXCLUDED_NORM_SITES",
    "K31_TEXT_PREFIX",
    "KIMI_RMSNORM_DEFAULT_EPS",
    "NormSite",
    "RMSNormContract",
    "kimi_k31_embedding_norm_contract",
]
