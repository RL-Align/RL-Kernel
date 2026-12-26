# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 dense BF16 projection contract (RFC #924 item 09).

Every non-quantized ``nn.Linear`` of the text decoder, grouped into shape families, plus the
fused forms the rollout engine runs instead of the split trainer projections. See
docs/contracts/dense_projections.md.

A strict deterministic GEMM profile must give, for every family:

* forward ``y = x @ W.T``, input gradient ``dx = dy @ W`` and weight gradient ``dW = dy.T @ x``;
* per-row bytes independent of the number of rows (decode vs prefill vs packed batches);
* column-slice invariance: a fused projection ``x @ cat(W_a, W_b).T`` sliced to ``W_a``'s columns
  equals ``x @ W_a.T`` byte for byte, so the trainer's split GEMMs and the rollout's fused GEMM
  agree.

Two existing strict profiles are qualified here (no new kernel):

* ``det-gemm-tree-bf16-v1`` (``rl_engine._C.det_gemm_*``): fixed mid-split K tree, BF16 rounding
  at every 32-wide leaf and every merge. An SM90 TMA path and a scalar path implement it with
  different leaf widths, so they are separate byte profiles; which one runs depends only on
  ``(N, K)`` (see ``det_gemm_tree_route``), never on the row count.
* ``det-gemm-nosplitk-bf16`` (cuBLASLt, no split-K, FP32 accumulation, one BF16 rounding),
  validated on SM90 only; row-count invariance is an empirical property of the cuBLASLt kernel
  selection and is what this item measures.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

DENSE_PROJECTION_PROFILE = "k31-dense-projections-v1"
TREE_PROFILE = "det-gemm-tree-bf16-v1"
NOSPLITK_PROFILE = "det-gemm-nosplitk-bf16"

K31_CHECKPOINT = "moonshotai/Kimi-K3.1-Pro@80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
K31_TEXT_PREFIX = "language_model."
NEMO_REFERENCE = "NVIDIA-NeMo/Automodel@6797b5e9579a:nemo_automodel/components/models/kimi_k3"
SGLANG_REFERENCE = "sgl-project/sglang@9e29fd260f8b:python/sglang/srt/models/kimi_k3.py"

# Fields of the pinned config.json that this contract reads (1-based layer lists, as in the
# config). Kept here so benchmarks and tools need not import the test package.
_K31_KDA_LAYERS = tuple(i for i in range(1, 94) if i % 4 != 0 and i != 93)
_K31_FULL_ATTN_LAYERS = tuple(4 * i for i in range(1, 24)) + (93,)


def k31_pinned_config() -> dict:
    """A fresh copy of the ``config.json`` fields of ``K31_CHECKPOINT`` that item 09 reads."""
    return {
        "tie_word_embeddings": False,
        "text_config": {
            "dtype": "bfloat16",
            "hidden_size": 7168,
            "num_hidden_layers": 93,
            "vocab_size": 163840,
            "num_attention_heads": 96,
            "q_lora_rank": 1536,
            "kv_lora_rank": 512,
            "qk_nope_head_dim": 128,
            "qk_rope_head_dim": 64,
            "v_head_dim": 128,
            "mla_use_output_gate": True,
            "intermediate_size": 33792,
            "moe_intermediate_size": 3072,
            "num_shared_experts": 2,
            "routed_expert_hidden_size": 3584,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "linear_attn_config": {
                "num_heads": 96,
                "head_dim": 128,
                "kda_layers": list(_K31_KDA_LAYERS),
                "full_attn_layers": list(_K31_FULL_ATTN_LAYERS),
            },
            "dsa_config": {
                "dsa_layers": list(_K31_FULL_ATTN_LAYERS),
                "index_num_heads": 32,
                "index_head_dim": 128,
            },
        },
    }


# csrc/cuda/gemm/det_gemm_kernel.cu: SM90 tile and tree limits.
TREE_LEAF = 32  # BK, and the scalar path's maximum leaf width
SM90_BN = 64
SM90_MAX_LEAVES = 1 << 10  # TREE_DEPTH = 10

# Shapes whose cuBLASLt no-split-K forward is NOT row-count invariant, and the output width the
# nosplitk profile pads the weight to (zero rows, sliced off) so that it is. Measured on an NVIDIA
# H200 (sm_90, CUDA 13.0, torch cu130) with CUBLAS_WORKSPACE_CONFIG=:16:8 and
# CUBLASLT_WORKSPACE_SIZE=1: [96, 7168] (kda.b_proj) differs at M = 1 (decode) from every larger
# M on 1 % of the elements (max 2.4e-4); [128, 7168] is invariant for M = 1..4096. Its input
# gradient is invariant without padding. On the same build every fused form's slices equal the
# split GEMMs. cuBLASLt heuristics are version dependent, so this table and the fused-slice result
# are part of the profile's qualification, not properties of the shapes.
NOSPLITK_PAD_OUT = MappingProxyType({(96, 7168): 128})

GROUPS = (
    "kda_attention",
    "mla_attention",
    "dsa_indexer",
    "dense_mlp",
    "shared_expert",
    "latent_moe",
    "lm_head",
)


def _check_positive(name: str, value) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


@dataclass(frozen=True)
class ProjectionFamily:
    """One BF16 weight ``[out_features, in_features]`` and the decoder layers that carry it."""

    name: str
    group: str
    weight_key: str
    out_features: int
    in_features: int
    layers: tuple[int, ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        _check_positive("out_features", self.out_features)
        _check_positive("in_features", self.in_features)
        if self.group not in GROUPS:
            raise ValueError(f"{self.name}: group must be one of {GROUPS}")
        templated = "{i}" in self.weight_key
        if templated and not self.layers:
            raise ValueError(f"{self.name}: a per-layer key needs layer indices")
        if not templated and self.layers:
            raise ValueError(f"{self.name}: a key without {{i}} is a single instance")
        if any(i < 0 for i in self.layers) or len(set(self.layers)) != len(self.layers):
            raise ValueError(f"{self.name}: layer indices must be unique and non-negative")

    @property
    def count(self) -> int:
        return len(self.layers) if self.layers else 1

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    def keys(self, prefix: str = "") -> tuple[str, ...]:
        """Concrete checkpoint keys, in layer order."""
        if "{i}" not in self.weight_key:
            return (prefix + self.weight_key,)
        return tuple(prefix + self.weight_key.format(i=i) for i in self.layers)

    def gemms(self) -> dict[str, tuple[int, int]]:
        """``(N, K)`` of the three GEMMs, as the det-GEMM kernels see them.

        ``fwd``: ``x[M, in] @ W.T`` -> N = out, K = in. ``dx``: ``dy[M, out] @ W`` -> N = in,
        K = out. ``dw``: ``dy.T @ x`` reduces over the M rows, so its K is the token count
        (reported here as ``0``; it is a batch-dependent reduction by definition).
        """
        return {
            "fwd": (self.out_features, self.in_features),
            "dx": (self.in_features, self.out_features),
            "dw": (self.out_features, 0),
        }


@dataclass(frozen=True)
class FusedProjection:
    """A rollout-side fused GEMM whose column blocks are trainer-side families."""

    name: str
    engine: str
    parts: tuple[str, ...]
    out_features: int
    in_features: int
    note: str = ""


def det_gemm_tree_route(n: int, k: int, *, sm90_compiled: bool, sm_major: int) -> str:
    """Which ``det-gemm-tree`` implementation runs ``[M, K] @ [K, N]`` (independent of M).

    Mirrors ``gemm_dispatch`` / ``launch_sm90`` in csrc/cuda/gemm/det_gemm_kernel.cu. The two
    implementations use different leaf widths (SM90: 32-wide tiles; scalar: mid-split leaves of
    16-32), so they are different byte profiles.
    """
    _check_positive("n", n)
    _check_positive("k", k)
    if (
        sm90_compiled
        and sm_major >= 9
        and n % SM90_BN == 0
        and k % TREE_LEAF == 0
        and k // TREE_LEAF <= SM90_MAX_LEAVES
    ):
        return "sm90"
    return "scalar"


def det_gemm_dw_route(out_features: int, tokens: int, *, sm90_compiled: bool, sm_major: int) -> str:
    """Which kernel ``det_gemm_db_transposed`` runs for a weight gradient over ``tokens`` rows.

    Mirrors csrc/cuda/gemm/det_gemm_kernel.cu: fewer than 32 tokens take the small-K tiled
    kernel; otherwise ``dW = x^T @ dy`` goes through ``gemm_dispatch`` with ``K = tokens``, so
    the SM90 / scalar choice of ``det_gemm_tree_route`` depends on the token count (a multiple
    of 32 and at most 32768 tokens for SM90). Unlike forward and dx, the route of dW is
    therefore a property of the batch, not of the projection shape.
    """
    _check_positive("out_features", out_features)
    _check_positive("tokens", tokens)
    if tokens < TREE_LEAF:
        return "small_k"
    return det_gemm_tree_route(out_features, tokens, sm90_compiled=sm90_compiled, sm_major=sm_major)


def scalar_leaf_widths(k: int) -> tuple[int, ...]:
    """Leaf widths of the scalar path's mid-split tree for a reduction of length ``k``."""
    _check_positive("k", k)
    out: list[int] = []

    def split(lo: int, hi: int) -> None:
        if hi - lo > TREE_LEAF:
            mid = lo + (hi - lo) // 2
            split(lo, mid)
            split(mid, hi)
        else:
            out.append(hi - lo)

    split(0, k)
    return tuple(out)


@dataclass(frozen=True)
class K31DenseProjectionContract:
    families: Mapping[str, ProjectionFamily]
    fused: Mapping[str, FusedProjection]
    excluded: Mapping[str, str]
    checkpoint: str = K31_CHECKPOINT
    profile: str = DENSE_PROJECTION_PROFILE

    def family(self, name: str) -> ProjectionFamily:
        if name in self.excluded:
            raise KeyError(f"{name!r} is not covered by item 09: {self.excluded[name]}")
        return self.families[name]

    def shape_families(self) -> dict[tuple[int, int], tuple[str, ...]]:
        """Distinct ``(out, in)`` weight shapes and the families that share each."""
        table: dict[tuple[int, int], list[str]] = {}
        for f in self.families.values():
            table.setdefault(f.shape, []).append(f.name)
        return {shape: tuple(names) for shape, names in table.items()}


# BF16 linears of the checkpoint owned by other RFC #924 items.
K31_EXCLUDED_PROJECTIONS = MappingProxyType(
    {
        "moe.router_gate": "block_sparse_moe.gate [896, 7168]: FP32 router GEMM (item 20)",
        "attn_res_proj": "self_attention_res_proj / mlp_res_proj [1, 7168]: AttnRes (item 24)",
        "moe.routed_experts": "experts.*.w1/w2/w3: MXFP4 grouped expert GEMM (items 10, 22)",
        "lm_head.selected_logp": "fused selected-token logp over lm_head (item 26)",
    }
)


def _text_config(config: Mapping) -> Mapping:
    if "text_config" not in config:
        return config
    tc = config["text_config"]
    if not isinstance(tc, Mapping):
        raise ValueError("text_config must be a mapping")
    return tc


def _one_based(name: str, values, layers: int) -> tuple[int, ...]:
    if values is None:
        return ()
    values = [int(v) for v in values]
    if any(not 1 <= v <= layers for v in values):
        raise ValueError(f"{name} must be 1-based layer numbers in [1, {layers}]")
    return tuple(sorted(v - 1 for v in values))


def _int(tc: Mapping, key: str) -> int:
    if tc.get(key) is None:
        raise ValueError(f"{key} must be pinned in the config")
    value = tc[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer, got {value!r}")
    return value


def kimi_k31_dense_projection_contract(config: Mapping) -> K31DenseProjectionContract:
    """Build every item-09 projection family from the pinned K3.1 ``config.json``.

    Fails closed on anything the qualification did not cover: tied embeddings, a missing
    dimension, a non-BF16 checkpoint, ``moe_layer_freq != 1``, or KDA and DSA layer lists that do
    not partition the decoder.
    """
    tc = _text_config(config)
    if tc.get("tie_word_embeddings", config.get("tie_word_embeddings", False)):
        raise ValueError("tied embeddings are unqualified: K3.1 has an independent lm_head")
    dtype = next(
        (
            str(src[k])
            for src in (tc, config)
            for k in ("dtype", "torch_dtype")
            if src.get(k) is not None
        ),
        None,
    )
    if dtype is None:
        raise ValueError("the config must pin dtype (no dtype / torch_dtype found)")
    if dtype not in ("bfloat16", "torch.bfloat16"):
        raise ValueError(f"only bfloat16 checkpoints are qualified, got {dtype}")
    if _int(tc, "moe_layer_freq") != 1:
        raise ValueError("moe_layer_freq != 1 is unqualified")

    hidden = _int(tc, "hidden_size")
    layers = _int(tc, "num_hidden_layers")
    vocab = _int(tc, "vocab_size")
    la = tc.get("linear_attn_config") or {}
    dsa = tc.get("dsa_config") or {}
    for key, block in (("linear_attn_config", la), ("dsa_config", dsa)):
        if not isinstance(block, Mapping):
            raise ValueError(f"config.{key} must be a mapping, got {type(block).__name__}")
    kda_layers = _one_based("kda_layers", la.get("kda_layers"), layers)
    mla_layers = _one_based(
        "full_attn_layers", la.get("full_attn_layers") or dsa.get("dsa_layers"), layers
    )
    for name, idx in (("kda_layers", kda_layers), ("full_attn_layers", mla_layers)):
        if len(set(idx)) != len(idx):
            raise ValueError(f"{name} repeats a layer")
    if set(kda_layers) & set(mla_layers) or len(kda_layers) + len(mla_layers) != layers:
        raise ValueError("kda_layers and full_attn_layers must partition the decoder layers")
    first_moe = _int(tc, "first_k_dense_replace")
    if not 0 <= first_moe <= layers:
        raise ValueError(f"first_k_dense_replace={first_moe} outside [0, {layers}]")
    dense_layers = tuple(range(first_moe))
    moe_layers = tuple(range(first_moe, layers))

    kda_heads, kda_dim = _int(la, "num_heads"), _int(la, "head_dim")
    kda_proj = kda_heads * kda_dim
    heads = _int(tc, "num_attention_heads")
    q_lora, kv_lora = _int(tc, "q_lora_rank"), _int(tc, "kv_lora_rank")
    nope, rope, v_dim = (
        _int(tc, "qk_nope_head_dim"),
        _int(tc, "qk_rope_head_dim"),
        _int(tc, "v_head_dim"),
    )
    idx_heads, idx_dim = _int(dsa, "index_num_heads"), _int(dsa, "index_head_dim")
    inter = _int(tc, "intermediate_size")
    shared = _int(tc, "moe_intermediate_size") * _int(tc, "num_shared_experts")
    latent = _int(tc, "routed_expert_hidden_size")

    fams: list[ProjectionFamily] = []

    def add(name, group, key, out, inp, idx, note=""):
        fams.append(ProjectionFamily(name, group, key, out, inp, tuple(idx), note))

    a = "model.layers.{i}.self_attn."
    for p in ("q", "k", "v", "g"):
        add(f"kda.{p}_proj", "kda_attention", a + f"{p}_proj.weight", kda_proj, hidden, kda_layers)
    add("kda.f_a_proj", "kda_attention", a + "f_a_proj.weight", kda_dim, hidden, kda_layers)
    add("kda.f_b_proj", "kda_attention", a + "f_b_proj.weight", kda_proj, kda_dim, kda_layers)
    add("kda.b_proj", "kda_attention", a + "b_proj.weight", kda_heads, hidden, kda_layers)
    add("kda.o_proj", "kda_attention", a + "o_proj.weight", hidden, kda_proj, kda_layers)

    add("mla.q_a_proj", "mla_attention", a + "q_a_proj.weight", q_lora, hidden, mla_layers)
    add(
        "mla.q_b_proj",
        "mla_attention",
        a + "q_b_proj.weight",
        heads * (nope + rope),
        q_lora,
        mla_layers,
    )
    add(
        "mla.kv_a_proj_with_mqa",
        "mla_attention",
        a + "kv_a_proj_with_mqa.weight",
        kv_lora + rope,
        hidden,
        mla_layers,
    )
    add(
        "mla.kv_b_proj",
        "mla_attention",
        a + "kv_b_proj.weight",
        heads * (nope + v_dim),
        kv_lora,
        mla_layers,
    )
    if tc.get("mla_use_output_gate"):
        add("mla.g_proj", "mla_attention", a + "g_proj.weight", heads * v_dim, hidden, mla_layers)
    add("mla.o_proj", "mla_attention", a + "o_proj.weight", hidden, heads * v_dim, mla_layers)

    add(
        "dsa.indexer.wq_b",
        "dsa_indexer",
        a + "indexer.wq_b.weight",
        idx_heads * idx_dim,
        q_lora,
        mla_layers,
    )
    add("dsa.indexer.wk", "dsa_indexer", a + "indexer.wk.weight", idx_dim, hidden, mla_layers)
    add(
        "dsa.indexer.weights_proj",
        "dsa_indexer",
        a + "indexer.weights_proj.weight",
        idx_heads,
        hidden,
        mla_layers,
    )

    m = "model.layers.{i}.mlp."
    if dense_layers:
        add("mlp.gate_proj", "dense_mlp", m + "gate_proj.weight", inter, hidden, dense_layers)
        add("mlp.up_proj", "dense_mlp", m + "up_proj.weight", inter, hidden, dense_layers)
        add("mlp.down_proj", "dense_mlp", m + "down_proj.weight", hidden, inter, dense_layers)

    s = "model.layers.{i}.block_sparse_moe."
    for p in ("gate", "up"):
        add(
            f"shared.{p}_proj",
            "shared_expert",
            s + f"shared_experts.{p}_proj.weight",
            shared,
            hidden,
            moe_layers,
        )
    add(
        "shared.down_proj",
        "shared_expert",
        s + "shared_experts.down_proj.weight",
        hidden,
        shared,
        moe_layers,
    )
    add(
        "moe.routed_expert_down_proj",
        "latent_moe",
        s + "routed_expert_down_proj.weight",
        latent,
        hidden,
        moe_layers,
        "hidden -> routed-expert latent",
    )
    add(
        "moe.routed_expert_up_proj",
        "latent_moe",
        s + "routed_expert_up_proj.weight",
        hidden,
        latent,
        moe_layers,
        "routed-expert latent -> hidden",
    )
    add("lm_head", "lm_head", "lm_head.weight", vocab, hidden, (), "plain logits GEMM")

    by_name = {f.name: f for f in fams}

    def fused(name, parts, note=""):
        ins = {by_name[p].in_features for p in parts}
        if len(ins) != 1:
            raise ValueError(f"{name}: fused parts must share in_features")
        out = sum(by_name[p].out_features for p in parts)
        return name, FusedProjection(name, "sglang", tuple(parts), out, ins.pop(), note)

    fused_list = [
        fused(
            "kda.fused_qkvg_proj",
            ("kda.q_proj", "kda.k_proj", "kda.v_proj", "kda.g_proj"),
            "MergedColumnParallelLinear when the full-rank gate is BF16 (TP=1)",
        ),
        fused(
            "kda.fused_qkv_proj",
            ("kda.q_proj", "kda.k_proj", "kda.v_proj"),
            "MergedColumnParallelLinear when g stays a separate BF16 GEMM",
        ),
        fused(
            "mla.fused_qkv_a_proj_with_mqa",
            ("mla.q_a_proj", "mla.kv_a_proj_with_mqa"),
            "weight loader merges q_a_proj and kv_a_proj_with_mqa",
        ),
        fused(
            "shared.gate_up_proj",
            ("shared.gate_proj", "shared.up_proj"),
            "MergedColumnParallelLinear",
        ),
    ]
    if dense_layers:
        fused_list.append(
            fused(
                "mlp.gate_up_proj", ("mlp.gate_proj", "mlp.up_proj"), "MergedColumnParallelLinear"
            )
        )

    return K31DenseProjectionContract(
        families=MappingProxyType(by_name),
        fused=MappingProxyType(dict(fused_list)),
        excluded=K31_EXCLUDED_PROJECTIONS,
    )


__all__ = [
    "DENSE_PROJECTION_PROFILE",
    "FusedProjection",
    "GROUPS",
    "K31DenseProjectionContract",
    "K31_CHECKPOINT",
    "K31_EXCLUDED_PROJECTIONS",
    "K31_TEXT_PREFIX",
    "NOSPLITK_PAD_OUT",
    "NOSPLITK_PROFILE",
    "ProjectionFamily",
    "SM90_BN",
    "SM90_MAX_LEAVES",
    "TREE_LEAF",
    "TREE_PROFILE",
    "det_gemm_dw_route",
    "det_gemm_tree_route",
    "k31_pinned_config",
    "kimi_k31_dense_projection_contract",
    "scalar_leaf_widths",
]
