# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Exact capacity planner for moonshotai/Kimi-K3.1-Pro (~1.56 TB checkpoint).

Computes exact parameter counts, MXFP4/BF16 checkpoint bytes, per-GPU HBM/host
residency under TP/EP/PP/CP and CPU offload, LoRA trainable parameters, AdamW
optimizer state budgets, KDA+DSA state cache footprints, and per-update
adapter-only sync traffic across target cluster topologies.
"""

from __future__ import annotations

from dataclasses import dataclass

KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED: tuple[int, ...] = (
    4,
    8,
    12,
    16,
    20,
    24,
    28,
    32,
    36,
    40,
    44,
    48,
    52,
    56,
    60,
    64,
    68,
    72,
    76,
    80,
    84,
    88,
    92,
    93,
)

KIMI_K31_OFFICIAL_KDA_LAYERS_1BASED: tuple[int, ...] = tuple(
    i for i in range(1, 94) if i not in KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED
)


@dataclass(frozen=True)
class KimiK31Spec:
    """Official moonshotai/Kimi-K3.1-Pro architectural dimensions."""

    num_hidden_layers: int = 93
    num_kda_layers: int = 69
    num_dsa_layers: int = 24
    first_k_dense_replace: int = 1
    hidden_size: int = 7168
    vocab_size: int = 163840
    dense_intermediate_size: int = 33792
    routed_expert_hidden_size: int = 3584
    moe_intermediate_size: int = 3072
    num_experts: int = 896
    num_experts_per_token: int = 16
    num_shared_experts: int = 2
    num_attention_heads: int = 96
    kda_head_dim: int = 128
    kda_conv_kernel: int = 4
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    dsa_index_num_heads: int = 32
    dsa_index_head_dim: int = 128
    dsa_index_topk: int = 2048
    attn_res_block_size: int = 12
    mxfp4_group_size: int = 32
    # MoonViT-V2 (401M vision tower + patchmergerv2 projector)
    vision_num_layers: int = 27
    vision_hidden_size: int = 1024
    vision_qkv_hidden_size: int = 1536
    vision_intermediate_size: int = 4096
    vision_patch_size: int = 14

    @property
    def num_moe_layers(self) -> int:
        return self.num_hidden_layers - self.first_k_dense_replace

    @property
    def num_attn_res_blocks(self) -> int:
        return (self.num_hidden_layers + self.attn_res_block_size - 1) // self.attn_res_block_size


@dataclass(frozen=True)
class CheckpointFootprint:
    """Exact checkpoint parameter counts and byte breakdown."""

    mxfp4_routed_params: int
    mxfp4_codes_bytes: int
    mxfp4_scales_bytes: int
    bf16_embedding_lmhead_bytes: int
    bf16_dense_mlp_bytes: int
    bf16_shared_expert_bytes: int
    bf16_latent_router_bytes: int
    bf16_kda_attn_bytes: int
    bf16_dsa_attn_bytes: int
    bf16_norm_attnres_bytes: int
    bf16_vision_bytes: int

    @property
    def total_mxfp4_bytes(self) -> int:
        return self.mxfp4_codes_bytes + self.mxfp4_scales_bytes

    @property
    def total_bf16_bytes(self) -> int:
        return (
            self.bf16_embedding_lmhead_bytes
            + self.bf16_dense_mlp_bytes
            + self.bf16_shared_expert_bytes
            + self.bf16_latent_router_bytes
            + self.bf16_kda_attn_bytes
            + self.bf16_dsa_attn_bytes
            + self.bf16_norm_attnres_bytes
            + self.bf16_vision_bytes
        )

    @property
    def total_bytes(self) -> int:
        return self.total_mxfp4_bytes + self.total_bf16_bytes

    @property
    def total_tb_decimal(self) -> float:
        return self.total_bytes / 1e12

    @property
    def total_gib(self) -> float:
        return self.total_bytes / float(1024**3)


@dataclass(frozen=True)
class LoRASyncBudget:
    """Trainable LoRA parameter, optimizer, and per-update sync traffic budget."""

    rank: int
    include_routed_experts: bool
    attention_lora_params: int
    dense_shared_lora_params: int
    routed_expert_lora_params: int

    @property
    def total_lora_params(self) -> int:
        return (
            self.attention_lora_params
            + self.dense_shared_lora_params
            + self.routed_expert_lora_params
        )

    @property
    def lora_weights_bf16_bytes(self) -> int:
        return self.total_lora_params * 2

    @property
    def lora_grads_bf16_bytes(self) -> int:
        return self.total_lora_params * 2

    @property
    def adamw_fp32_state_bytes(self) -> int:
        # FP32 master copy (4B) + first moment m (4B) + second moment v (4B)
        return self.total_lora_params * 12

    @property
    def adapter_sync_payload_bytes(self) -> int:
        return self.lora_weights_bf16_bytes

    def estimated_sync_ms(self, link_gbps: float) -> float:
        if link_gbps <= 0.0:
            raise ValueError(f"link_gbps must be positive, got {link_gbps}")
        return (self.adapter_sync_payload_bytes / (link_gbps * 1e9)) * 1e3


@dataclass(frozen=True)
class TopologyConfig:
    """Cluster hardware and parallelism topology for capacity planning."""

    name: str
    num_nodes: int
    gpus_per_node: int
    hbm_per_gpu_gib: float
    host_ram_per_node_gib: float
    tp: int
    ep: int
    pp: int
    cp: int = 1
    lora_rank: int = 16
    include_routed_expert_lora: bool = True
    cpu_offload_optimizer: bool = False
    cpu_offload_frozen_base: bool = False
    seq_len: int = 8192
    micro_batch_size: int = 1
    num_layers_override: int | None = None
    interconnect_gbps: float = 400.0
    activation_checkpointing: bool = True

    @property
    def total_gpus(self) -> int:
        return self.num_nodes * self.gpus_per_node


@dataclass(frozen=True)
class CapacityPlan:
    """Per-GPU and per-node capacity audit result."""

    topology: TopologyConfig
    footprint: CheckpointFootprint
    lora_budget: LoRASyncBudget
    per_gpu_base_mxfp4_gib: float
    per_gpu_base_bf16_gib: float
    per_gpu_lora_weights_gib: float
    per_gpu_lora_grads_gib: float
    per_gpu_optimizer_hbm_gib: float
    per_gpu_hybrid_cache_gib: float
    per_gpu_activations_gib: float
    per_gpu_total_hbm_gib: float
    per_gpu_headroom_gib: float
    per_node_host_offload_gib: float
    sync_payload_gib: float
    estimated_sync_ms: float
    feasible: bool
    reasons: tuple[str, ...]


def compute_checkpoint_footprint(
    spec: KimiK31Spec = KimiK31Spec(),
    *,
    num_layers_override: int | None = None,
    include_vision: bool = True,
) -> CheckpointFootprint:
    """Compute exact checkpoint parameter counts and byte breakdown."""
    if num_layers_override is not None:
        if num_layers_override <= 0 or num_layers_override > spec.num_hidden_layers:
            raise ValueError(
                f"num_layers_override must be in [1, {spec.num_hidden_layers}], "
                f"got {num_layers_override}"
            )
        n_layers = num_layers_override
        n_dsa = sum(1 for x in KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED if x <= n_layers)
        n_kda = n_layers - n_dsa
    else:
        n_layers = spec.num_hidden_layers
        n_kda = spec.num_kda_layers
        n_dsa = spec.num_dsa_layers

    n_dense = min(spec.first_k_dense_replace, n_layers)
    n_moe = max(n_layers - n_dense, 0)

    # Routed experts: 3 projections (w1 gate, w3 up, w2 down) of [3584, 3072] in MXFP4
    routed_params_per_layer = (
        spec.num_experts * 3 * spec.routed_expert_hidden_size * spec.moe_intermediate_size
    )
    mxfp4_routed_params = n_moe * routed_params_per_layer
    mxfp4_codes_bytes = mxfp4_routed_params // 2
    mxfp4_scales_bytes = mxfp4_routed_params // spec.mxfp4_group_size

    # Embeddings + untied LM head (BF16)
    bf16_embedding_lmhead_bytes = 2 * spec.vocab_size * spec.hidden_size * 2

    # Dense layer 0 MLP: gate, up, down [7168, 33792] (BF16)
    bf16_dense_mlp_bytes = n_dense * 3 * spec.hidden_size * spec.dense_intermediate_size * 2

    # Shared experts: 2 shared experts x 3 projections [7168, 3072] (BF16)
    bf16_shared_expert_bytes = (
        n_moe * spec.num_shared_experts * 3 * spec.hidden_size * spec.moe_intermediate_size * 2
    )

    # Latent projections (7168 <-> 3584) + sigmoid router gate (7168 -> 896) + bias (BF16)
    latent_params_per_layer = (
        2 * spec.hidden_size * spec.routed_expert_hidden_size
        + spec.hidden_size * spec.num_experts
        + spec.num_experts
    )
    bf16_latent_router_bytes = n_moe * latent_params_per_layer * 2

    # KDA attention: q/k/v/g/o projections (96 * 128 = 12288) + short conv + decay params
    kda_proj = spec.num_attention_heads * spec.kda_head_dim
    # q, k, v, full-rank gate (f_a + f_b / g), o_proj
    kda_params_per_layer = (
        4 * spec.hidden_size * kda_proj  # q, k, v, o
        + 2 * spec.hidden_size * kda_proj  # gate + beta/alpha low/full-rank projections
        + 3 * kda_proj * spec.kda_conv_kernel  # short depthwise conv q/k/v
        + 2 * spec.num_attention_heads  # A_log + dt_bias
    )
    bf16_kda_attn_bytes = n_kda * kda_params_per_layer * 2

    # Gated MLA + 32-head DSA indexer (BF16)
    q_full_dim = spec.num_attention_heads * (spec.qk_nope_head_dim + spec.qk_rope_head_dim)
    kv_up_dim = spec.num_attention_heads * (spec.qk_nope_head_dim + spec.v_head_dim)
    v_total_dim = spec.num_attention_heads * spec.v_head_dim
    idx_dim = spec.dsa_index_num_heads * spec.dsa_index_head_dim
    dsa_params_per_layer = (
        spec.hidden_size * spec.q_lora_rank  # q_a_proj
        + spec.q_lora_rank * q_full_dim  # q_b_proj
        + spec.hidden_size * (spec.kv_lora_rank + spec.qk_rope_head_dim)  # kv_a_proj
        + spec.kv_lora_rank * kv_up_dim  # kv_b_proj
        + v_total_dim * spec.hidden_size  # o_proj
        + spec.hidden_size * v_total_dim  # mla output gate
        + spec.hidden_size * idx_dim  # indexer q_proj
        + spec.hidden_size * spec.dsa_index_head_dim  # indexer k_proj
        + spec.hidden_size * spec.dsa_index_num_heads  # indexer head weights
    )
    bf16_dsa_attn_bytes = n_dsa * dsa_params_per_layer * 2

    # Norms + AttnRes block queries (2 per layer + final norm)
    norm_params = (n_layers * 6 + 1) * spec.hidden_size
    bf16_norm_attnres_bytes = norm_params * 2

    # MoonViT-V2 vision tower (27L, 1024d, 4096 FFN) + patchmergerv2 projector (~401M params)
    if include_vision:
        vt_layer_params = (
            spec.vision_hidden_size * spec.vision_qkv_hidden_size * 3
            + spec.vision_qkv_hidden_size * spec.vision_hidden_size
            + 2 * spec.vision_hidden_size * spec.vision_intermediate_size
            + 2 * spec.vision_hidden_size
        )
        # Patch embed (3 * 14 * 14 * 1024) + 27 blocks + 2x2 merge projector (4096 -> 7168)
        vision_params = (
            3 * spec.vision_patch_size * spec.vision_patch_size * spec.vision_hidden_size
            + spec.vision_num_layers * vt_layer_params
            + (4 * spec.vision_hidden_size) * spec.hidden_size
            + spec.hidden_size * spec.hidden_size
        )
        bf16_vision_bytes = vision_params * 2
    else:
        bf16_vision_bytes = 0

    return CheckpointFootprint(
        mxfp4_routed_params=mxfp4_routed_params,
        mxfp4_codes_bytes=mxfp4_codes_bytes,
        mxfp4_scales_bytes=mxfp4_scales_bytes,
        bf16_embedding_lmhead_bytes=bf16_embedding_lmhead_bytes,
        bf16_dense_mlp_bytes=bf16_dense_mlp_bytes,
        bf16_shared_expert_bytes=bf16_shared_expert_bytes,
        bf16_latent_router_bytes=bf16_latent_router_bytes,
        bf16_kda_attn_bytes=bf16_kda_attn_bytes,
        bf16_dsa_attn_bytes=bf16_dsa_attn_bytes,
        bf16_norm_attnres_bytes=bf16_norm_attnres_bytes,
        bf16_vision_bytes=bf16_vision_bytes,
    )


def compute_lora_sync_budget(
    spec: KimiK31Spec = KimiK31Spec(),
    *,
    rank: int = 16,
    include_routed_experts: bool = True,
    num_layers_override: int | None = None,
) -> LoRASyncBudget:
    """Compute exact all-linear + 896-expert routed LoRA parameter and sync budget."""
    if rank <= 0:
        raise ValueError(f"rank must be positive, got {rank}")
    if num_layers_override is not None:
        n_layers = num_layers_override
        n_dsa = sum(1 for x in KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED if x <= n_layers)
        n_kda = n_layers - n_dsa
    else:
        n_layers = spec.num_hidden_layers
        n_kda = spec.num_kda_layers
        n_dsa = spec.num_dsa_layers

    n_dense = min(spec.first_k_dense_replace, n_layers)
    n_moe = max(n_layers - n_dense, 0)

    def _lora(in_f: int, out_f: int) -> int:
        return rank * (in_f + out_f)

    # KDA attention LoRA (q, k, v, g, o)
    kda_proj = spec.num_attention_heads * spec.kda_head_dim
    kda_lora_per_layer = 5 * _lora(spec.hidden_size, kda_proj)

    # Gated MLA LoRA (q_a, q_b, kv_a, kv_b, gate, o)
    q_full = spec.num_attention_heads * (spec.qk_nope_head_dim + spec.qk_rope_head_dim)
    kv_up = spec.num_attention_heads * (spec.qk_nope_head_dim + spec.v_head_dim)
    v_tot = spec.num_attention_heads * spec.v_head_dim
    dsa_lora_per_layer = (
        _lora(spec.hidden_size, spec.q_lora_rank)
        + _lora(spec.q_lora_rank, q_full)
        + _lora(spec.hidden_size, spec.kv_lora_rank + spec.qk_rope_head_dim)
        + _lora(spec.kv_lora_rank, kv_up)
        + _lora(spec.hidden_size, v_tot)
        + _lora(v_tot, spec.hidden_size)
    )
    attention_lora_params = n_kda * kda_lora_per_layer + n_dsa * dsa_lora_per_layer

    # Dense-0 MLP + shared experts + latent projections
    dense_lora = n_dense * 3 * _lora(spec.hidden_size, spec.dense_intermediate_size)
    shared_lora = (
        n_moe * spec.num_shared_experts * 3 * _lora(spec.hidden_size, spec.moe_intermediate_size)
    )
    latent_lora = n_moe * 2 * _lora(spec.hidden_size, spec.routed_expert_hidden_size)
    dense_shared_lora_params = dense_lora + shared_lora + latent_lora

    # 896 routed experts (gate/up/down in latent space 3584 <-> 3072)
    if include_routed_experts:
        routed_lora_per_layer = (
            spec.num_experts * 3 * _lora(spec.routed_expert_hidden_size, spec.moe_intermediate_size)
        )
        routed_expert_lora_params = n_moe * routed_lora_per_layer
    else:
        routed_expert_lora_params = 0

    return LoRASyncBudget(
        rank=rank,
        include_routed_experts=include_routed_experts,
        attention_lora_params=attention_lora_params,
        dense_shared_lora_params=dense_shared_lora_params,
        routed_expert_lora_params=routed_expert_lora_params,
    )


def plan_k31_capacity(
    topology: TopologyConfig,
    spec: KimiK31Spec = KimiK31Spec(),
    *,
    include_vision: bool = False,
) -> CapacityPlan:
    """Compute per-GPU HBM/host capacity plan and fail-closed feasibility checks."""
    reasons: list[str] = []
    if topology.tp <= 0 or topology.ep <= 0 or topology.pp <= 0 or topology.cp <= 0:
        raise ValueError("tp, ep, pp, cp must all be positive")

    if spec.num_experts % topology.ep != 0:
        reasons.append(f"num_experts={spec.num_experts} not divisible by ep={topology.ep}")
    if spec.num_attention_heads % topology.tp != 0:
        reasons.append(
            f"num_attention_heads={spec.num_attention_heads} not divisible by tp={topology.tp}"
        )
    if topology.tp * topology.pp * topology.cp > topology.total_gpus:
        reasons.append(
            f"tp*pp*cp={topology.tp * topology.pp * topology.cp} > "
            f"total_gpus={topology.total_gpus}"
        )
    if topology.ep * topology.pp > topology.total_gpus:
        reasons.append(f"ep*pp={topology.ep * topology.pp} > total_gpus={topology.total_gpus}")

    footprint = compute_checkpoint_footprint(
        spec,
        num_layers_override=topology.num_layers_override,
        include_vision=include_vision,
    )
    lora_budget = compute_lora_sync_budget(
        spec,
        rank=topology.lora_rank,
        include_routed_experts=topology.include_routed_expert_lora,
        num_layers_override=topology.num_layers_override,
    )

    gib = float(1024**3)
    # Routed MXFP4 base weights are sharded across EP * PP
    mxfp4_shard_bytes = footprint.total_mxfp4_bytes / float(topology.ep * topology.pp)
    # Non-MoE BF16 base weights are sharded across TP * PP
    bf16_shard_bytes = footprint.total_bf16_bytes / float(topology.tp * topology.pp)

    if topology.cpu_offload_frozen_base:
        per_gpu_base_mxfp4_gib = 0.0
        host_base_bytes_per_gpu = mxfp4_shard_bytes
    else:
        per_gpu_base_mxfp4_gib = mxfp4_shard_bytes / gib
        host_base_bytes_per_gpu = 0.0
    per_gpu_base_bf16_gib = bf16_shard_bytes / gib

    # LoRA weights + grads sharded: non-routed across TP*PP, routed across EP*PP
    non_routed_lora_params = (
        lora_budget.attention_lora_params + lora_budget.dense_shared_lora_params
    )
    per_gpu_lora_params = non_routed_lora_params / float(
        topology.tp * topology.pp
    ) + lora_budget.routed_expert_lora_params / float(topology.ep * topology.pp)
    per_gpu_lora_weights_gib = (per_gpu_lora_params * 2.0) / gib
    per_gpu_lora_grads_gib = (per_gpu_lora_params * 2.0) / gib

    # Optimizer states (12 B/param) sharded across DP * TP/EP * PP
    dp_non_routed = max(topology.total_gpus // (topology.tp * topology.pp * topology.cp), 1)
    dp_routed = max(topology.total_gpus // (topology.ep * topology.pp), 1)
    opt_bytes_per_gpu = 12.0 * (
        non_routed_lora_params / float(topology.tp * topology.pp * dp_non_routed)
        + lora_budget.routed_expert_lora_params / float(topology.ep * topology.pp * dp_routed)
    )
    if topology.cpu_offload_optimizer:
        per_gpu_optimizer_hbm_gib = 0.0
        host_opt_bytes_per_gpu = opt_bytes_per_gpu
    else:
        per_gpu_optimizer_hbm_gib = opt_bytes_per_gpu / gib
        host_opt_bytes_per_gpu = 0.0

    # KDA recurrent state (FP32: [B, H/tp, D, D]) + conv + DSA latent KV + FP8 index cache
    n_layers = topology.num_layers_override or spec.num_hidden_layers
    n_dsa = sum(1 for x in KIMI_K31_OFFICIAL_DSA_LAYERS_1BASED if x <= n_layers)
    n_kda = n_layers - n_dsa
    local_kda_layers = n_kda / float(topology.pp)
    local_dsa_layers = n_dsa / float(topology.pp)
    local_heads = spec.num_attention_heads / float(topology.tp)
    local_seq = topology.seq_len / float(topology.cp)

    kda_state_bytes = (
        local_kda_layers
        * topology.micro_batch_size
        * (
            local_heads * spec.kda_head_dim * spec.kda_head_dim * 4.0  # FP32 recurrent state
            + 3.0 * local_heads * spec.kda_head_dim * spec.kda_conv_kernel * 2.0  # BF16 conv
        )
    )
    dsa_cache_bytes = (
        local_dsa_layers
        * topology.micro_batch_size
        * local_seq
        * (
            (spec.kv_lora_rank + spec.qk_rope_head_dim) * 2.0  # BF16 latent KV
            + spec.dsa_index_head_dim * 1.0  # FP8 index key
            + 4.0  # FP32 index scale
        )
    )
    per_gpu_hybrid_cache_gib = (kda_state_bytes + dsa_cache_bytes) / gib

    # Activation working set (checkpointed per layer vs uncheckpointed)
    layers_live = (
        max(n_layers / float(topology.pp), 1.0) if not topology.activation_checkpointing else 2.0
    )
    # ~10 hidden-sized BF16 buffers per live layer + AttnRes block history (12 slots)
    act_bytes = (
        topology.micro_batch_size
        * local_seq
        * (spec.hidden_size / float(topology.tp))
        * 2.0
        * (layers_live * 10.0 + spec.attn_res_block_size)
    )
    per_gpu_activations_gib = act_bytes / gib

    per_gpu_total_hbm_gib = (
        per_gpu_base_mxfp4_gib
        + per_gpu_base_bf16_gib
        + per_gpu_lora_weights_gib
        + per_gpu_lora_grads_gib
        + per_gpu_optimizer_hbm_gib
        + per_gpu_hybrid_cache_gib
        + per_gpu_activations_gib
    )
    per_gpu_headroom_gib = topology.hbm_per_gpu_gib - per_gpu_total_hbm_gib
    per_node_host_offload_gib = (
        (host_base_bytes_per_gpu + host_opt_bytes_per_gpu) * topology.gpus_per_node / gib
    )

    if per_gpu_headroom_gib < 8.0:
        reasons.append(
            f"insufficient HBM headroom ({per_gpu_headroom_gib:.2f} GiB < 8.00 GiB safety margin)"
        )
    if per_node_host_offload_gib > topology.host_ram_per_node_gib * 0.85:
        reasons.append(
            f"host offload ({per_node_host_offload_gib:.1f} GiB) exceeds 85% of "
            f"{topology.host_ram_per_node_gib:.1f} GiB node RAM"
        )

    sync_payload_gib = lora_budget.adapter_sync_payload_bytes / gib
    est_sync_ms = lora_budget.estimated_sync_ms(topology.interconnect_gbps)

    return CapacityPlan(
        topology=topology,
        footprint=footprint,
        lora_budget=lora_budget,
        per_gpu_base_mxfp4_gib=per_gpu_base_mxfp4_gib,
        per_gpu_base_bf16_gib=per_gpu_base_bf16_gib,
        per_gpu_lora_weights_gib=per_gpu_lora_weights_gib,
        per_gpu_lora_grads_gib=per_gpu_lora_grads_gib,
        per_gpu_optimizer_hbm_gib=per_gpu_optimizer_hbm_gib,
        per_gpu_hybrid_cache_gib=per_gpu_hybrid_cache_gib,
        per_gpu_activations_gib=per_gpu_activations_gib,
        per_gpu_total_hbm_gib=per_gpu_total_hbm_gib,
        per_gpu_headroom_gib=per_gpu_headroom_gib,
        per_node_host_offload_gib=per_node_host_offload_gib,
        sync_payload_gib=sync_payload_gib,
        estimated_sync_ms=est_sync_ms,
        feasible=(len(reasons) == 0),
        reasons=tuple(reasons),
    )


def default_hardware_matrix() -> list[CapacityPlan]:
    """Reference cluster matrix for Phase A full 93L and single-H20 reduced fixtures."""
    topologies = [
        TopologyConfig(
            name="1xH20-96GB (4L fixture)",
            num_nodes=1,
            gpus_per_node=1,
            hbm_per_gpu_gib=96.0,
            host_ram_per_node_gib=256.0,
            tp=1,
            ep=1,
            pp=1,
            lora_rank=16,
            seq_len=4096,
            num_layers_override=4,
            interconnect_gbps=900.0,
        ),
        TopologyConfig(
            name="1xH20-96GB (13L AttnRes fixture, offload)",
            num_nodes=1,
            gpus_per_node=1,
            hbm_per_gpu_gib=96.0,
            host_ram_per_node_gib=512.0,
            tp=1,
            ep=1,
            pp=1,
            lora_rank=16,
            cpu_offload_frozen_base=True,
            cpu_offload_optimizer=True,
            seq_len=4096,
            num_layers_override=13,
            interconnect_gbps=900.0,
        ),
        TopologyConfig(
            name="16xH200-141GB (93L EP16 TP4)",
            num_nodes=2,
            gpus_per_node=8,
            hbm_per_gpu_gib=141.0,
            host_ram_per_node_gib=2048.0,
            tp=4,
            ep=16,
            pp=1,
            lora_rank=16,
            cpu_offload_optimizer=True,
            seq_len=8192,
            interconnect_gbps=400.0,
        ),
        TopologyConfig(
            name="32xH200-141GB (93L EP32 TP4)",
            num_nodes=4,
            gpus_per_node=8,
            hbm_per_gpu_gib=141.0,
            host_ram_per_node_gib=2048.0,
            tp=4,
            ep=32,
            pp=1,
            lora_rank=16,
            cpu_offload_optimizer=False,
            seq_len=8192,
            interconnect_gbps=400.0,
        ),
        TopologyConfig(
            name="32xH200-141GB (93L EP16 PP2 TP4)",
            num_nodes=4,
            gpus_per_node=8,
            hbm_per_gpu_gib=141.0,
            host_ram_per_node_gib=2048.0,
            tp=4,
            ep=16,
            pp=2,
            lora_rank=16,
            cpu_offload_optimizer=False,
            seq_len=16384,
            interconnect_gbps=400.0,
        ),
        TopologyConfig(
            name="16xMI355X-288GB (93L EP16 TP4)",
            num_nodes=2,
            gpus_per_node=8,
            hbm_per_gpu_gib=288.0,
            host_ram_per_node_gib=2048.0,
            tp=4,
            ep=16,
            pp=1,
            lora_rank=16,
            cpu_offload_optimizer=False,
            seq_len=8192,
            interconnect_gbps=400.0,
        ),
    ]
    return [plan_k31_capacity(t) for t in topologies]
