# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Qwen4 runtime topology, head-sharding, and GDN/QSA/PLE cache validators."""

from __future__ import annotations

from rl_engine.runtime.provenance.qwen4.common import (
    _HEX64_RE,
    CACHE_DEVICE_MISMATCH,
    CACHE_OCCUPANCY_MISSING,
    GDN_CACHE_INCOMPLETE,
    GDN_KEY_HEADS,
    GDN_VALUE_HEADS,
    HEAD_SHARDING_MISMATCH,
    NVFP4_PACKED_BYTES,
    NVFP4_ROW_BYTES,
    NVFP4_SCALE_BYTES,
    OPERATOR_QUANT_RECIPE_MISMATCH,
    OPERATOR_QUANT_RECIPE_UNKNOWN,
    PLE_CACHE_INCOMPLETE,
    PLE_LAYER_ID,
    PLE_NOT_FROZEN,
    PLE_PLACEMENT_MISMATCH,
    PLE_SHARD_COUNT,
    PLE_SHARD_MISMATCH,
    PROFILE_UNSUPPORTED_V1,
    QSA_CACHE_INCOMPLETE,
    QSA_HEAD_DIM,
    QSA_INDEXER_KV_HEADS,
    QSA_INDEXER_QUERY_HEADS,
    QSA_KV_HEADS,
    QSA_QUERY_HEADS,
    TENSOR_OBSERVATION_UNVERIFIED,
    TOPOLOGY_MEMBERSHIP,
    TOPOLOGY_SP_LAYOUT,
    TOPOLOGY_TRANSPORT,
    _add_issue,
    _norm_transport,
)
from rl_engine.runtime.provenance.qwen4.schema import (
    PAGED_QSA_LAYOUTS,
    TRAINING_QSA_LAYOUTS,
    GDNCacheReadback,
    PLECacheReadback,
    QSACacheReadback,
)
from rl_engine.runtime.provenance.readback import (
    TOPOLOGY_AXES,
    HeadShardingReadback,
    RuntimeProvenanceIssue,
    RuntimeTopologyReadback,
    TensorObservation,
    canonical_sp_layout_sha256,
    is_valid_namespaced_recipe_id,
    validate_kv_recipe_id,
)

_GDN_VALUE_HEADS_PER_KEY_HEAD = GDN_VALUE_HEADS // GDN_KEY_HEADS


def _active_group_product(topology: RuntimeTopologyReadback) -> int:
    product = 1
    for axis in ("tp", "sp"):
        size = topology.groups[axis].size
        if size > 1:
            product *= size
    return product


def _expected_axis(topology: RuntimeTopologyReadback) -> str:
    tp_active = topology.groups["tp"].size > 1
    sp_active = topology.groups["sp"].size > 1
    if tp_active and sp_active:
        return "tp_sp"
    if tp_active:
        return "tp"
    if sp_active:
        return "sp"
    return "none"


def _validate_topology(
    topology: RuntimeTopologyReadback, issues: list[RuntimeProvenanceIssue]
) -> None:
    if topology.rank >= topology.world_size:
        _add_issue(
            issues,
            TOPOLOGY_MEMBERSHIP,
            "topology.rank",
            "rank must be smaller than world_size",
        )
    if not topology.distributed_initialized:
        if topology.world_size != 1 or topology.rank != 0:
            _add_issue(
                issues,
                TOPOLOGY_MEMBERSHIP,
                "topology.world_size",
                "uninitialized topology must record world_size=1 rank=0",
            )
        for axis in TOPOLOGY_AXES:
            item = topology.groups[axis]
            if item.transport == "none":
                if item.size != 1 or item.rank != 0 or item.members:
                    _add_issue(
                        issues,
                        TOPOLOGY_MEMBERSHIP,
                        f"topology.groups.{axis}",
                        "sentinel axis must be size=1 rank=0 members=[]",
                    )
            else:
                _add_issue(
                    issues,
                    TOPOLOGY_TRANSPORT,
                    f"topology.groups.{axis}.transport",
                    "uninitialized topology axes must use sentinel transport 'none'",
                )
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"topology.groups.{axis}.members",
                    "uninitialized topology axes must have empty members",
                )
        sp_size = topology.groups["sp"].size
        if sp_size > 1:
            if topology.sp_layout is None:
                _add_issue(
                    issues,
                    TOPOLOGY_SP_LAYOUT,
                    "topology.sp_layout",
                    "SP>1 requires sp_layout readback",
                )
        elif topology.sp_layout is not None:
            _add_issue(
                issues,
                TOPOLOGY_SP_LAYOUT,
                "topology.sp_layout",
                "SP==1 requires sp_layout None",
            )
        return
    if topology.world_size > 1 and all(
        topology.groups[axis].transport == "none"
        and not topology.groups[axis].members
        and topology.groups[axis].size == 1
        and topology.groups[axis].rank == 0
        for axis in TOPOLOGY_AXES
    ):
        _add_issue(
            issues,
            TOPOLOGY_MEMBERSHIP,
            "topology.groups",
            "initialized world_size>1 requires at least one explicit group",
        )
    for axis in TOPOLOGY_AXES:
        item = topology.groups[axis]
        path = f"topology.groups.{axis}"
        if item.transport == "none" or not item.members:
            if item.transport == "none":
                if item.size != 1 or item.rank != 0 or item.members:
                    _add_issue(
                        issues,
                        TOPOLOGY_MEMBERSHIP,
                        path,
                        "sentinel axis must be exact {size:1,rank:0,transport:'none',members:[]}",
                    )
                else:
                    continue
            else:
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"{path}.members",
                    "explicit group requires non-empty members",
                )
            if item.transport == "none":
                continue
        normalized = _norm_transport(item.transport)
        if not normalized or normalized == "none":
            _add_issue(
                issues,
                TOPOLOGY_TRANSPORT,
                f"{path}.transport",
                "explicit group requires a real non-empty backend",
            )
        else:
            if item.size < 1 or item.size > topology.world_size:
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"{path}.size",
                    "axis size must be in [1, world_size]",
                )
            if item.rank < 0 or item.rank >= item.size:
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"{path}.rank",
                    "axis rank must be in [0, size)",
                )
            if len(item.members) != item.size:
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"{path}.members",
                    "member count must equal axis size",
                )
            if len(set(item.members)) != len(item.members) or any(
                member < 0 or member >= topology.world_size for member in item.members
            ):
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"{path}.members",
                    "members must be unique global ranks in [0, world_size)",
                )
            elif 0 <= item.rank < len(item.members) and item.members[item.rank] != topology.rank:
                _add_issue(
                    issues,
                    TOPOLOGY_MEMBERSHIP,
                    f"{path}.members",
                    "members must be in group-rank order with members[rank] == global rank",
                )
            if item.size > 1:
                allowed = {"nccl"} if topology.platform == "cuda" else {"nccl", "rccl"}
                if normalized not in allowed:
                    _add_issue(
                        issues,
                        TOPOLOGY_TRANSPORT,
                        f"{path}.transport",
                        f"transport {item.transport!r} not allowed for {topology.platform} size>1",
                    )
            elif normalized in {"none"} or not normalized:
                _add_issue(
                    issues,
                    TOPOLOGY_TRANSPORT,
                    f"{path}.transport",
                    "explicit group transport must be real",
                )
    tp = topology.groups["tp"]
    sp = topology.groups["sp"]
    if tp.size > 1 and sp.size > 1:
        if topology.world_size % (tp.size * sp.size) != 0:
            _add_issue(
                issues,
                TOPOLOGY_MEMBERSHIP,
                "topology.groups",
                "world_size must be divisible by tp_size * sp_size",
            )
        if set(tp.members) & set(sp.members) != {topology.rank}:
            _add_issue(
                issues,
                TOPOLOGY_MEMBERSHIP,
                "topology.groups",
                "TP and SP groups must intersect only at the current rank",
            )
    cp = topology.groups["cp"]
    if sp.size > 1 and cp.size > 1:
        _add_issue(
            issues,
            PROFILE_UNSUPPORTED_V1,
            "topology.groups",
            "simultaneous SP>1 and CP>1 is unsupported in v1",
        )
    layout = topology.sp_layout
    if sp.size > 1:
        if layout is None:
            _add_issue(
                issues,
                TOPOLOGY_SP_LAYOUT,
                "topology.sp_layout",
                "SP>1 requires sp_layout",
            )
        else:
            if layout.sp_size != sp.size or layout.sp_rank != sp.rank:
                _add_issue(
                    issues,
                    TOPOLOGY_SP_LAYOUT,
                    "topology.sp_layout",
                    "sp_layout sp_size/sp_rank must match topology SP axis",
                )
            if layout.total_tokens <= 0:
                _add_issue(
                    issues,
                    TOPOLOGY_SP_LAYOUT,
                    "topology.sp_layout.total_tokens",
                    "total_tokens must be positive",
                )
            lengths = layout.shard_lengths
            if (
                len(lengths) != layout.sp_size
                or any(length < 0 for length in lengths)
                or sum(lengths) != layout.total_tokens
            ):
                _add_issue(
                    issues,
                    TOPOLOGY_SP_LAYOUT,
                    "topology.sp_layout.shard_lengths",
                    "shard lengths must be nonnegative, length sp_size, and sum to total_tokens",
                )
            if 0 <= layout.sp_rank < len(lengths):
                expected_start = sum(lengths[: layout.sp_rank])
                if layout.local_token_start != expected_start or layout.local_token_end != (
                    expected_start + lengths[layout.sp_rank]
                ):
                    _add_issue(
                        issues,
                        TOPOLOGY_SP_LAYOUT,
                        "topology.sp_layout",
                        "local_token_start/end must be cumulative shard range",
                    )
            digest = layout.cross_rank_sha256
            if (
                not isinstance(digest, str)
                or _HEX64_RE.fullmatch(digest) is None
                or len(set(digest)) == 1
            ):
                _add_issue(
                    issues,
                    TOPOLOGY_SP_LAYOUT,
                    "topology.sp_layout.cross_rank_sha256",
                    "cross_rank_sha256 must be a non-placeholder sha256 digest",
                )
            else:
                expected_digest = canonical_sp_layout_sha256(topology)
                if digest != expected_digest:
                    _add_issue(
                        issues,
                        TOPOLOGY_SP_LAYOUT,
                        "topology.sp_layout.cross_rank_sha256",
                        "cross_rank_sha256 must match topology ordered sp membership payload",
                    )
    elif layout is not None:
        _add_issue(
            issues,
            TOPOLOGY_SP_LAYOUT,
            "topology.sp_layout",
            "SP==1 requires sp_layout None",
        )


def _validate_head_sharding(
    head: HeadShardingReadback,
    *,
    path: str,
    official_full: int,
    topology: RuntimeTopologyReadback,
    issues: list[RuntimeProvenanceIssue],
) -> int:
    expected_axis = _expected_axis(topology)
    G = _active_group_product(topology)
    if head.full_heads != official_full:
        _add_issue(
            issues,
            HEAD_SHARDING_MISMATCH,
            f"{path}.full_heads",
            f"expected official full_heads={official_full}, got {head.full_heads}",
        )
    if head.axis != expected_axis:
        _add_issue(
            issues,
            HEAD_SHARDING_MISMATCH,
            f"{path}.axis",
            f"active topology axes require axis={expected_axis!r}, got {head.axis!r}",
        )
    R = head.replication_factor
    if R <= 0 or G % R != 0:
        _add_issue(
            issues,
            HEAD_SHARDING_MISMATCH,
            f"{path}.replication_factor",
            "replication_factor must be a positive divisor of active head shard count",
        )
        shard_index = None
        expected_local = None
    else:
        S = G // R
        if S <= 0 or head.full_heads % S != 0:
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{path}.local_heads",
                "full_heads must be divisible by the non-replicated shard count",
            )
            expected_local = None
        else:
            expected_local = head.full_heads // S
            if head.local_heads != expected_local:
                _add_issue(
                    issues,
                    HEAD_SHARDING_MISMATCH,
                    f"{path}.local_heads",
                    f"expected local_heads={expected_local}, got {head.local_heads}",
                )
        if expected_axis == "tp_sp":
            linear_rank = topology.groups["tp"].rank + (
                topology.groups["tp"].size * topology.groups["sp"].rank
            )
        elif expected_axis == "tp":
            linear_rank = topology.groups["tp"].rank
        elif expected_axis == "sp":
            linear_rank = topology.groups["sp"].rank
        else:
            linear_rank = 0
        shard_index = linear_rank // R
    if shard_index is not None and expected_local is not None:
        if len(head.local_head_ids) != head.local_heads:
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{path}.local_head_ids",
                "local_head_ids length must equal local_heads",
            )
        expected_ids = tuple(
            range(shard_index * expected_local, (shard_index + 1) * expected_local)
        )
        if tuple(head.local_head_ids) != expected_ids:
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{path}.local_head_ids",
                f"local_head_ids must be contiguous shard slice {expected_ids}",
            )
    return G


def _validate_cache_observation(
    obs: TensorObservation,
    obs_path: str,
    expected_device: str,
    issues: list[RuntimeProvenanceIssue],
    *,
    require_contiguous: bool,
    contiguous_message: str,
) -> None:
    if obs.storage_kind != "live":
        _add_issue(
            issues,
            TENSOR_OBSERVATION_UNVERIFIED,
            f"{obs_path}.storage_kind",
            "metadata-only TensorObservation is not strict-valid",
        )
    if obs.device != expected_device:
        _add_issue(
            issues,
            CACHE_DEVICE_MISMATCH,
            f"{obs_path}.device",
            f"expected device {expected_device}, got {obs.device}",
        )
    if require_contiguous and not obs.is_contiguous:
        _add_issue(
            issues,
            CACHE_DEVICE_MISMATCH,
            f"{obs_path}.is_contiguous",
            contiguous_message,
        )


def _validate_gdn_cache(
    cache: GDNCacheReadback, topology: RuntimeTopologyReadback, issues: list[RuntimeProvenanceIssue]
) -> None:
    expected_device = f"cuda:{topology.device_index}"
    if not cache.complete:
        _add_issue(
            issues,
            GDN_CACHE_INCOMPLETE,
            "gdn_cache",
            f"GDN cache incomplete; missing layers {list(cache.missing_layer_ids)}",
        )
    for index, layer in enumerate(cache.layers):
        base = f"gdn_cache.layers[{index}]"
        _validate_head_sharding(
            layer.key_heads,
            path=f"{base}.key_heads",
            official_full=GDN_KEY_HEADS,
            topology=topology,
            issues=issues,
        )
        _validate_head_sharding(
            layer.value_heads,
            path=f"{base}.value_heads",
            official_full=GDN_VALUE_HEADS,
            topology=topology,
            issues=issues,
        )
        ratio = _GDN_VALUE_HEADS_PER_KEY_HEAD
        if layer.value_heads.local_heads != ratio * layer.key_heads.local_heads:
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{base}.value_heads.local_heads",
                f"GDN local_value_heads must equal {ratio} * local_key_heads",
            )
        key_ids = set(layer.key_heads.local_head_ids)
        value_ids = set(layer.value_heads.local_head_ids)
        if any((value // ratio) not in key_ids for value in value_ids):
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{base}.value_heads.local_head_ids",
                "every local GDN value head must map to a local key head",
            )
        if any(ratio * key not in value_ids or ratio * key + 1 not in value_ids for key in key_ids):
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{base}.key_heads.local_head_ids",
                "every local GDN key head must have both paired value heads local",
            )
        if layer.conv_channel_order != "q_k_v":
            _add_issue(
                issues,
                PROFILE_UNSUPPORTED_V1,
                f"{base}.conv_channel_order",
                "v1 strict supports only q_k_v GDN conv channel order",
            )
        for field_name, obs in (
            ("conv_state", layer.conv_state),
            ("recurrent_state", layer.recurrent_state),
        ):
            obs_path = f"{base}.{field_name}"
            _validate_cache_observation(
                obs,
                obs_path,
                expected_device,
                issues,
                require_contiguous=True,
                contiguous_message="GDN cache tensors must be contiguous",
            )
        slots = layer.active_slots
        if (
            slots is None
            or list(slots) != sorted(set(slots))
            or any(slot < 0 or slot >= layer.slots for slot in slots)
        ):
            _add_issue(
                issues,
                CACHE_OCCUPANCY_MISSING,
                f"{base}.active_slots",
                "GDN active_slots must be observed, sorted, unique, and in [0, slots)",
            )


def _validate_qsa_cache(
    cache: QSACacheReadback, topology: RuntimeTopologyReadback, issues: list[RuntimeProvenanceIssue]
) -> None:
    expected_device = f"cuda:{topology.device_index}"
    if not cache.complete:
        _add_issue(
            issues,
            QSA_CACHE_INCOMPLETE,
            "qsa_cache",
            f"QSA cache incomplete; missing layers {list(cache.missing_layer_ids)}",
        )
    for index, layer in enumerate(cache.layers):
        base = f"qsa_cache.layers[{index}]"
        G = _active_group_product(topology)
        _validate_head_sharding(
            layer.query_heads,
            path=f"{base}.query_heads",
            official_full=QSA_QUERY_HEADS,
            topology=topology,
            issues=issues,
        )
        _validate_head_sharding(
            layer.kv_heads,
            path=f"{base}.kv_heads",
            official_full=QSA_KV_HEADS,
            topology=topology,
            issues=issues,
        )
        _validate_head_sharding(
            layer.indexer_query_heads,
            path=f"{base}.indexer_query_heads",
            official_full=QSA_INDEXER_QUERY_HEADS,
            topology=topology,
            issues=issues,
        )
        _validate_head_sharding(
            layer.indexer_kv_heads,
            path=f"{base}.indexer_kv_heads",
            official_full=QSA_INDEXER_KV_HEADS,
            topology=topology,
            issues=issues,
        )
        # QSA attention Q/KV GQA alignment.
        kv_ids = set(layer.kv_heads.local_head_ids)
        required_kv = {
            q // (QSA_QUERY_HEADS // QSA_KV_HEADS) for q in layer.query_heads.local_head_ids
        }
        if any(group not in kv_ids for group in required_kv):
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{base}.kv_heads.local_head_ids",
                "local QSA query heads require their GQA KV group heads local",
            )
        extra_kv = kv_ids - required_kv
        if extra_kv and layer.kv_heads.replication_factor != G:
            _add_issue(
                issues,
                HEAD_SHARDING_MISMATCH,
                f"{base}.kv_heads.local_head_ids",
                "extra replicated KV heads require full KV replication (R == G)",
            )
        if topology.groups["sp"].size > 1:
            for field_name, head in (
                ("indexer_query_heads", layer.indexer_query_heads),
                ("indexer_kv_heads", layer.indexer_kv_heads),
            ):
                if head.replication_factor != G:
                    _add_issue(
                        issues,
                        PROFILE_UNSUPPORTED_V1,
                        f"{base}.{field_name}.replication_factor",
                        "SP-sharded QSA indexer heads are unsupported in v1",
                    )
        if layer.kv_cache_dtype == "nvfp4":
            if not validate_kv_recipe_id(layer.quant_scale_rounding_id):
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_UNKNOWN,
                    f"{base}.quant_scale_rounding_id",
                    "QSA cache quant_scale_rounding_id is malformed or placeholder/reference",
                )
        if layer.indexer_cache_dtype == "fp8":
            if not is_valid_namespaced_recipe_id(layer.indexer_quant_rounding_id):
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_UNKNOWN,
                    f"{base}.indexer_quant_rounding_id",
                    "FP8 indexer recipe ID is malformed or placeholder/reference",
                )
            else:
                _add_issue(
                    issues,
                    PROFILE_UNSUPPORTED_V1,
                    f"{base}.indexer_cache_dtype",
                    "FP8 QSA indexer is recorded but unsupported in v1 strict",
                )
        if layer.kv_cache_layout == "vllm_nvfp4_paged_row":
            assert layer.page_size is not None and layer.num_pages is not None
            expected = (
                layer.num_pages,
                layer.page_size,
                layer.kv_heads.local_heads,
                NVFP4_ROW_BYTES,
            )
            for field_name, obs in (
                ("kv_tensors[0]", layer.kv_tensors[0]),
                ("kv_tensors[1]", layer.kv_tensors[1]),
            ):
                if obs.dtype != "uint8" or obs.shape != expected:
                    _add_issue(
                        issues,
                        OPERATOR_QUANT_RECIPE_MISMATCH,
                        f"{base}.{field_name}",
                        f"paged NVFP4 KV tensor must be uint8 {expected}",
                    )
            if layer.kv_tensors[0].device != layer.kv_tensors[1].device:
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_MISMATCH,
                    f"{base}.kv_tensors",
                    "paged NVFP4 K/V observations must share a device",
                )
        elif layer.kv_cache_layout == "training_fp4_roundtrip":
            k, v = layer.kv_tensors
            if k.shape != v.shape or k.device != v.device:
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_MISMATCH,
                    f"{base}.kv_tensors",
                    "training FP4 K/V must have identical shape and device",
                )
            for obs_index, obs in enumerate((k, v)):
                if obs.dtype not in ("bfloat16", "float16", "float32"):
                    _add_issue(
                        issues,
                        OPERATOR_QUANT_RECIPE_MISMATCH,
                        f"{base}.kv_tensors[{obs_index}].dtype",
                        "training FP4 dequantized dtype must be bfloat16/float16/float32",
                    )
            leading: tuple[int, ...] = ()
            if len(k.shape) == 3 and layer.kv_axis_order == "tokens_kvheads_head":
                valid_shape = (
                    k.shape[1] == layer.kv_heads.local_heads and k.shape[2] == QSA_HEAD_DIM
                )
                leading = k.shape[:2]
            elif len(k.shape) == 4 and layer.kv_axis_order == "batch_kvheads_seq_head":
                valid_shape = (
                    k.shape[1] == layer.kv_heads.local_heads and k.shape[3] == QSA_HEAD_DIM
                )
                leading = k.shape[:3]
            else:
                valid_shape = False
                leading = ()
            if not valid_shape:
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_MISMATCH,
                    f"{base}.kv_tensors",
                    "training FP4 K/V shape does not match axis order/kv heads",
                )
            packed = layer.kv_packed
            scales = layer.kv_scales
            if (packed is None) != (scales is None):
                _add_issue(
                    issues,
                    OPERATOR_QUANT_RECIPE_MISMATCH,
                    f"{base}.kv_packed",
                    "kv_packed and kv_scales must be both present or both None",
                )
            elif packed is not None and scales is not None:
                for obs in packed:
                    if (
                        obs.dtype != "uint8"
                        or len(obs.shape) != len(leading) + 1
                        or obs.shape[:-1] != leading
                        or obs.shape[-1] != NVFP4_PACKED_BYTES
                    ):
                        _add_issue(
                            issues,
                            OPERATOR_QUANT_RECIPE_MISMATCH,
                            f"{base}.kv_packed",
                            "packed KV must be uint8 with leading shape + "
                            f"[{NVFP4_PACKED_BYTES}]",
                        )
                for obs in scales:
                    if (
                        obs.dtype not in ("float8_e4m3fn", "uint8")
                        or len(obs.shape) != len(leading) + 1
                        or obs.shape[:-1] != leading
                        or obs.shape[-1] != NVFP4_SCALE_BYTES
                    ):
                        _add_issue(
                            issues,
                            OPERATOR_QUANT_RECIPE_MISMATCH,
                            f"{base}.kv_scales",
                            "KV scales must be e4m3fn/uint8 with leading shape + "
                            f"[{NVFP4_SCALE_BYTES}]",
                        )
                if packed[0].shape != packed[1].shape or packed[0].device != packed[1].device:
                    _add_issue(
                        issues,
                        OPERATOR_QUANT_RECIPE_MISMATCH,
                        f"{base}.kv_packed",
                        "packed K/V observations must match shape and device",
                    )
                if scales[0].shape != scales[1].shape or scales[0].device != scales[1].device:
                    _add_issue(
                        issues,
                        OPERATOR_QUANT_RECIPE_MISMATCH,
                        f"{base}.kv_scales",
                        "scale K/V observations must match shape and device",
                    )
            for obs_index, obs in enumerate((k, v)):
                if obs.dtype in ("float16", "float32"):
                    _add_issue(
                        issues,
                        PROFILE_UNSUPPORTED_V1,
                        f"{base}.kv_tensors[{obs_index}].dtype",
                        "FP16/FP32 training_fp4_roundtrip dequantized tensors unsupported in v1",
                    )
        # Tensor observations metadata/device/contiguity checks.
        observations: list[tuple[str, TensorObservation]] = []
        observations.append(("kv_tensors[0]", layer.kv_tensors[0]))
        observations.append(("kv_tensors[1]", layer.kv_tensors[1]))
        if layer.kv_packed is not None:
            observations.extend(
                [("kv_packed[0]", layer.kv_packed[0]), ("kv_packed[1]", layer.kv_packed[1])]
            )
        if layer.kv_scales is not None:
            observations.extend(
                [("kv_scales[0]", layer.kv_scales[0]), ("kv_scales[1]", layer.kv_scales[1])]
            )
        if layer.indexer_cache is not None:
            observations.append(("indexer_cache", layer.indexer_cache))
        training_kv = layer.kv_cache_layout in TRAINING_QSA_LAYOUTS
        for field_name, obs in observations:
            obs_path = f"{base}.{field_name}"
            _validate_cache_observation(
                obs,
                obs_path,
                expected_device,
                issues,
                require_contiguous=training_kv,
                contiguous_message="training QSA/indexer tensors must be contiguous",
            )
        if layer.kv_cache_layout in PAGED_QSA_LAYOUTS and layer.used_pages is None:
            _add_issue(
                issues,
                CACHE_OCCUPANCY_MISSING,
                f"{base}.used_pages",
                "paged QSA cache requires observed used_pages",
            )


def _validate_ple_cache(
    cache: PLECacheReadback, topology: RuntimeTopologyReadback, issues: list[RuntimeProvenanceIssue]
) -> None:
    expected_device = f"cuda:{topology.device_index}"
    if not cache.complete or len(cache.layers) != 1:
        _add_issue(
            issues,
            PLE_CACHE_INCOMPLETE,
            "ple_cache",
            f"PLE cache must contain layer {PLE_LAYER_ID}",
        )
        if not cache.layers:
            return
    layer = cache.layers[0]
    base = "ple_cache.layers[0]"
    if not layer.frozen:
        _add_issue(issues, PLE_NOT_FROZEN, f"{base}.frozen", "PLE table must be frozen")
    ple_axis = topology.groups["ple"]
    if ple_axis.size > 1:
        if layer.placement != "ple_parallel":
            _add_issue(
                issues,
                PLE_PLACEMENT_MISMATCH,
                f"{base}.placement",
                "PLE group size>1 requires placement ple_parallel",
            )
        if layer.shard_count != ple_axis.size or layer.shard_index != ple_axis.rank:
            _add_issue(
                issues,
                PLE_SHARD_MISMATCH,
                f"{base}.shard_count",
                "ple_parallel shard_count/shard_index must match topology ple group",
            )
    else:
        if layer.shard_count != 1 or layer.shard_index != 0:
            _add_issue(
                issues,
                PLE_SHARD_MISMATCH,
                f"{base}.shard_count",
                "PLE group size 1 requires shard_count=1 shard_index=0",
            )
    if layer.placement == "pinned_host":
        if (
            layer.table is None
            or layer.table_metadata_source != "loaded_tensor"
            or layer.table.device != "cpu"
        ):
            _add_issue(
                issues,
                PLE_PLACEMENT_MISMATCH,
                f"{base}.placement",
                "pinned_host requires CPU loaded_tensor table",
            )
    elif layer.placement == "ple_parallel":
        if layer.table is None or layer.table_metadata_source != "loaded_tensor":
            _add_issue(
                issues,
                PLE_PLACEMENT_MISMATCH,
                f"{base}.placement",
                "ple_parallel requires loaded_tensor table",
            )
        elif layer.table.device != expected_device:
            _add_issue(
                issues,
                PLE_PLACEMENT_MISMATCH,
                f"{base}.table.device",
                f"ple_parallel table must live on {expected_device}",
            )
        if PLE_SHARD_COUNT % layer.shard_count != 0:
            _add_issue(
                issues,
                PLE_SHARD_MISMATCH,
                f"{base}.shard_count",
                f"PLE shard_count must divide {PLE_SHARD_COUNT}",
            )
    elif layer.placement == "safetensors_stream":
        if layer.table is not None or layer.table_metadata_source not in (
            "safetensors_header",
            "loader_state",
        ):
            _add_issue(
                issues,
                PLE_PLACEMENT_MISMATCH,
                f"{base}.placement",
                "safetensors_stream requires table None and header/loader_state source",
            )
    if layer.storage_dtype == "fp8":
        if not is_valid_namespaced_recipe_id(layer.storage_quant_rounding_id):
            _add_issue(
                issues,
                OPERATOR_QUANT_RECIPE_UNKNOWN,
                f"{base}.storage_quant_rounding_id",
                "FP8 PLE recipe ID is malformed or placeholder/reference",
            )
        else:
            _add_issue(
                issues,
                PROFILE_UNSUPPORTED_V1,
                f"{base}.storage_dtype",
                "FP8 PLE storage is recorded but unsupported in v1 strict",
            )
    # conv_state device/metadata/contiguity
    conv = layer.conv_state
    if conv.storage_kind != "live":
        _add_issue(
            issues,
            TENSOR_OBSERVATION_UNVERIFIED,
            f"{base}.conv_state.storage_kind",
            "metadata-only TensorObservation is not strict-valid",
        )
    if conv.device != expected_device:
        _add_issue(
            issues,
            CACHE_DEVICE_MISMATCH,
            f"{base}.conv_state.device",
            f"expected device {expected_device}, got {conv.device}",
        )
    if not conv.is_contiguous:
        _add_issue(
            issues,
            CACHE_DEVICE_MISMATCH,
            f"{base}.conv_state.is_contiguous",
            "PLE conv_state must be contiguous",
        )
    if layer.table is not None:
        table = layer.table
        if table.storage_kind != "live":
            _add_issue(
                issues,
                TENSOR_OBSERVATION_UNVERIFIED,
                f"{base}.table.storage_kind",
                "metadata-only TensorObservation is not strict-valid",
            )
        if not table.is_contiguous:
            _add_issue(
                issues,
                CACHE_DEVICE_MISMATCH,
                f"{base}.table.is_contiguous",
                "PLE table must be contiguous",
            )
    slots = layer.active_slots
    if (
        slots is None
        or list(slots) != sorted(set(slots))
        or any(slot < 0 or slot >= layer.slots for slot in slots)
    ):
        _add_issue(
            issues,
            CACHE_OCCUPANCY_MISSING,
            f"{base}.active_slots",
            "PLE active_slots must be observed, sorted, unique, and in [0, slots)",
        )
