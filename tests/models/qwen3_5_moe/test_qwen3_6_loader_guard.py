from __future__ import annotations

from collections import Counter
from dataclasses import replace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from rl_engine.models.qwen3_5_moe import (
    LoadExactlyOnceGuard,
    LoadPolicy,
    Qwen3_5MoeSpec,
    WeightLoadError,
    build_hybrid_topology,
    verify_checkpoint_mapping,
)
from rl_engine.validation.fixtures.qwen3_6_layout import LAYER_PREFIX
from tests.models.qwen3_5_moe._synthetic import build_synthetic_test_checkpoint


@pytest.fixture(scope="module")
def topology():
    return build_hybrid_topology(Qwen3_5MoeSpec.from_manifest())


def _hf_meta(topology, expert_format="fused"):
    return {
        key: (shape, "float32" if key.endswith(".A_log") else "bfloat16")
        for key, shape in topology.expected_hf_shapes(expert_format=expert_format).items()
    }


@pytest.mark.parametrize(
    "engine,fuse_shared",
    [("hf", False), ("megatron", False), ("sglang", False), ("sglang", True)],
)
@pytest.mark.parametrize("expert_format,count", [("fused", 693), ("unfused", 31333)])
def test_full_40_layer_meta_passes(topology, engine, fuse_shared, expert_format, count):
    policy = LoadPolicy(expert_format=expert_format, sglang_fuse_shared_expert=fuse_shared)
    guard = LoadExactlyOnceGuard(topology, target_engine=engine, policy=policy)
    shapes = guard.expected_source_shapes()
    assert (
        len(shapes)
        == {
            "hf": count,
            "megatron": 633 if expert_format == "fused" else 21033,
            "sglang": 493 if fuse_shared else 573,
        }[engine]
    )
    meta = {
        key: (shape, "float32" if key.endswith(".A_log") else "bfloat16")
        for key, shape in shapes.items()
    }
    if engine == "sglang":
        prefix = "model.layers."
        assert shapes[f"{prefix}0.linear_attn.in_proj_qkvz.weight"] == (12288, 2048)
        assert shapes[f"{prefix}0.linear_attn.in_proj_ba.weight"] == (64, 2048)
        assert shapes[f"{prefix}3.qkv_proj.weight"] == (9216, 2048)
        assert shapes[f"{prefix}0.mlp.experts.w13_weight"] == (
            256 + fuse_shared,
            1024,
            2048,
        )
        assert shapes[f"{prefix}0.mlp.experts.w2_weight"] == (
            256 + fuse_shared,
            2048,
            512,
        )
    report = verify_checkpoint_mapping(meta, topology, target_engine=engine, policy=policy)
    assert report.loaded_count == report.expected_count == count
    assert report.per_layer_loaded == Counter(
        {
            i: (15 if i % 4 == 3 else 18) + (766 if expert_format == "unfused" else 0)
            for i in range(40)
        }
    )
    assert report.routed_expert_slots_loaded == dict.fromkeys(range(40), 256)
    assert report.shared_expert_gates_loaded == tuple(range(40))


@pytest.mark.parametrize(
    "key",
    [
        "lm_head.weight",
        f"{LAYER_PREFIX}0.linear_attn.A_log",
        f"{LAYER_PREFIX}3.self_attn.q_norm.weight",
        f"{LAYER_PREFIX}39.mlp.shared_expert_gate.weight",
        f"{LAYER_PREFIX}17.mlp.gate.weight",
        f"{LAYER_PREFIX}12.mlp.shared_expert.down_proj.weight",
    ],
)
def test_missing_tensor_fails(topology, key):
    meta = _hf_meta(topology)
    del meta[key]
    with pytest.raises(WeightLoadError, match="missing") as error:
        verify_checkpoint_mapping(meta, topology)
    assert key in str(error.value)


@pytest.mark.parametrize(
    "key",
    [
        f"{LAYER_PREFIX}0.self_attn.q_proj.weight",
        f"{LAYER_PREFIX}3.linear_attn.in_proj_qkv.weight",
    ],
)
def test_wrong_layer_kind_fails(topology, key):
    with pytest.raises(WeightLoadError, match="layer kind mismatch"):
        LoadExactlyOnceGuard(topology, target_engine="hf").record(key, shape=(), dtype="bfloat16")


def test_unknown_key_and_wrong_metadata_fail_without_consuming_slot(topology):
    guard = LoadExactlyOnceGuard(topology, target_engine="hf")
    with pytest.raises(WeightLoadError, match="unexpected"):
        guard.record("something.weight", shape=(), dtype="bfloat16")
    key = f"{LAYER_PREFIX}0.linear_attn.A_log"
    with pytest.raises(WeightLoadError, match="shape"):
        guard.record(key, shape=(16,), dtype="float32")
    with pytest.raises(WeightLoadError, match="dtype"):
        guard.record(key, shape=(32,), dtype="bfloat16")
    guard.record(key, shape=(32,), dtype="float32")
    with pytest.raises(WeightLoadError, match="duplicate"):
        guard.record(key, shape=(32,), dtype="float32")
    relaxed = LoadExactlyOnceGuard(
        topology, target_engine="hf", policy=LoadPolicy(enforce_dtype=False)
    )
    with pytest.raises(WeightLoadError, match="dtype"):
        relaxed.record(key, shape=(32,), dtype="bfloat16")


def test_packed_qkv_subkeys_are_independent_and_atomic(topology):
    guard = LoadExactlyOnceGuard(topology, target_engine="sglang")
    packed = "model.layers.3.qkv_proj.weight"
    guard.record(packed, shape=(8192, 2048), dtype="BF16", shard_id="q")
    with pytest.raises(WeightLoadError, match="duplicate"):
        guard.record(packed, shape=(8192, 2048), dtype="BF16", shard_id="q")
    with pytest.raises(WeightLoadError, match="duplicate"):
        guard.record(packed, shape=(9216, 2048), dtype="BF16")
    for name, shape in guard.expected_source_shapes().items():
        if name != packed:
            guard.record(
                name,
                shape=shape,
                dtype="float32" if name.endswith(".A_log") else "BF16",
            )
    guard.record(packed, shape=(512, 2048), dtype="BF16", shard_id="k")
    with pytest.raises(WeightLoadError, match="v_proj"):
        guard.finalize()
    guard.record(packed, shape=(512, 2048), dtype="BF16", shard_id="v")
    assert guard.finalize().loaded_count == 693


@pytest.mark.parametrize("expert_format", ["fused", "unfused"])
def test_expert_slots_and_fusion_double_load(topology, expert_format):
    policy = LoadPolicy(expert_format=expert_format, sglang_fuse_shared_expert=True)
    key = "model.layers.0.mlp.experts.w13_weight"
    guard = LoadExactlyOnceGuard(topology, target_engine="sglang", policy=policy)
    guard.record(key, expert_id=0, shard_id="w1", shape=(512, 2048), dtype="bfloat16")
    with pytest.raises(WeightLoadError, match="duplicate"):
        guard.record(key, expert_id=0, shard_id="w1", shape=(512, 2048), dtype="bfloat16")
    guard.record(key, expert_id=256, shard_id="w1", shape=(512, 2048), dtype="bfloat16")
    with pytest.raises(WeightLoadError, match="shared expert double load"):
        guard.record(
            "model.layers.0.mlp.shared_expert.gate_up_proj.weight",
            shape=(1024, 2048),
            dtype="bfloat16",
        )
    with pytest.raises(WeightLoadError, match="unexpected"):
        guard.record(key, expert_id=257, shape=(1024, 2048), dtype="bfloat16")
    with pytest.raises(WeightLoadError, match="missing"):
        guard.finalize()


@pytest.mark.parametrize("expert_format", ["fused", "unfused"])
def test_last_expert_half_is_required_before_finalize(topology, expert_format):
    policy = LoadPolicy(expert_format=expert_format, sglang_fuse_shared_expert=True)
    guard = LoadExactlyOnceGuard(topology, target_engine="sglang", policy=policy)
    expert_group = "model.layers.39.mlp.experts.w13_weight"
    for name, shape in guard.expected_source_shapes().items():
        if name != expert_group:
            guard.record(name, shape=shape, dtype="F32" if name.endswith(".A_log") else "BF16")
    guard.record(expert_group, shard_id="w1", shape=(257, 512, 2048), dtype="BF16")
    for expert in range(256):
        guard.record(
            expert_group,
            expert_id=expert,
            shard_id="w3",
            shape=(512, 2048),
            dtype="BF16",
        )
    with pytest.raises(WeightLoadError, match="shared_expert.up_proj"):
        guard.finalize()
    guard.record(expert_group, expert_id=256, shard_id="w3", shape=(512, 2048), dtype="BF16")
    assert guard.finalize().routed_expert_slots_loaded[39] == 256


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("mtp", "mtp"),
        ("mtp.fc.weight", "mtp"),
        ("model.visual.blocks.0.weight", "visual"),
    ],
)
def test_extension_keys_rejected_or_reported(topology, key, reason):
    meta = _hf_meta(topology)
    meta[key] = ((1,), "BF16")
    meta["model.rotary_emb.inv_freq"] = ((1,), "F32")
    meta["model.weight_layout_version"] = ((1,), "I64")
    with pytest.raises(WeightLoadError, match=reason):
        verify_checkpoint_mapping(meta, topology)
    policy = LoadPolicy(allow_mtp=True, allow_visual=True)
    report = verify_checkpoint_mapping(meta, topology, policy=policy)
    assert report.excluded_keys == {
        reason: (key,),
        "derived_buffer": ("model.rotary_emb.inv_freq",),
        "layout_marker": ("model.weight_layout_version",),
    }
    assert report.loaded_count == 693


def test_task8_four_layer_safetensors_end_to_end(tmp_path):
    root, path = build_synthetic_test_checkpoint(tmp_path / "source", layers=4)
    spec = Qwen3_5MoeSpec.from_manifest(path, allow_synthetic_scaled=True)
    topology = build_hybrid_topology(spec)
    policy = LoadPolicy(require_full_layers=False)

    def header(paths):
        metadata = {}
        for path in paths:
            with safe_open(path, framework="pt", device="cpu") as file:
                for key in file.keys():
                    if key in topology.expected_hf_shapes():
                        entry = file.get_slice(key)
                        assert key not in metadata
                        metadata[key] = (tuple(entry.get_shape()), entry.get_dtype())
        return metadata

    shards = sorted(root.glob("*.safetensors"))
    meta = header(shards)
    assert len(meta) == 72
    with pytest.raises(WeightLoadError, match="40"):
        verify_checkpoint_mapping(meta, topology)
    with pytest.raises(WeightLoadError, match="A_log.*dtype"):
        verify_checkpoint_mapping(meta, topology, policy=policy)
    normalized = {}
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as file:
            for name in file.keys():
                if name in meta:
                    weight = file.get_tensor(name)
                    normalized[name] = (
                        weight.to(torch.float32) if name.endswith(".A_log") else weight
                    )
    corrected = tmp_path / "text_with_fp32_a_log.safetensors"
    save_file(normalized, corrected)
    report = verify_checkpoint_mapping(header([corrected]), topology, policy=policy)
    assert report.loaded_count == 72
    assert report.per_layer_loaded == {0: 18, 1: 18, 2: 18, 3: 15}
    assert report.routed_expert_slots_loaded == dict.fromkeys(range(4), 4)
    assert report.shared_expert_gates_loaded == (0, 1, 2, 3)


@pytest.mark.parametrize(
    ("projection", "shard_id", "shape"),
    [
        ("in_proj_qkv", (0, 1, 2), (8192, 2048)),
        ("in_proj_z", 3, (4096, 2048)),
        ("in_proj_b", 0, (32, 2048)),
        ("in_proj_a", 1, (32, 2048)),
    ],
)
def test_megatron_gdn_rejects_sglang_shards(topology, projection, shard_id, shape):
    guard = LoadExactlyOnceGuard(topology, target_engine="megatron")
    name = f"module.module.decoder.layers.0.self_attention.linear_attn.{projection}.weight"
    with pytest.raises(WeightLoadError, match="unexpected"):
        guard.record(name, shape=shape, dtype="BF16", shard_id=shard_id)
    guard.record(name, shape=shape, dtype="BF16")


@pytest.mark.parametrize(
    ("policy_dtype", "input_dtype"),
    [
        ("BF16", "BF16"),
        ("BF16", "bfloat16"),
        ("BF16", "torch.bfloat16"),
        ("BF16", "bf16"),
        ("F16", "fp16"),
        ("torch.float32", "f32"),
    ],
)
def test_guard_normalizes_policy_and_source_dtypes(topology, policy_dtype, input_dtype):
    guard = LoadExactlyOnceGuard(
        topology, target_engine="hf", policy=LoadPolicy(expected_base_dtype=policy_dtype)
    )
    guard.record("lm_head.weight", shape=(248320, 2048), dtype=input_dtype)
    a_log = f"{LAYER_PREFIX}0.linear_attn.A_log"
    with pytest.raises(WeightLoadError, match="expected float32"):
        guard.record(a_log, shape=(32,), dtype="bf16")
    guard.record(a_log, shape=(32,), dtype="fp32")


@pytest.mark.parametrize(
    ("name", "selectors"),
    [
        ("model.layers.0.mlp.experts.w13_weight", {"expert_id": False, "shard_id": "w1"}),
        ("model.layers.0.mlp.shared_expert.gate_up_proj.weight", {"shard_id": True}),
        ("model.layers.0.linear_attn.in_proj_qkvz.weight", {"shard_id": (False, 1, 2)}),
    ],
)
def test_guard_rejects_bool_slot_ids(topology, name, selectors):
    shape = (8192, 2048) if name.endswith("in_proj_qkvz.weight") else (512, 2048)
    guard = LoadExactlyOnceGuard(topology, target_engine="sglang")
    with pytest.raises(WeightLoadError, match="boolean"):
        guard.record(name, shape=shape, dtype="BF16", **selectors)


def test_megatron_requires_every_packed_subslot(topology):
    guard = LoadExactlyOnceGuard(
        topology, target_engine="megatron", policy=LoadPolicy(expert_format="unfused")
    )
    layer = "module.module.decoder.layers.3"
    partial = {
        f"{layer}.self_attention.linear_qkv.weight": ("q", (8192, 2048)),
        f"{layer}.mlp.shared_experts.linear_fc1.weight": (0, (512, 2048)),
        f"{layer}.mlp.experts.linear_fc1.weight255": ("w1", (512, 2048)),
    }
    for name, shape in guard.expected_source_shapes().items():
        if name not in partial:
            guard.record(name, shape=shape, dtype="F32" if name.endswith(".A_log") else "BF16")
    for name, (shard, shape) in partial.items():
        guard.record(name, shape=shape, dtype="BF16", shard_id=shard)
        with pytest.raises(WeightLoadError, match="duplicate"):
            guard.record(name, shape=shape, dtype="BF16", shard_id=shard)
    with pytest.raises(WeightLoadError, match="missing 4 tensors") as failure:
        guard.finalize()
    for suffix in (
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "shared_expert.up_proj.weight",
        "experts.255.up_proj.weight",
    ):
        assert suffix in str(failure.value)
    for name, shard, shape in [
        (f"{layer}.self_attention.linear_qkv.weight", "k", (512, 2048)),
        (f"{layer}.self_attention.linear_qkv.weight", "v", (512, 2048)),
        (f"{layer}.mlp.shared_experts.linear_fc1.weight", 1, (512, 2048)),
        (f"{layer}.mlp.experts.linear_fc1.weight255", "w3", (512, 2048)),
    ]:
        guard.record(name, shape=shape, dtype="BF16", shard_id=shard)
    assert guard.finalize().loaded_count == 31333


def test_unfused_checkpoint_rejects_one_missing_expert(topology):
    policy = LoadPolicy(expert_format="unfused")
    missing = f"{LAYER_PREFIX}39.mlp.experts.255."
    meta = {
        name: data
        for name, data in _hf_meta(topology, "unfused").items()
        if not name.startswith(missing)
    }
    with pytest.raises(WeightLoadError, match="missing 3 tensors") as failure:
        verify_checkpoint_mapping(meta, topology, policy=policy)
    for projection in ("gate_proj", "up_proj", "down_proj"):
        assert f"{missing}{projection}.weight" in str(failure.value)


def test_sglang_nonfusion_rejects_virtual_expert(topology):
    guard = LoadExactlyOnceGuard(topology, target_engine="sglang")
    with pytest.raises(WeightLoadError, match="unexpected"):
        guard.record(
            "model.layers.0.mlp.experts.w13_weight",
            shape=(512, 2048),
            dtype="BF16",
            expert_id=256,
            shard_id="w1",
        )


def test_guard_rejects_unknown_target_engine(topology):
    with pytest.raises(WeightLoadError, match="Unknown target engine"):
        LoadExactlyOnceGuard(topology, target_engine="invalid")


def test_sglang_fusion_rejects_different_expert_widths(topology):
    spec = replace(topology.spec, shared_expert_intermediate_size=1024)
    mismatched = build_hybrid_topology(spec)
    policy = LoadPolicy(require_full_layers=False, sglang_fuse_shared_expert=True)
    with pytest.raises(ValueError, match="equal shared and routed widths"):
        LoadExactlyOnceGuard(mismatched, target_engine="sglang", policy=policy)


@pytest.mark.parametrize("reason", ["mtp", "visual"])
def test_allowed_exclusions_are_unique_and_keep_input_order(topology, reason):
    guard = LoadExactlyOnceGuard(
        topology, target_engine="hf", policy=LoadPolicy(allow_mtp=True, allow_visual=True)
    )
    prefix = {"mtp": "mtp.", "visual": "model.visual."}[reason]
    for name in (f"{prefix}b.weight", f"{prefix}a.weight", f"{prefix}b.weight"):
        assert guard.record(name, shape=(1,), dtype="BF16") == reason
    for name, (shape, dtype) in _hf_meta(topology).items():
        guard.record(name, shape=shape, dtype=dtype)
    assert guard.finalize().excluded_keys[reason] == (f"{prefix}b.weight", f"{prefix}a.weight")
