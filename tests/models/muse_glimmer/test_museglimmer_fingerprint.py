# SPDX-License-Identifier: Apache-2.0
"""Muse Glimmer architecture fingerprint, strict loader and operator trace (RFC #501).

Muse-Glimmer-30B (1.0) is the default; Muse-Glimmer-1.5-30B (1.5) tests are at the end.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import struct
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from rl_engine.models.muse_glimmer import workload as w
from rl_engine.models.muse_glimmer.loader import (
    check_runtime_binding,
    read_safetensors_header,
    verify_checkpoint,
    verify_config,
    verify_prompt_identity,
    verify_weight_map,
)
from rl_engine.models.muse_glimmer.operator_trace import (
    NODE_KIND_ROWS,
    RFC_WS1_ROWS,
    MuseGlimmerSpec,
)

REPO = Path(__file__).resolve().parents[3]
REFERENCE_SCRIPT = REPO / "tools/validation/models/museglimmer_reference.py"


@pytest.fixture()
def raw():
    return copy.deepcopy(w.load_manifest().raw)


def _resealed(raw):
    raw["fixture_identity_sha256"] = w.manifest_identity_hash(raw)
    return raw


# --- manifest -------------------------------------------------------------------------


def test_manifest_loads_and_pins_revision():
    m = w.load_manifest()
    ident = m.model_identity
    assert ident["model_id"] == "meta-models/Muse-Glimmer-30B"
    assert ident["revision"] == "a4e59da52a7bc87ae7251dd5545c0dd437c44b68"
    assert ident["architecture"] == "MuseGlimmerForConditionalGeneration"
    assert ident["semantics_source"]["git_commit"] == "856157a2f3e9594954310df18fdccc31ffddebe9"
    assert m.raw["fixture_identity_sha256"] == w.manifest_identity_hash(m.raw)


def test_layer_schedule_is_three_local_one_global():
    text = w.load_manifest().text_config
    full = [i for i, t in enumerate(text["layer_types"]) if t == w.FULL_ATTENTION]
    assert full == list(range(3, 52, 4))
    assert len(full) == 13
    assert all(text["layer_rope_theta"][i] == 0 for i in full)


def test_padded_vocab_and_row_parallel_shards():
    assert w.padded_vocab_size(202048) == 202752
    assert 202048 % (128 * 8) != 0
    shards = w.OFFICIAL_PARALLEL_LAYOUT["row_parallel_shards"]
    assert shards["o_proj"] * 8 == 32 * 128
    assert shards["down_proj"] * 8 == 19968


def test_weight_schema_counts():
    schema = w.text_weight_schema()
    assert len(schema) == 52 * 12 + 3
    assert schema["model.language_model.layers.0.self_attn.k_proj.weight"] == (256, 6656)
    assert schema["model.language_model.layers.51.self_attn.gate_proj.weight"] == (4096, 6656)
    assert schema["lm_head.weight"] == (202048, 6656)
    assert w.load_manifest().model_identity["weight_snapshot"]["text_tensor_count"] == len(schema)


def test_identity_hash_detects_unsealed_edit(raw):
    raw["model_identity"]["config_fingerprint"]["text_config"]["max_position_embeddings"] = 131072
    raw["workload_id"] = "edited"
    with pytest.raises(w.MuseGlimmerWorkloadError, match="fixture_identity_sha256"):
        w.validate_manifest(raw)


@pytest.mark.parametrize(
    "key,value",
    [
        ("num_hidden_layers", 48),
        ("num_key_value_heads", 8),
        ("sliding_window", 4096),
        ("qk_scale_factor", 43.7840518911),
        ("post_norm_eps", 1e-5),
        ("output_multiplier", 1.0),
        ("final_logit_softcapping", 30.0),
        ("tie_word_embeddings", True),
    ],
)
def test_text_config_drift_rejected(raw, key, value):
    raw["model_identity"]["config_fingerprint"]["text_config"][key] = value
    with pytest.raises(w.MuseGlimmerWorkloadError, match=key):
        w.validate_manifest(_resealed(raw))


def test_layer_schedule_drift_rejected(raw):
    text = raw["model_identity"]["config_fingerprint"]["text_config"]
    text["layer_types"][3] = w.SLIDING_ATTENTION
    with pytest.raises(w.MuseGlimmerWorkloadError, match="schedule"):
        w.validate_manifest(_resealed(raw))


def test_rope_on_global_layer_rejected(raw):
    text = raw["model_identity"]["config_fingerprint"]["text_config"]
    text["layer_rope_theta"][3] = 500000.0
    with pytest.raises(w.MuseGlimmerWorkloadError, match="NoPE"):
        w.validate_manifest(_resealed(raw))


@pytest.mark.parametrize(
    "section,path,value",
    [
        ("frozen_semantics", ("logits", "order"), ["lm_head", "tanh"]),
        ("frozen_semantics", ("output_gate", "granularity"), "per_head"),
        ("frozen_semantics", ("embedding", "scale_by_sqrt_hidden"), True),
        ("projection_grouping", ("attention",), [["q_proj", "k_proj", "v_proj"], ["gate_proj"]]),
        ("parallel_layout", ("padded_vocab_size",), 202048),
    ],
)
def test_frozen_sections_rejected_on_drift(raw, section, path, value):
    target = raw[section]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(w.MuseGlimmerWorkloadError, match=section):
        w.validate_manifest(_resealed(raw))


def test_weight_snapshot_tamper_rejected(raw):
    raw["model_identity"]["weight_snapshot"]["shards"][0]["sha256"] = "0" * 64
    with pytest.raises(w.MuseGlimmerWorkloadError, match="content_hash"):
        w.validate_manifest(_resealed(raw))


# --- strict loader --------------------------------------------------------------------


def _write_header_only_shard(
    path: Path, tensors: dict[str, tuple[int, ...]], dtype: str = "BF16", data: bytes = b""
):
    header = {
        name: {"dtype": dtype, "shape": list(shape), "data_offsets": [0, len(data)]}
        for name, shape in tensors.items()
    }
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + data)


def _write_fake_checkpoint(root: Path, m: w.MuseGlimmerManifest) -> Path:
    schema = w.text_weight_schema(m.text_config)
    names = sorted(schema)
    shard_files = [s["filename"] for s in m.model_identity["weight_snapshot"]["shards"]]
    total, k = len(names), len(shard_files)
    parts = {f: names[i * total // k : (i + 1) * total // k] for i, f in enumerate(shard_files)}
    for filename, part in parts.items():
        _write_header_only_shard(root / filename, {n: schema[n] for n in part})
    weight_map = {n: f for f, part in parts.items() for n in part}
    weight_map["model.vision_tower.ln_pre.weight"] = shard_files[-1]
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    config = {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "text_config": m.text_config,
    }
    (root / "config.json").write_text(json.dumps(config))
    return root


@pytest.fixture()
def fake_checkpoint(tmp_path):
    return _write_fake_checkpoint(tmp_path, w.load_manifest())


def test_loader_accepts_matching_checkpoint(fake_checkpoint):
    report = verify_checkpoint(fake_checkpoint, require_pinned_bytes=False)
    assert report.text_tensor_count == 627
    assert len(report.headers_checked) == 2


def test_loader_requires_pinned_bytes(fake_checkpoint):
    with pytest.raises(w.MuseGlimmerWorkloadError, match="config.json sha256"):
        verify_checkpoint(fake_checkpoint)


def test_loader_rejects_wrong_tensor_shape(fake_checkpoint):
    # Keep every other tensor of the shard so verify_checkpoint reaches the shape check.
    target = "model.language_model.layers.0.self_attn.k_proj.weight"
    index = json.loads((fake_checkpoint / "model.safetensors.index.json").read_text())
    shard_name = index["weight_map"][target]
    schema = w.text_weight_schema()
    tensors = {
        n: schema[n] for n, f in index["weight_map"].items() if f == shard_name and n in schema
    }
    tensors[target] = (1024, 6656)
    _write_header_only_shard(fake_checkpoint / shard_name, tensors)
    with pytest.raises(w.MuseGlimmerWorkloadError, match="!= pinned"):
        verify_checkpoint(fake_checkpoint, require_pinned_bytes=False)


def test_loader_rejects_truncated_shard_without_sha256(fake_checkpoint, raw):
    # Regression: a shard cut short behind an intact header must fail closed by default,
    # without opting into SHA-256. Pin the fake files' hashes and sizes, then truncate.
    index = json.loads((fake_checkpoint / "model.safetensors.index.json").read_text())
    schema = w.text_weight_schema()
    snapshot = raw["model_identity"]["weight_snapshot"]
    shard = fake_checkpoint / snapshot["shards"][0]["filename"]
    tensors = {
        n: schema[n] for n, f in index["weight_map"].items() if f == shard.name and n in schema
    }
    _write_header_only_shard(shard, tensors, data=b"\0" * 64)
    raw["model_identity"]["config_sha256"] = hashlib.sha256(
        (fake_checkpoint / "config.json").read_bytes()
    ).hexdigest()
    snapshot["index_sha256"] = hashlib.sha256(
        (fake_checkpoint / "model.safetensors.index.json").read_bytes()
    ).hexdigest()
    for record in snapshot["shards"]:
        record["size_bytes"] = (fake_checkpoint / record["filename"]).stat().st_size
    snapshot["weight_files_total_size_bytes"] = sum(r["size_bytes"] for r in snapshot["shards"])
    snapshot["content_hash"] = w.weight_snapshot_hash(snapshot["shards"])
    w.validate_manifest(_resealed(raw))
    m = w.MuseGlimmerManifest(raw=raw)
    verify_checkpoint(fake_checkpoint, m)
    shard.write_bytes(shard.read_bytes()[:-16])
    assert read_safetensors_header(shard)  # the header itself still parses
    with pytest.raises(w.MuseGlimmerWorkloadError, match="size differs from the pin"):
        verify_checkpoint(fake_checkpoint, m, verify_shard_sha256=False)


@pytest.mark.parametrize(
    "payload, match",
    [
        (struct.pack("<Q", 1 << 40), "header length"),
        (struct.pack("<Q", 64) + b"{}", "truncated"),
        (struct.pack("<Q", 3) + b"{x}", "invalid safetensors header"),
        (struct.pack("<Q", 2) + b"[]", "JSON object"),
    ],
)
def test_read_safetensors_header_fails_closed(tmp_path, payload, match):
    path = tmp_path / "bad.safetensors"
    path.write_bytes(payload)
    with pytest.raises(w.MuseGlimmerWorkloadError, match=match):
        read_safetensors_header(path)


def test_loader_rejects_config_drift():
    m = w.load_manifest()
    text = dict(m.text_config, use_cache=False)
    with pytest.raises(w.MuseGlimmerWorkloadError, match="use_cache"):
        verify_config({"architectures": [m.model_identity["architecture"]], "text_config": text}, m)
    with pytest.raises(w.MuseGlimmerWorkloadError, match="architectures"):
        verify_config(
            {"architectures": ["TransformersForCausalLM"], "text_config": m.text_config}, m
        )


def test_loader_rejects_fused_projection_and_unpinned_shard():
    m = w.load_manifest()
    shard = m.model_identity["weight_snapshot"]["shards"][0]["filename"]
    weight_map = {n: shard for n in w.text_weight_schema()}
    fused = dict(weight_map)
    fused["model.language_model.layers.0.self_attn.qkv_proj.weight"] = shard
    with pytest.raises(w.MuseGlimmerWorkloadError, match="fused projection"):
        verify_weight_map(fused, m)
    missing = dict(weight_map)
    del missing["model.language_model.layers.7.self_attn.gate_proj.weight"]
    with pytest.raises(w.MuseGlimmerWorkloadError, match="missing"):
        verify_weight_map(missing, m)
    unpinned = dict(weight_map, **{"lm_head.weight": "model-00003-of-00003.safetensors"})
    with pytest.raises(w.MuseGlimmerWorkloadError, match="unpinned"):
        verify_weight_map(unpinned, m)


_STRICT_BINDING = {
    "model_class": "MuseGlimmerForConditionalGeneration",
    "attention_projection_grouping": w.OFFICIAL_PROJECTION_GROUPING["attention"],
    "mlp_projection_grouping": w.OFFICIAL_PROJECTION_GROUPING["mlp"],
    "speculative_decoding": False,
}


def test_runtime_binding_accepts_strict_binding():
    check_runtime_binding(**_STRICT_BINDING)


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("model_class", "TransformersForCausalLM", "Transformers-fallback"),
        (
            "attention_projection_grouping",
            [["q_proj", "k_proj", "v_proj"], ["gate_proj"]],
            "attention projection grouping",
        ),
        ("mlp_projection_grouping", [["gate_proj", "up_proj"]], "mlp projection grouping"),
        ("speculative_decoding", True, "speculative"),
    ],
)
def test_runtime_binding_fails_closed(key, value, match):
    with pytest.raises(w.MuseGlimmerWorkloadError, match=match):
        check_runtime_binding(**{**_STRICT_BINDING, key: value})


@pytest.mark.skipif(
    not os.environ.get("MUSEGLIMMER_CHECKPOINT"), reason="set MUSEGLIMMER_CHECKPOINT"
)
def test_loader_on_real_checkpoint():
    report = verify_checkpoint(
        os.environ["MUSEGLIMMER_CHECKPOINT"],
        verify_shard_sha256=os.environ.get("MUSEGLIMMER_VERIFY_SHA256") == "1",
    )
    assert report.text_tensor_count == 627


# --- operator trace -------------------------------------------------------------------


def test_trace_covers_every_ws1_row():
    spec = MuseGlimmerSpec.from_manifest()
    assert set(NODE_KIND_ROWS.values()) == RFC_WS1_ROWS
    assert "fused_add_rmsnorm" not in RFC_WS1_ROWS  # renamed in the RFC revision
    assert "local_gated_attention_train" not in RFC_WS1_ROWS  # merged with the rollout row
    assert {node.row for node in spec.trace()} == RFC_WS1_ROWS


def test_trace_node_counts():
    spec = MuseGlimmerSpec.from_manifest()
    nodes = spec.trace()
    assert len(nodes) == 5 + 39 * 21 + 13 * 19
    assert nodes[0].name == "embedding"
    assert [n.name for n in nodes[-4:]] == ["final_norm", "lm_head", "logit_softcap", "logprob"]
    kinds = Counter(n.kind for n in nodes)
    assert kinds["det_gemm"] == 52 * 8
    assert kinds["rope_local"] == 39 * 2
    assert kinds["attention_local"] == 39
    assert kinds["attention_global"] == 13
    assert kinds["centered_rms_norm"] == 52 * 4


def test_global_layers_have_no_rope_and_gate_follows_layer_type():
    spec = MuseGlimmerSpec.from_manifest()
    assert "layers.3.rope_q" not in spec.node_names()
    assert spec.node_kind("layers.2.rope_q") == "rope_local"
    assert spec.node_kind("layers.3.attn") == "attention_global"
    assert spec.node_kind("layers.3.output_gate") == "output_gate_global"
    assert spec.node_kind("layers.4.output_gate") == "output_gate_local"
    assert spec.node_kind("lm_head") == "lm_head"
    for bad in ("layers.3.rope_k", "layers.52.attn", "layers.0.qkv_proj", "nope"):
        with pytest.raises(KeyError):
            spec.node_kind(bad)


def test_gemm_shapes_match_weight_schema():
    spec = MuseGlimmerSpec.from_manifest()
    schema = w.text_weight_schema()
    names = {
        "q_proj": "self_attn.q_proj",
        "k_proj": "self_attn.k_proj",
        "v_proj": "self_attn.v_proj",
        "attn_gate_proj": "self_attn.gate_proj",
        "o_proj": "self_attn.o_proj",
        "mlp_gate_proj": "mlp.gate_proj",
        "up_proj": "mlp.up_proj",
        "down_proj": "mlp.down_proj",
    }
    for node, tensor in names.items():
        assert spec.gemm_shapes()[node] == schema[f"model.language_model.layers.0.{tensor}.weight"]


def test_reference_cli_emits_json():
    out = subprocess.run(
        [sys.executable, str(REFERENCE_SCRIPT), "--emit-json", "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(out.stdout)
    assert payload["revision"] == "a4e59da52a7bc87ae7251dd5545c0dd437c44b68"
    assert payload["parallel_layout"]["padded_vocab_size"] == 202752


# --- variants: Muse-Glimmer-30B (1.0) and Muse-Glimmer-1.5-30B (1.5) ----------------------

_V15_REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"


@pytest.mark.parametrize("name", sorted(w.VARIANTS))
def test_variant_manifest_loads_and_shares_the_architecture(name):
    m = w.load_manifest(variant=name)
    v = w.get_variant(name)
    base = w.load_manifest().raw
    assert m.variant is v
    assert m.model_identity["model_id"] == v.model_id
    assert m.raw["fixture_identity_sha256"] == w.manifest_identity_hash(m.raw)
    for key in ("version", "frozen_semantics", "projection_grouping", "parallel_layout"):
        assert m.raw[key] == base[key]
    assert m.model_identity["semantics_source"] == base["model_identity"]["semantics_source"]
    assert w.text_weight_schema(m.text_config) == w.text_weight_schema()
    assert m.text_config["max_position_embeddings"] == v.max_position_embeddings
    assert m.text_config["pad_token_id"] == v.pad_token_id


def test_variant_text_configs_differ_only_in_context_and_pad():
    a = w.load_manifest(variant="1.0").text_config
    b = w.load_manifest(variant="1.5").text_config
    assert {k: (a.get(k), b.get(k)) for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {
        "max_position_embeddings": (131072, 1048576),
        "pad_token_id": (None, 200018),
    }


def test_v10_pins_are_unchanged_by_the_registry():
    m = w.load_manifest()
    assert m.variant.name == w.DEFAULT_VARIANT == "1.0"
    assert m.path == w.default_manifest_path() == w.get_variant("1.0").manifest_path
    assert w.get_variant("1.0").fingerprint == w.OFFICIAL_FINGERPRINT
    assert m.raw["fixture_identity_sha256"] == (
        "5c9b44b73bdba67cac6b1156a6cb81f43e30ab423b3c5156a546638a01c66edb"
    )


def test_v15_manifest_pins_revision_config_and_shards():
    m = w.load_manifest(variant="1.5")
    ident = m.model_identity
    snap = ident["weight_snapshot"]
    assert m.workload_id == "museglimmer-1.5-30b-dense-text-v1"
    assert ident["revision"] == _V15_REVISION
    assert ident["config_sha256"] == (
        "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e"
    )
    assert snap["index_sha256"] == (
        "4f2dfe74a36e18dc6ce8f2a45e9c44eb4bd513d689a37c0c17c0385add651780"
    )
    assert [s["filename"] for s in snap["shards"]] == [
        f"model-{i:05d}-of-00012.safetensors" for i in range(1, 13)
    ]
    assert snap["content_hash"] == (
        "dc5097057eae68ea62b382745ed62e4fc0a070cbe9b91b29f720776babd16663"
    )
    assert snap["weight_files_total_size_bytes"] == 59553432752
    assert snap["tensor_total_size_bytes"] == 59553253376
    assert snap["total_parameters"] == 29776626688
    vision = ident["config_fingerprint"]["vision_config_phase_b"]
    assert vision["use_ij_pos_encoding"] is True
    assert vision["video_compression_ratio"] == 4


def test_v15_records_the_modelscope_revision_as_equivalent():
    (source,) = w.load_manifest(variant="1.5").model_identity["equivalent_sources"]
    assert (source["hub"], source["model_id"]) == ("modelscope", "meta-models/Muse-Glimmer-1.5-30B")
    assert source["revision"] == "756e0962972550775cf5180e2cc2fe643945ec7e"
    assert source["same_files_as_revision"] == _V15_REVISION
    assert "equivalent_sources" not in w.load_manifest().model_identity


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("revision", "756e0962", "40-hex"),
        ("same_files_as_revision", "a4e59da52a7bc87ae7251dd5545c0dd437c44b68", "pinned revision"),
        ("hub", "", "hub and model_id"),
    ],
)
def test_equivalent_source_tamper_rejected(key, value, match):
    raw = copy.deepcopy(w.load_manifest(variant="1.5").raw)
    raw["model_identity"]["equivalent_sources"][0][key] = value
    with pytest.raises(w.MuseGlimmerWorkloadError, match=match):
        w.validate_manifest(_resealed(raw))


# SHA-256 of the sorted "name<TAB>dtype<TAB>shape" records of the 627 text tensors in the
# safetensors headers of 1.0 at a4e59da5 and of 1.5 at 4bc2b405. Both give this value; only the
# shard each tensor sits in differs (2 shards for 1.0, 12 for 1.5).
_PUBLISHED_TEXT_TENSORS_SHA256 = "38ed31412d162c736d3d07a1cf0c6dba85341f37e14b19112056fa539f74d3d7"


@pytest.mark.parametrize("name", sorted(w.VARIANTS))
def test_text_weight_schema_matches_the_published_headers(name):
    m = w.load_manifest(variant=name)
    dtype = m.model_identity["weight_snapshot"]["text_tensor_dtype"]
    schema = w.text_weight_schema(m.text_config)
    records = "\n".join(f"{k}\t{dtype}\t{','.join(map(str, schema[k]))}" for k in sorted(schema))
    assert hashlib.sha256(records.encode()).hexdigest() == _PUBLISHED_TEXT_TENSORS_SHA256


@pytest.mark.parametrize(("src", "dst"), [("1.0", "1.5"), ("1.5", "1.0")])
def test_config_of_the_other_variant_rejected(src, dst):
    m = w.load_manifest(variant=dst)
    config = {
        "architectures": [m.model_identity["architecture"]],
        "text_config": w.load_manifest(variant=src).text_config,
    }
    with pytest.raises(w.MuseGlimmerWorkloadError, match="max_position_embeddings"):
        verify_config(config, m)


def test_unknown_variant_model_id_and_config_rejected(raw, tmp_path):
    with pytest.raises(w.MuseGlimmerWorkloadError, match="unknown Muse-Glimmer variant"):
        w.load_manifest(variant="2.0")
    with pytest.raises(w.MuseGlimmerWorkloadError, match="pins Muse-Glimmer-1.5-30B, not"):
        w.load_manifest(w.get_variant("1.5").manifest_path, variant="1.0")
    raw["model_identity"]["model_id"] = "meta-models/Muse-Glimmer-2-30B"
    with pytest.raises(w.MuseGlimmerWorkloadError, match="not a registered"):
        w.validate_manifest(_resealed(raw))
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(w.MuseGlimmerWorkloadError, match="not a registered Muse-Glimmer variant"):
        w.detect_variant(tmp_path)


@pytest.mark.parametrize("name", sorted(w.VARIANTS))
def test_auto_variant_selects_the_matching_pin(tmp_path, monkeypatch, name):
    m = w.load_manifest(variant=name)
    _write_fake_checkpoint(tmp_path, m)
    digest = hashlib.sha256((tmp_path / "config.json").read_bytes()).hexdigest()
    load = w.load_manifest

    def pin_fake_config(path=None, *, variant=None):
        loaded = load(path, variant=variant)
        if loaded.variant.name == name:
            loaded.raw["model_identity"]["config_sha256"] = digest
        return loaded

    monkeypatch.setattr(w, "load_manifest", pin_fake_config)
    assert w.detect_variant(tmp_path).name == name
    report = verify_checkpoint(tmp_path, variant="auto", require_pinned_bytes=False)
    assert (report.variant, report.workload_id) == (name, m.workload_id)
    assert len(report.headers_checked) == len(m.model_identity["weight_snapshot"]["shards"])
    other = "1.5" if name == "1.0" else "1.0"
    with pytest.raises(w.MuseGlimmerWorkloadError, match="max_position_embeddings"):
        verify_checkpoint(tmp_path, variant=other, require_pinned_bytes=False)
    with pytest.raises(w.MuseGlimmerWorkloadError, match="not the requested"):
        verify_checkpoint(tmp_path, m, variant=other, require_pinned_bytes=False)


def test_v15_operator_trace_equals_v10():
    a = MuseGlimmerSpec.from_manifest(w.load_manifest(variant="1.0"))
    b = MuseGlimmerSpec.from_manifest(w.load_manifest(variant="1.5"))
    assert a.gemm_shapes() == b.gemm_shapes()
    assert a.trace() == b.trace()
    assert (b.workload_id, b.max_position_embeddings) == (
        "museglimmer-1.5-30b-dense-text-v1",
        1048576,
    )


def test_prompt_identity_matches_one_accepted_revision(tmp_path, monkeypatch):
    files = {"chat_template.jinja": b"a", "tokenizer.json": b"b"}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    digest = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    old = {**digest, "chat_template.jinja": "0" * 64}
    variant = dataclasses.replace(
        w.get_variant("1.0"), prompt_identities={"old": old, "new": digest}
    )
    monkeypatch.setitem(w.VARIANTS, "1.0", variant)
    assert verify_prompt_identity(tmp_path, "1.0") == "new"
    (tmp_path / "chat_template.jinja").write_bytes(b"c")
    with pytest.raises(w.MuseGlimmerWorkloadError, match="match no accepted"):
        verify_prompt_identity(tmp_path, "1.0")
    (tmp_path / "tokenizer.json").unlink()
    with pytest.raises(w.MuseGlimmerWorkloadError, match="missing tokenizer.json"):
        verify_prompt_identity(tmp_path, "1.0")


# HF chat_template.jinja, tokenizer_config.json and generation_config.json SHA-256 per revision.
_PROMPT_PINS = {
    "1.0": {
        "a4e59da52a7bc87ae7251dd5545c0dd437c44b68": (
            "cfc67e5f349f37690dfd31ed1f18bc4442a9dd32fe39a648f993cb4eb3cae678",
            "781e6c74f571642c71202167b67d9255b28cc439bdda1582ff31346182f5a9c5",
            "1fa51889b1f8d3659802dedaa27e005b81e5c58483f13ecf13f2d97306bc6e35",
        ),
        "1b461a261934254dc8f8a1cdce71687c72498b50": (
            "a76e17585a2ec4f00a4a398a17c9cdf9b9d8a870d5939e21c7ea0b234b92df99",
            "e72d21f5db53b54cc5b197b6e0f30958258948a8158db6ba9dce0f8574e1c0b7",
            "1fa51889b1f8d3659802dedaa27e005b81e5c58483f13ecf13f2d97306bc6e35",
        ),
    },
    "1.5": {
        _V15_REVISION: (
            "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
            "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f",
            "2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9",
        ),
    },
}


@pytest.mark.parametrize("name", sorted(w.VARIANTS))
def test_prompt_identities_pin_the_hf_files(name):
    tokenizer = "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"
    assert w.get_variant(name).prompt_identities == {
        revision: {
            "chat_template.jinja": chat,
            "tokenizer_config.json": tokenizer_config,
            "tokenizer.json": tokenizer,
            "generation_config.json": generation,
        }
        for revision, (chat, tokenizer_config, generation) in _PROMPT_PINS[name].items()
    }


def test_prompt_identity_rejects_the_other_variants_files(tmp_path, monkeypatch):
    (tmp_path / "chat_template.jinja").write_bytes(b"a")
    accepted = {"chat_template.jinja": hashlib.sha256(b"a").hexdigest()}
    for name, files in (("1.0", accepted), ("1.5", {"chat_template.jinja": "0" * 64})):
        variant = dataclasses.replace(w.get_variant(name), prompt_identities={name: files})
        monkeypatch.setitem(w.VARIANTS, name, variant)
    assert verify_prompt_identity(tmp_path, "1.0") == "1.0"
    with pytest.raises(w.MuseGlimmerWorkloadError, match="no accepted Muse-Glimmer-1.5-30B"):
        verify_prompt_identity(tmp_path, "1.5")


def test_reference_cli_selects_variant():
    out = subprocess.run(
        [sys.executable, str(REFERENCE_SCRIPT), "--variant", "1.5", "--emit-json", "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(out.stdout)
    assert payload["workload_id"] == "museglimmer-1.5-30b-dense-text-v1"
    assert payload["revision"] == _V15_REVISION
    for argv, match in (
        (["--variant", "auto"], "require --checkpoint"),
        (["--manifest", str(w.get_variant("1.5").manifest_path), "--variant", "1.0"], "pins"),
    ):
        bad = subprocess.run(
            [sys.executable, str(REFERENCE_SCRIPT), *argv], capture_output=True, text=True
        )
        assert bad.returncode == 2 and match in bad.stderr
