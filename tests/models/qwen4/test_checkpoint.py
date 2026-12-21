# SPDX-License-Identifier: Apache-2.0
"""Small indexed safetensors, with the real Qwen4 text names and shard numbering."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.models.qwen4 import checkpoint as ck
from rl_engine.models.qwen4.spec import REVISIONS

REVISION = REVISIONS["huggingface"]
LAYERS = "model.language_model.layers."
EXPERT = LAYERS + "0.mlp.experts."
PLE = LAYERS + "1.ple."
EMBED = PLE + "ple_embedding."
TABLE = EMBED + "ngram_embedding."
SHARDS = [f"{TABLE}shard_{i}.weight" for i in range(128)]
PROJ = PLE + "key_proj.weight"
BUFFER = EMBED + "ngram_heads_offsets"


def capture(role, pairs):
    stream = ck.WeightCapture(role, revision=REVISION)
    for _ in stream.observe(pairs):
        pass
    return json.loads(json.dumps(stream.to_dict()))


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    # Scale down the geometry and pins, preserving 128 shards and the three buffers.
    monkeypatch.setattr(ck, "_ROWS", 3)
    monkeypatch.setattr(ck, "_PADDED_ROWS", 4)
    monkeypatch.setattr(ck, "_WIDTH", 2)
    monkeypatch.setattr(ck, "_CHUNK_BYTES", 8)
    config = dict(ck.OFFICIAL_FINGERPRINT, hidden_size=2, ple_embed_dim=2)
    monkeypatch.setattr(ck, "OFFICIAL_FINGERPRINT", config)
    fixtures = Path(__file__).parent / "fixtures"
    for filename in ("config.json", "tokenizer_config.json"):
        (tmp_path / filename).write_bytes((fixtures / filename).read_bytes())

    def bf16(*shape):
        return torch.arange(torch.Size(shape).numel()).reshape(shape).bfloat16()

    hf = {
        "lm_head.weight": bf16(5, 2),
        EXPERT + "gate_up_proj": bf16(4, 4, 3),
        EXPERT + "down_proj": bf16(4, 3, 2),
        PROJ: bf16(8, 2),
        PLE + "value_proj.weight": bf16(2, 2),
        PLE + "conv1d.weight": bf16(4, 1, 4),
        EMBED + "layer_multipliers": torch.arange(3),
        EMBED + "ngram_heads_vocab_sizes": torch.arange(16),
        BUFFER: torch.arange(16) * 17,
        **{name: bf16(3, 2) + i for i, name in enumerate(SHARDS)},
        **{name: bf16(32) - i for i, name in enumerate(sorted(ck._A_LOG))},
    }
    index, layout = {}, {}
    for i, (name, tensor) in enumerate(hf.items()):
        index[name] = f"file-{i % 2}.safetensors"
        layout[name] = ["I64" if tensor.dtype == torch.int64 else "BF16", list(tensor.shape)]
    for file in set(index.values()):
        save_file({k: v for k, v in hf.items() if index[k] == file}, tmp_path / file)
    index_data = json.dumps({"weight_map": index}).encode()
    (tmp_path / "model.safetensors.index.json").write_bytes(index_data)
    monkeypatch.setattr(ck, "INDEX_SHA256", sha256(index_data).hexdigest())
    layout_hash = sha256(json.dumps(layout, sort_keys=True).encode()).hexdigest()
    monkeypatch.setattr(ck, "LAYOUT_SHA256", layout_hash)

    actor = ck.WeightCapture("actor", revision=REVISION)
    sync, rollout = {}, {}
    for name, tensor in reversed(hf.items()):
        if name.startswith(TABLE):
            padded = torch.nn.functional.pad(tensor, (0, 0, 0, 1))
            actor.record(name, torch.nn.Parameter(padded, requires_grad=False))
        elif name.startswith(EXPERT):
            # Two EP ranks finish in reverse order. The real export splits each expert.
            for start in (2, 0):
                actor.record(name, tensor[start : start + 2], first_expert=start)
            for i, weight in enumerate(tensor):
                if name.endswith("gate_up_proj"):
                    sync[f"{EXPERT}{i}.gate_proj.weight"] = weight[:2]
                    sync[f"{EXPERT}{i}.up_proj.weight"] = weight[2:]
                else:
                    sync[f"{EXPERT}{i}.down_proj.weight"] = weight
            rollout[name] = tensor.clone()
        else:
            actor.record(name, tensor)
            sync[name] = tensor.clone()
            if name not in (PROJ, PLE + "value_proj.weight"):
                rollout[name] = tensor.clone()
    rollout[PLE + "kv_proj.weight"] = torch.cat([hf[PROJ], hf[PLE + "value_proj.weight"]])
    rollout[TABLE + "weight"] = torch.cat([hf[k] for k in SHARDS])
    rollout = {
        k.replace("model.language_model.", "language_model.model.").replace(
            "lm_head.", "language_model.lm_head."
        ): v
        for k, v in rollout.items()
    }
    return {
        "actor": actor.to_dict(),
        "sync": capture("sync", sync.items()),
        "ple_stream": capture("ple_stream", ((k, v) for k, v in hf.items() if k.startswith(EMBED))),
        "rollout": capture("rollout", rollout.items()),
    }


def test_checkpoint_and_effective_hash(tmp_path, snapshot):
    result = ck.check_checkpoint(tmp_path, **snapshot)
    assert result["checkpoint_revision"] == REVISION
    assert result["frozen_tables"] == 128
    assert result["logical_tensors"] == 128 + 7 + 4 * 3 + 30
    assert result["exactly_widened_vectors"] == 0
    assert result["rollout_sha256"] == result["weight_sha256"]
    for role in ("actor", "rollout"):
        data = json.dumps(snapshot[role]["tensors"], sort_keys=True).encode()
        assert result["weight_sha256"] == sha256(data).hexdigest()


@pytest.mark.parametrize(
    "role,key",
    [
        ("sync", PROJ),
        ("sync", EXPERT + "3.up_proj.weight"),
        ("sync", BUFFER),
        ("ple_stream", BUFFER),
        ("ple_stream", SHARDS[127]),
        ("actor", SHARDS[0]),
        ("rollout", "lm_head.weight"),
    ],
)
def test_missing_keys(tmp_path, snapshot, role, key):
    del snapshot[role]["tensors"][key]
    with pytest.raises(ValueError, match=f"{role}: missing {key}"):
        ck.check_checkpoint(tmp_path, **snapshot)


def test_frozen_shard_must_bypass_export(tmp_path, snapshot):
    snapshot["sync"]["tensors"][SHARDS[0]] = snapshot["actor"]["tensors"][SHARDS[0]]
    with pytest.raises(ValueError, match="sync: unexpected .*shard_0"):
        ck.check_checkpoint(tmp_path, **snapshot)


@pytest.mark.parametrize("role", ["actor", "rollout", "ple_stream"])
def test_last_persisted_row_mismatch(tmp_path, snapshot, role):
    changed = torch.arange(6).reshape(3, 2).bfloat16() + 127
    changed.view(torch.int16)[-1, -1] ^= 1
    changed = torch.nn.Parameter(changed, requires_grad=False)
    snapshot[role]["tensors"].update(capture(role, [(SHARDS[-1], changed)])["tensors"])
    with pytest.raises(ValueError, match=f"{role}: .*shard_127.* mismatch"):
        ck.check_checkpoint(tmp_path, **snapshot)


def test_wrong_ep_rank_and_reshaped_projection(tmp_path, snapshot):
    records = snapshot["actor"]["tensors"]
    left, right = (f"{EXPERT}{i}.down_proj.weight" for i in (0, 2))
    records[left], records[right] = records[right], records[left]
    with pytest.raises(ValueError, match="actor: .*0.down_proj.weight mismatch"):
        ck.check_checkpoint(tmp_path, **snapshot)
    records[left], records[right] = records[right], records[left]
    records[PROJ]["shape"] = [2, 8]
    with pytest.raises(ValueError, match="actor: .*key_proj.weight mismatch"):
        ck.check_checkpoint(tmp_path, **snapshot)


def test_pin_and_index_drift(tmp_path, snapshot):
    snapshot["rollout"]["revision"] = "a" * 40
    with pytest.raises(ValueError, match="rollout: .*revision"):
        ck.check_checkpoint(tmp_path, **snapshot)
    snapshot["rollout"]["revision"] = REVISION
    (tmp_path / "model.safetensors.index.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="index SHA256"):
        ck.check_checkpoint(tmp_path, **snapshot)


def test_missing_indexed_tensor(tmp_path, snapshot):
    save_file({"wrong": torch.zeros(1)}, tmp_path / "file-0.safetensors")
    with pytest.raises(ValueError, match="missing indexed tensor"):
        ck.check_checkpoint(tmp_path, **snapshot)


def test_reject_bad_observations():
    actor = ck.WeightCapture("actor", revision=REVISION)
    weight = torch.zeros(2, 2, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="live actor parameter"):
        actor.record(SHARDS[0], weight.detach())
    with pytest.raises(ValueError, match="trainable"):
        actor.record(SHARDS[0], torch.nn.Parameter(weight))
    with pytest.raises(ValueError, match="bfloat16"):
        actor.record(PROJ, weight.float())
    with pytest.raises(ValueError, match="int64"):
        actor.record(BUFFER, weight)
    with pytest.raises(ValueError, match="uneven"):
        actor.record(EXPERT + "gate_up_proj", weight[:, :1, None])
    actor.record(PROJ, weight)
    with pytest.raises(ValueError, match="duplicate"):
        actor.record(PROJ, weight)


def test_reused_storage_and_strided_logical_bytes(monkeypatch):
    monkeypatch.setattr(ck, "_CHUNK_BYTES", 6)  # Last chunk has one strided BF16 element.
    bits = torch.tensor([0, 0x7FC1, -32768, 0x7FC2], dtype=torch.int16)
    storage = torch.zeros(6, 2, dtype=torch.int16)
    view = storage[1:-1, 1]
    view.copy_(bits)

    def export():
        yield PROJ, view.view(torch.bfloat16)
        view.zero_()
        yield "lm_head.weight", view.view(torch.bfloat16)

    records = capture("sync", export())["tensors"]
    assert records[PROJ]["sha256"] == sha256(bits.numpy().tobytes()).hexdigest()
    assert records["lm_head.weight"]["sha256"] == sha256(bytes(8)).hexdigest()


def test_partial_shards_invalid_and_bad_layout(tmp_path, snapshot, monkeypatch):
    shard = torch.zeros(2, 2, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="invalid PLE shard shape"):
        capture("actor", [(SHARDS[0], torch.nn.Parameter(shard, requires_grad=False))])
    with pytest.raises(ValueError, match="complete vLLM PLE table"):
        capture("rollout", [(TABLE + "weight", shard)])
    with pytest.raises(ValueError, match="unexpected frozen"):
        capture("sync", [(SHARDS[0], shard)])
    monkeypatch.setattr(ck, "LAYOUT_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="layout SHA256"):
        ck.check_checkpoint(tmp_path, **snapshot)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
        ),
    ],
)
def test_bitwise_hash_across_devices_and_strides(device):
    data = torch.arange(32).reshape(8, 4).bfloat16()
    expected = capture("rollout", [(PROJ, data)])
    backing = torch.empty(4, 10, dtype=torch.bfloat16, device=device)
    view = backing[:, 1:-1].t()
    view.copy_(data)
    assert capture("rollout", [(PROJ, view)]) == expected
    view[-1, -1] = -1
    assert capture("rollout", [(PROJ, view)]) != expected


def test_capture_files_and_duplicate_json(tmp_path, snapshot, monkeypatch, capsys):
    for role, data in snapshot.items():
        (tmp_path / f"{role}.json").write_text(json.dumps(data))
    monkeypatch.setattr(sys, "argv", ["checkpoint", str(tmp_path), str(tmp_path)])
    ck.main()
    assert json.loads(capsys.readouterr().out)["frozen_tables"] == 128
    (tmp_path / "sync.json").write_text('{"tensors":{"x":1,"x":2}}')
    with pytest.raises(ValueError, match="duplicate JSON key: x"):
        ck.main()


def test_all_streams_agree_but_checkpoint_differs(tmp_path, snapshot):
    for data in snapshot.values():
        data["tensors"][BUFFER]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="actor: .*ngram_heads_offsets mismatch"):
        ck.check_checkpoint(tmp_path, **snapshot)


def test_header_check_never_reads_tensor_payloads(tmp_path, snapshot, monkeypatch, capsys):
    def reject(*args):
        pytest.fail("headers-only must not call get_tensor")

    from safetensors import safe_open

    monkeypatch.setattr(safe_open, "get_tensor", reject)
    monkeypatch.setattr(sys, "argv", ["checkpoint", str(tmp_path), "--headers-only"])
    ck.main()
    report = json.loads(capsys.readouterr().out)
    assert report["scope"] == "headers_only" and report["files"] == 2
    assert report["text_tensors"] == 167
    assert "weight_sha256" not in report


@pytest.mark.parametrize(
    "prefix,packed,parts,columns,padding",
    [
        ("0.linear_attn.", "in_proj_ba", [("in_proj_b", 32), ("in_proj_a", 32)], 2048, 0),
        ("0.linear_attn.", "in_proj_qkvz", [("in_proj_qkv", 8192), ("in_proj_z", 4096)], 2048, 0),
        ("0.mlp.shared_expert.", "gate_up_proj", [("gate_proj", 512), ("up_proj", 512)], 2048, 0),
        (
            "3.self_attn.",
            "qkv_proj",
            [("q_proj", 8192), ("k_proj", 512), ("v_proj", 512), ("indexer.index_qk_proj", 640)],
            2048,
            0,
        ),
        (
            "3.attn_hyper_connection.",
            "input_mix_weight_down_block_inject",
            [("input_mix_weight_down", 256), ("block_inject_weight", 4)],
            8192,
            12,
        ),
    ],
)
def test_tp1_projection_boundaries(prefix, packed, parts, columns, padding):
    # Exercise the released shapes without a full model allocation.
    name = f"model.layers.{prefix}{packed}.weight"
    rows = [torch.full((n, 1), i + 1, dtype=torch.bfloat16) for i, (_, n) in enumerate(parts)]
    rows.append(torch.full((padding, 1), float("nan"), dtype=torch.bfloat16))
    merged = torch.cat(rows).expand(-1, columns)
    result = capture("rollout", [(name, merged)])["tensors"]
    assert len(result) == len(parts)
    for i, (proj, n) in enumerate(parts):
        record = result[f"{LAYERS}{prefix}{proj}.weight"]
        assert record["shape"] == [n, columns]
        key = torch.tensor(i + 1, dtype=torch.bfloat16).view(torch.int16).item()
        digest = sha256()
        row = key.to_bytes(2, "little") * columns
        for _ in range(n):
            digest.update(row)
        assert record["sha256"] == digest.hexdigest()
    with pytest.raises(ValueError, match="packed TP1 shape"):
        capture("rollout", [(name, merged[:-1])])


@pytest.mark.parametrize(
    "suffix,shape,hf",
    [
        ("w13_weight", (256, 1024, 2048), "gate_up_proj"),
        ("w2_weight", (256, 2048, 512), "down_proj"),
    ],
)
def test_unquantized_triton_expert_names(suffix, shape, hf):
    name = f"{EXPERT}routed_experts.{suffix}"
    data = torch.zeros((), dtype=torch.bfloat16).expand(shape)
    key, view = ck.triton_expert_view(name, data)
    assert key == EXPERT + hf and view is data
    with pytest.raises(ValueError, match="Triton expert shape"):
        ck.triton_expert_view(name, data[:128])


def test_widening_even_if_lossless_fails_strict_contract():
    name = LAYERS + "0.linear_attn.A_log"
    raw = torch.arange(32).bfloat16()
    destination = torch.empty(32, dtype=torch.float32)
    destination.copy_(raw)
    assert torch.equal(destination.bfloat16().view(torch.int16), raw.view(torch.int16))
    with pytest.raises(ValueError, match=r"A_log .*bfloat16.*float32"):
        capture("rollout", [(name, destination)])


def test_order_and_chunk_boundaries_do_not_change_records(monkeypatch):
    data = torch.arange(77).reshape(7, 11).bfloat16().t()
    records = [(PROJ, data), (BUFFER, torch.arange(16))]
    first = capture("actor", records)
    for size in (1, 16, 257):
        monkeypatch.setattr(ck, "_CHUNK_BYTES", size)
        assert capture("actor", reversed(records)) == first


def test_reject_empty_and_meta_tensors():
    with pytest.raises(ValueError, match="nonempty"):
        capture("actor", [(PROJ, torch.empty((0, 2), dtype=torch.bfloat16))])
    with pytest.raises(ValueError, match="materialized"):
        capture("rollout", [(PROJ, torch.empty(32, device="meta", dtype=torch.bfloat16))])


def test_standalone_ple_manifest(tmp_path, snapshot, monkeypatch, capsys):
    from safetensors import safe_open

    expected = ck.check_checkpoint(tmp_path, **snapshot)
    loaded = []
    original = safe_open.get_tensor

    def read(self, key):
        loaded.append(key)
        return original(self, key)

    monkeypatch.setattr(safe_open, "get_tensor", read)
    monkeypatch.setattr(sys, "argv", ["checkpoint", str(tmp_path), "--ple-only"])
    ck.main()
    report = json.loads(capsys.readouterr().out)
    assert sorted(loaded) == sorted(SHARDS)
    assert report["ple_sha256"] == expected["ple_sha256"]
    assert report["scope"] == "checkpoint_ple_only"
    assert "weight_sha256" not in report


def test_file_manifest_detects_corruption_under_valid_headers(tmp_path, snapshot, monkeypatch):
    files = sorted(tmp_path.glob("*.safetensors"))
    expected = {f.name: sha256(f.read_bytes()).hexdigest() for f in files}
    monkeypatch.setattr(ck, "FILES_SHA256", ck._digest(expected))
    assert ck.verify_files(tmp_path)["file_hashes"] == expected
    data = bytearray(files[0].read_bytes())
    data[-1] ^= 1
    files[0].write_bytes(data)
    assert ck._scan_checkpoint(tmp_path)["text_tensors"] == 167
    with pytest.raises(ValueError, match="file manifest"):
        ck.verify_files(tmp_path)


def test_exact_widening_only_after_transfer(tmp_path, snapshot):
    original = ck.check_checkpoint(tmp_path, **snapshot)
    assert len(ck._A_LOG) == 30
    wide = ck.WeightCapture("rollout", revision=REVISION, fp32_a_log=True)
    for i, key in enumerate(sorted(ck._A_LOG)):
        value = (torch.arange(32).bfloat16() - i).float()
        wide.record(key.replace("model.language_model.", "language_model.model."), value)
    snapshot["rollout"]["tensors"].update(wide.tensors)
    with pytest.raises(ValueError, match="rollout: .*A_log mismatch"):
        ck.check_checkpoint(tmp_path, **snapshot)
    report = ck.check_checkpoint(tmp_path, **snapshot, fp32_a_log=True)
    assert report["exactly_widened_vectors"] == 30
    assert report["weight_sha256"] == original["weight_sha256"]
    assert report["rollout_sha256"] != original["weight_sha256"]
    snapshot["sync"]["tensors"][key] = wide.tensors[key]
    with pytest.raises(ValueError, match="sync: .*A_log mismatch"):
        ck.check_checkpoint(tmp_path, **snapshot, fp32_a_log=True)
    snapshot["sync"]["tensors"][key] = snapshot["actor"]["tensors"][key]
    value.view(torch.int32)[-1] ^= 1
    assert ck._tensor_record(value.bfloat16()) == snapshot["actor"]["tensors"][key]
    snapshot["rollout"]["tensors"][key] = ck._tensor_record(value)
    with pytest.raises(ValueError, match="rollout: .*A_log mismatch"):
        ck.check_checkpoint(tmp_path, **snapshot, fp32_a_log=True)


def test_widening_never_applies_to_other_weights():
    for role in ("actor", "sync", "checkpoint", "ple_stream"):
        with pytest.raises(ValueError, match="only supported on rollout"):
            ck.WeightCapture(role, revision=REVISION, fp32_a_log=True)
    wide = ck.WeightCapture("rollout", revision=REVISION, fp32_a_log=True)
    for key in (LAYERS + "3.linear_attn.A_log", LAYERS + "0.linear_attn.dt_bias", PROJ):
        with pytest.raises(ValueError, match="bfloat16"):
            wide.record(key, torch.zeros(32))
    with pytest.raises(ValueError, match="full A_log"):
        wide.record(LAYERS + "0.linear_attn.A_log", torch.ones(16))
    with pytest.raises(ValueError, match="float32"):
        wide.record(LAYERS + "0.linear_attn.A_log", torch.ones(32).bfloat16())


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_dtensor_requires_explicit_actor_gather(tmp_path):
    import torch.distributed as dist

    try:
        from torch.distributed.tensor import DeviceMesh, DTensor, Partial, Shard
    except ImportError:
        pytest.skip("requires the public torch.distributed.tensor API")

    if dist.is_initialized():
        pytest.skip("requires an isolated process group")
    dist.init_process_group("gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1)
    try:
        mesh = DeviceMesh("cpu", [0])
        data = torch.arange(8).reshape(4, 2).bfloat16()
        shard = DTensor.from_local(data, mesh, [Shard(0)])
        partial = DTensor.from_local(data, mesh, [Partial()])
        actor = ck.WeightCapture("actor", revision=REVISION)
        sync = ck.WeightCapture("sync", revision=REVISION)
        with pytest.raises(ValueError, match="explicit all-rank actor readback"):
            actor.record(PROJ, shard)
        with pytest.raises(ValueError, match="explicit all-rank actor readback"):
            sync.record(PROJ, shard, gather_actor=True)
        with pytest.raises(ValueError, match="cannot reduce partial weights"):
            actor.record(PROJ, partial, gather_actor=True)
        assert not actor.tensors and not sync.tensors
        actor.record(PROJ, shard, gather_actor=True)
        assert actor.tensors[PROJ] == ck._tensor_record(data)
    finally:
        dist.destroy_process_group()
