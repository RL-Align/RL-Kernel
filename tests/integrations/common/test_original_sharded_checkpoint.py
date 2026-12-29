# SPDX-License-Identifier: Apache-2.0
"""Real safetensors shards, including scales stored separately from weights."""

import json
from contextlib import ExitStack

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.integrations.common.original_checkpoint import OriginalCheckpointSource


def checkpoint(tmp_path):
    tensors = {
        "layers.42.attn.wo_a.weight": torch.arange(32, dtype=torch.uint8).reshape(4, 8),
        "layers.42.attn.wo_a.scale": torch.tensor([[0, 127, 255]], dtype=torch.uint8),
        "head.weight": torch.arange(8, dtype=torch.float32).bfloat16().reshape(2, 4),
    }
    save_file(
        {k: v for k, v in tensors.items() if k.endswith("weight")}, str(tmp_path / "a.safetensors")
    )
    save_file(
        {k: v for k, v in tensors.items() if k.endswith("scale")}, str(tmp_path / "b.safetensors")
    )
    index = {k: "b.safetensors" if k.endswith("scale") else "a.safetensors" for k in tensors}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))
    return tensors


def test_original_shards_preserve_names_dtypes_bytes_and_row_slices(tmp_path):
    tensors = checkpoint(tmp_path)
    with ExitStack() as stack:
        source = OriginalCheckpointSource(tmp_path, stack)
        assert set(source.keys()) == set(tensors)
        for name, expected in tensors.items():
            actual = source.get_tensor(name)
            assert actual.dtype == expected.dtype and torch.equal(actual, expected)
        name = "layers.42.attn.wo_a.weight"
        assert source.shape(name) == (4, 8)
        assert torch.equal(source.rows(name, 1, 3), tensors[name][1:3])
        with pytest.raises(ValueError, match="one-byte"):
            source.rows("head.weight", 0, 1)


def test_legacy_named_single_file_remains_supported(tmp_path):
    path = tmp_path / "original-four-layers.safetensors"
    save_file({"norm.weight": torch.tensor([0.25])}, str(path))
    for directory in (path, tmp_path):
        with ExitStack() as stack:
            assert (
                OriginalCheckpointSource(directory, stack).get_tensor("norm.weight").item() == 0.25
            )


@pytest.mark.parametrize(
    "problem",
    [
        "missing_shard",
        "missing_key",
        "extra_key",
        "no_index",
        "path_escape",
        "duplicate_key",
        "empty_map",
    ],
)
def test_invalid_original_shards_fail_closed(tmp_path, problem):
    checkpoint(tmp_path)
    path = tmp_path / "model.safetensors.index.json"
    data = json.loads(path.read_text())
    if problem == "missing_shard":
        (tmp_path / "a.safetensors").unlink()
    elif problem == "missing_key":
        data["weight_map"]["not_in_shard"] = "a.safetensors"
    elif problem == "extra_key":
        del data["weight_map"]["head.weight"]
    elif problem == "no_index":
        path.unlink()
    elif problem == "path_escape":
        data["weight_map"]["head.weight"] = "../a.safetensors"
    elif problem == "empty_map":
        data["weight_map"] = {}
    if problem != "no_index":
        path.write_text(json.dumps(data))
    if problem == "duplicate_key":
        path.write_text('{"weight_map":{},"weight_map":{}}')
    with ExitStack() as stack, pytest.raises((ValueError, FileNotFoundError)):
        source = OriginalCheckpointSource(tmp_path, stack)
        for name in source.keys():
            source.get_tensor(name)


def test_ep8_full_43_layer_checkpoint_stage_and_expert_ownership(monkeypatch):
    from types import SimpleNamespace as NS

    from rl_engine.integrations.engines.train.megatron.expert_partition import (
        OriginalExpertPartition,
    )
    from rl_engine.integrations.engines.train.megatron.native_pipeline import (
        local_checkpoint_keys,
        validate_native_parallel_layout,
    )

    monkeypatch.setenv("RLK_DSV4_PP_SPLIT", "22,21")
    keys = {"embed.weight", "head.weight", "norm.weight"} | {
        f"layers.{i}.ffn.experts.{e}.w1.weight" for i in range(43) for e in range(256)
    }
    covered = set()
    for pp in range(2):
        for ep in range(8):
            config = NS(
                num_layers=86,
                num_moe_experts=256,
                pipeline_model_parallel_size=2,
                expert_model_parallel_size=8,
            )
            assert validate_native_parallel_layout(config, world_size=16) == 8
            start, stop = (0, 22) if pp == 0 else (22, 43)
            model = NS(
                config=config,
                pre_process=pp == 0,
                post_process=pp == 1,
                decoder=NS(layers=[NS(layer_number=i) for i in range(start * 2 + 1, stop * 2 + 1)]),
            )
            _, owned = local_checkpoint_keys(model, keys, ep_rank=ep)
            experts = {int(k.split(".")[4]) for k in owned if ".experts." in k}
            partition = OriginalExpertPartition(256, 8, ep)
            assert experts == set(partition.expert_ids) and len(experts) == 32
            partition.verify_native(partition.expert_ids, etp=1, dense_dp=8, expert_dp=1)
            covered |= owned
    assert covered == keys
    with pytest.raises(ValueError, match="multiple of EP"):
        validate_native_parallel_layout(config, world_size=24)
