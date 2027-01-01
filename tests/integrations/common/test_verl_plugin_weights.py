# SPDX-License-Identifier: Apache-2.0
"""CPU data/ownership tests; these do not emulate GPU kernels or HIP IPC."""

import copy
import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from rl_engine.integrations.orchestrators.verl.ownership import plan_exports
from rl_engine.integrations.orchestrators.verl.weight_protocol import (
    HEADER,
    TRAILER,
    WeightTransaction,
    checkpoint_identity,
    decode_metadata,
    descriptor,
    encode_metadata,
    validate_header,
    weight_stream,
)

CHECKPOINT = "a" * 64


class Wrapper(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.start_layer, self.model.end_layer = 0, 2
        self.model.embed_tokens = torch.nn.Linear(2, 2, bias=False)
        self.model.norm = torch.nn.LayerNorm(2, elementwise_affine=True, bias=False)
        self.lm_head = torch.nn.Linear(2, 2, bias=False)
        self.config = SimpleNamespace(num_hidden_layers=2)
        self.hf_to_vllm_mapper = SimpleNamespace(
            map_name=lambda n: {
                "norm.weight": "model.norm.weight",
                "embed.weight": "model.embed_tokens.weight",
                "head.weight": "lm_head.weight",
            }.get(n)
        )
        self.loads = []
        self.corrupt = False

    def load_weights(self, weights):
        loaded = set()
        with torch.no_grad():
            for name, tensor in weights:
                actual = self.hf_to_vllm_mapper.map_name(name)
                self.get_parameter(actual).copy_(tensor)
                if self.corrupt:
                    self.get_parameter(actual).add_(1)
                self.loads.append(name)
                loaded.add(actual)
        return loaded


def stream(weights, version=1, checkpoint=CHECKPOINT):
    return list(
        weight_stream(
            iter(weights.items()),
            manifest={n: descriptor(v) for n, v in weights.items()},
            version=version,
            checkpoint=checkpoint,
            device="cpu",
        )
    )


def test_streamed_readback_and_initial_verification():
    wrapper = Wrapper()
    weights = {"norm.weight": wrapper.model.norm.weight.detach().clone()}
    transaction = WeightTransaction(wrapper, checkpoint=CHECKPOINT, version=0, initial=True)
    for i, pair in enumerate(stream(weights, version=0)):
        transaction.consume([pair], is_last=i == 2)
    assert transaction.ended and not wrapper.loads
    weights["norm.weight"].add_(2)
    expected = weights["norm.weight"].clone()
    transaction = WeightTransaction(wrapper, checkpoint=CHECKPOINT, version=1)
    pairs = stream(weights)
    for i, pair in enumerate(pairs):
        transaction.consume([pair], i == len(pairs) - 1)
        # The caller may reuse/overwrite the borrowed IPC storage immediately.
        pair[1].zero_()
    assert transaction.checked["norm.weight"]["sha256"] == descriptor(expected)["sha256"]
    assert torch.equal(wrapper.model.norm.weight, expected)


def test_a_bucket_is_loaded_in_one_call_and_every_tensor_checked():
    wrapper = Wrapper()
    wrapper.load_weights = Mock(side_effect=wrapper.load_weights)
    weights = {
        "embed.weight": wrapper.model.embed_tokens.weight.detach().clone(),
        "norm.weight": wrapper.model.norm.weight.detach() + 2,
    }
    transaction = WeightTransaction(wrapper, checkpoint=CHECKPOINT, version=1)
    transaction.consume(stream(weights), is_last=True)
    wrapper.load_weights.assert_called_once()
    changed = {name: record["changed"] for name, record in transaction.checked.items()}
    assert changed == {"embed.weight": False, "norm.weight": True}


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "duplicate",
        "shape",
        "dtype",
        "sha",
        "version",
        "checkpoint",
        "trailer",
        "no_header",
        "second_header",
        "after_trailer",
        "changed_names",
        "corrupt_readback",
    ],
)
def test_invalid_weight_transaction_rejected(failure):
    wrapper = Wrapper()
    pairs = stream({"norm.weight": torch.ones(2)})
    expected_names = None
    if failure == "missing":
        pairs.pop(1)
    elif failure == "duplicate":
        pairs.insert(2, pairs[1])
    elif failure in ("shape", "dtype", "sha"):
        pairs[1] = (
            "norm.weight",
            {"shape": torch.ones(1, 2), "dtype": torch.ones(2).double(), "sha": torch.zeros(2)}[
                failure
            ],
        )
    elif failure in ("version", "checkpoint"):
        header = decode_metadata(pairs[0][1])
        header[failure] = 2 if failure == "version" else "b" * 64
        pairs[0] = (HEADER, encode_metadata(header, "cpu"))
    elif failure == "trailer":
        pairs[-1] = (TRAILER, encode_metadata({"version": 1, "tensors": 99}, "cpu"))
    elif failure == "no_header":
        pairs.pop(0)
    elif failure == "second_header":
        pairs.insert(1, pairs[0])
    elif failure == "after_trailer":
        pairs.append(pairs[1])
    elif failure == "changed_names":
        expected_names = {"norm.weight", "head.weight"}
    else:
        wrapper.corrupt = True
    transaction = WeightTransaction(
        wrapper, checkpoint=CHECKPOINT, version=1, expected_names=expected_names
    )
    with pytest.raises((ValueError, RuntimeError)):
        transaction.consume(pairs, True)


def test_initial_sync_does_not_repair_a_different_checkpoint():
    wrapper = Wrapper()
    transaction = WeightTransaction(wrapper, checkpoint=CHECKPOINT, version=0, initial=True)
    with pytest.raises(RuntimeError, match="readback"):
        transaction.consume(stream({"norm.weight": torch.zeros(2)}, version=0), True)
    assert not wrapper.loads


@pytest.mark.parametrize(
    "value",
    [
        torch.ones(2),
        torch.zeros(2, 2, dtype=torch.uint8),
        torch.tensor(list(b'{"x":1,"x":2}'), dtype=torch.uint8),
        torch.tensor(list(b"[]"), dtype=torch.uint8),
        torch.tensor([255], dtype=torch.uint8),
    ],
)
def test_invalid_metadata(value):
    with pytest.raises(ValueError):
        decode_metadata(value)


def test_invalid_header_and_sha256():
    tensor = torch.tensor([1.0, 2.0])
    assert descriptor(tensor)["sha256"] == hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
    header = dict(
        schema=1, version=0, checkpoint=CHECKPOINT, manifest={"norm.weight": descriptor(tensor)}
    )
    for key, value in [("shape", [-1]), ("dtype", "garbage"), ("sha256", "invalid")]:
        invalid = copy.deepcopy(header)
        invalid["manifest"]["norm.weight"][key] = value
        with pytest.raises(ValueError):
            validate_header(invalid)
    header["version"] = True
    with pytest.raises(ValueError):
        validate_header(header)


def test_checkpoint_identity_covers_frozen_bytes(tmp_path):
    (tmp_path / "config.json").write_text('{"num_hidden_layers":43}')
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"frozen-codes-and-scales")
    first = checkpoint_identity(tmp_path)
    path.write_bytes(b"different-frozen-codes-and-scales")
    assert checkpoint_identity(tmp_path) != first


def records():
    result = []
    for pp in range(2):
        for dp in range(4):
            ep = dp % 2
            manifest = {f"layers.{pp}.attn_norm.weight": descriptor(torch.tensor([pp]))}
            manifest[f"layers.{pp}.ffn.experts.{ep * 128}.w1.weight"] = descriptor(
                torch.tensor([ep])
            )
            result.append(
                dict(
                    rank=len(result),
                    pp=pp,
                    dp=dp,
                    ep=ep,
                    expert_dp=dp // 2,
                    version=1,
                    manifest=manifest,
                )
            )
    return result


def test_ep_shards_and_expert_dp_replicas_are_not_dense_replicas():
    owners, manifest = plan_exports(records(), pp_size=2, dense_dp=4, ep_size=2)
    assert len(manifest) == 6
    assert owners["layers.0.ffn.experts.128.w1.weight"] == 1
    assert owners["layers.1.attn_norm.weight"] == 4


@pytest.mark.parametrize(
    "failure",
    [
        "missing_rank",
        "duplicate_rank",
        "version",
        "ep_mapping",
        "missing_dense",
        "wrong_expert",
        "divergent",
        "duplicate_pp",
    ],
)
def test_ownership_failures(failure):
    rows = records()
    if failure == "missing_rank":
        rows.pop()
    elif failure == "duplicate_rank":
        rows[1] = rows[0]
    elif failure == "version":
        rows[1]["version"] = 2
    elif failure == "ep_mapping":
        rows[1]["ep"] = 0
    elif failure == "missing_dense":
        del rows[0]["manifest"]["layers.0.attn_norm.weight"]
    elif failure == "wrong_expert":
        rows[1]["manifest"]["layers.0.ffn.experts.0.w1.weight"] = descriptor(torch.ones(1))
    elif failure == "divergent":
        rows[0]["manifest"]["layers.0.attn_norm.weight"]["sha256"] = "0" * 64
    else:
        for row in rows[4:]:
            row["manifest"]["layers.0.attn_norm.weight"] = descriptor(torch.ones(1))
    with pytest.raises(ValueError):
        plan_exports(rows, pp_size=2, dense_dp=4, ep_size=2)
