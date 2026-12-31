# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Hy4.1-flash rollout checks that need neither vLLM nor a GPU."""

import dataclasses
import struct
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.hy41_flash import prefix_cache, rollout_logprobs
from rl_engine.integrations.hy41_flash.lora_targets import (
    FlashLoraLayout,
    LoraTargetError,
    check_adapter,
)
from tests.helpers import hy41_flash_fixture as fixture

pytestmark = pytest.mark.unit

LAYOUT = FlashLoraLayout.from_config(fixture.TEXT_CONFIG)
GROUPS = fixture.target_groups()


def _shapes(names, **kw):
    return {k: tuple(v.shape) for k, v in fixture.adapter_tensors(names, **kw).items()}


def _pair(name, n_in=512, n_out=512, rank=4):
    root = f"base_model.model.{name}"
    return {f"{root}.lora_A.weight": (rank, n_in), f"{root}.lora_B.weight": (n_out, rank)}


# ------------------------------------------------------------------ targets
def test_release_target_shapes():
    config = {
        **fixture.TEXT_CONFIG,
        **dict(hidden_size=3072, q_lora_rank=1024, num_attention_heads=32),
        **dict(swa_num_attention_heads=64, intermediate_size=13824, moe_intermediate_size=1536),
        **dict(routed_expert_hidden_size=1536, n_routed_experts=512),
    }
    targets = FlashLoraLayout.from_config({"text_config": config}).targets()
    shape = {n: (t.in_features, t.out_features) for n, t in targets.items()}
    assert shape["model.layers.0.self_attn.kv_a_proj_with_mqa"] == (3072, 576)
    assert shape["model.layers.0.self_attn.q_b_proj"] == (1024, 32 * 256)
    assert shape["model.layers.2.self_attn.q_b_proj"] == (1024, 64 * 256)
    assert shape["model.layers.2.self_attn.kv_b_proj"] == (512, 64 * 448)
    assert shape["model.layers.0.mlp.down_proj"] == (13824, 3072)
    assert shape["model.layers.1.mlp.routed_expert_down_proj"] == (3072, 1536)
    assert shape["model.layers.3.mlp.experts.511.down_proj"] == (1536, 1536)
    assert "model.layers.0.mlp.routed_expert_down_proj" not in shape
    assert "model.layers.1.mlp.gate_proj" not in shape


def test_groups_cover_every_target():
    assert sorted(n for names in GROUPS.values() for n in names) == sorted(LAYOUT.targets())
    assert len(GROUPS) == 23


@pytest.mark.parametrize("group", GROUPS)
def test_supported_target_alone(group):
    found = check_adapter(LAYOUT, _shapes(GROUPS[group]))
    assert {t.name for t in found} >= set(GROUPS[group])


@pytest.mark.parametrize(
    "name, reason",
    [
        ("lm_head", "frozen"),
        ("model.embed_tokens", "frozen"),
        ("model.layers.0.self_attn.compressed_indexer.query_projection", "indexer is frozen"),
        ("model.layers.0.self_attn.indexer.head_weight_projection", "indexer is frozen"),
        ("model.layers.1.mlp.gate", "router is frozen"),
        ("model.layers.1.engram_layer.value_proj", "Engram is frozen"),
        ("model.layers.1.hc_mlp_layer.hc_pre.hc_fn", "iHC"),
        ("model.hc_head.hc_head_fn", "iHC"),
        ("model.dfly_layers.0.mlp.up_proj", "draft layers"),
        ("vit.layers.0.self_attn.o_proj", "vision tower"),
        ("model.layers.1.mlp.experts", "name each expert"),
        ("model.layers.1.mlp.experts.gate_up_proj", "name each expert"),
        ("model.layers.0.self_attn.gate_proj", "self_attn.linear_gate"),
        ("model.layers.1.mlp.pre_expert_proj", "routed_expert_down_proj"),
        ("model.language_model.layers.0.self_attn.o_proj", "release names"),
        # right suffix, wrong place: vLLM's suffix check lets these through and drops them
        ("model.layers.0.mlp.routed_expert_down_proj", "no such module"),
        ("model.layers.0.mlp.shared_experts.up_proj", "no such module"),
        ("model.layers.1.mlp.gate_proj", "no such module"),
        ("model.layers.4.self_attn.o_proj", "no such module"),
        ("model.layers.1.mlp.experts.32.gate_proj", "no such module"),
    ],
)
def test_unsupported_target_is_refused(name, reason):
    with pytest.raises(LoraTargetError, match=reason):
        check_adapter(LAYOUT, {**_shapes(GROUPS["sparse.o_proj"]), **_pair(name)})


@pytest.mark.parametrize(
    "key",
    [
        "base_model.model.model.layers.1.mlp.experts.base_layer.lora_A.weight",
        "base_model.model.model.embed_tokens.base_layer.weight",
        "base_model.model.model.layers.0.self_attn.o_proj.lora_magnitude_vector",
        "base_model.model.model.embed_tokens.lora_embedding_A",
    ],
)
def test_unknown_tensor_is_refused(key):
    with pytest.raises(LoraTargetError):
        check_adapter(LAYOUT, {**_shapes(GROUPS["sparse.o_proj"]), key: (4, 512)})


def test_partial_adapters_are_refused():
    kv_a = "model.layers.0.self_attn.kv_a_proj_with_mqa"
    with pytest.raises(LoraTargetError, match="expected"):  # the rope rows are missing
        check_adapter(LAYOUT, _pair(kv_a, 512, 512))
    only_a = {k: v for k, v in _pair(kv_a, 512, 576).items() if "lora_A" in k}
    with pytest.raises(LoraTargetError, match="only lora_A"):
        check_adapter(LAYOUT, only_a)
    experts = _shapes(GROUPS["experts.up_proj"])
    dropped = {k: v for k, v in experts.items() if "layers.2.mlp.experts.7.down_proj" not in k}
    with pytest.raises(LoraTargetError, match="1 of 32 down_proj adapters are missing"):
        check_adapter(LAYOUT, dropped)
    with pytest.raises(LoraTargetError, match="no LoRA tensors"):
        check_adapter(LAYOUT, {})


def test_peft_config_is_checked():
    shapes = _shapes(GROUPS["sparse.o_proj"])
    check_adapter(LAYOUT, shapes, {"target_modules": ["o_proj"]})
    with pytest.raises(LoraTargetError, match="'linear_gate' has no tensors"):
        check_adapter(LAYOUT, shapes, {"target_modules": ["o_proj", "linear_gate"]})
    with pytest.raises(LoraTargetError, match="modules_to_save"):
        check_adapter(LAYOUT, shapes, {"modules_to_save": ["lm_head"]})


# ------------------------------------------------------------------ prefix cache
def test_adapter_change_under_one_cache_key_is_refused(tmp_path):
    names = GROUPS["sparse.o_proj"]
    old = prefix_cache.adapter_digest(fixture.write_adapter(tmp_path, names, seed=1))
    assert old == prefix_cache.adapter_digest(fixture.write_adapter(tmp_path, names, seed=1))
    new = prefix_cache.adapter_digest(fixture.write_adapter(tmp_path, names, seed=2))
    assert old != new

    events = []
    guard = prefix_cache.PrefixCacheGuard(events.append)
    guard.check("policy", "/a", old)
    guard.check("policy", "/a", old)
    with pytest.raises(prefix_cache.StalePrefixCacheError, match="reset the prefix cache"):
        guard.check("policy", "/a", new)
    guard.check("policy", "/a", new, prefix_cache.adapter_salt(new))  # its own pages
    guard.invalidated("adapter update")
    guard.check("policy", "/a", new)
    assert [e.reason for e in events] == ["adapter update"]
    assert events[0].digests == tuple(sorted((old, new)))


# ------------------------------------------------------------------ rollout log-probs
class _Worker:
    """A ledger filled as the sampler fills it: one two-request batch per step."""

    def __init__(self):
        self.ledger = rollout_logprobs.LogprobLedger()
        ids, state = ["0-0a1b2c3d", "1-11111111"], [3, 0]
        steps = [([7, 9], [-0.5, -1.25], [1, 0]), ([8, 5], [-0.1, -2.0], [1, 1])]
        for tokens, logprobs, sampled in steps:
            self.ledger.append(
                ids, state, torch.tensor(tokens), torch.tensor(logprobs), torch.tensor(sampled)
            )

    def collective_rpc(self, method, args=()):
        assert method == "rlk_logprob_ledger"
        entries = {
            name: list(dataclasses.astuple(e)) for name, e in self.ledger.entries(*args).items()
        }
        return [{}, entries]  # a stage that does not sample, then the last

    llm_engine = SimpleNamespace(model_config=SimpleNamespace(logprobs_mode="raw_logprobs"))


def _output(request_id, tokens, logprobs, adapter):
    fp32 = torch.tensor(logprobs).tolist()
    steps = [{t: SimpleNamespace(logprob=v)} for t, v in zip(tokens, fp32)]
    completion = SimpleNamespace(token_ids=tokens, logprobs=steps)
    lora = SimpleNamespace(lora_int_id=adapter) if adapter else None
    return SimpleNamespace(request_id=request_id, outputs=[completion], lora_request=lora)


def test_records_match_the_sampler():
    worker = _Worker()
    outputs = [_output("0", [7, 8], [-0.5, -0.1], 3), _output("1", [5], [-2.0], 0)]
    first, second = rollout_logprobs.collect(worker, outputs)
    assert first.logprobs == struct.pack("<2f", -0.5, -0.1)
    assert (first.adapter_id, second.token_ids, second.values()) == (3, (5,), [-2.0])
    assert worker.ledger.entries(["0", "1"]) == {}  # dropped once read


def test_echoed_actor_scores_are_detected():
    worker = _Worker()
    rollout = rollout_logprobs.collect(worker, [_output("0", [7, 8], [-0.5, -0.1], 3)], drop=False)
    ledger = worker.ledger.entries(["0"])
    record = rollout[0]
    rollout_logprobs.check_source(record, ledger)

    def refused(match, **change):
        with pytest.raises(rollout_logprobs.LogprobSourceError, match=match):
            rollout_logprobs.check_source(dataclasses.replace(record, **change), ledger)

    one_ulp = struct.pack(
        "<2f", -0.5, float(torch.nextafter(torch.tensor(-0.1), torch.tensor(0.0)))
    )
    refused("FP32 bytes differ", logprobs=one_ulp)
    refused("capture id", capture_id="")  # equal values, but not from the sampler
    refused("no capture", request_id="9")
    refused("adapter 3, recorded as 4", adapter_id=4)
    refused("tokens", token_ids=(7, 9))
    with pytest.raises(rollout_logprobs.LogprobSourceError, match="FP32 bytes differ"):
        rollout_logprobs.collect(worker, [_output("0", [7, 8], [-0.5, -0.11], 3)], drop=False)


def test_only_fp32_values_are_recorded():
    with pytest.raises(ValueError, match="FP32"):
        rollout_logprobs.fp32_bytes([-0.1])  # an FP64 value


@pytest.mark.parametrize("value", [float("-inf"), float("inf"), float("nan")])
def test_nonfinite_values_are_refused(value):
    with pytest.raises(ValueError, match="finite"):
        rollout_logprobs.fp32_bytes([-0.5, value])
    # The sampler's own value is refused too, both on collection and in a finished record.
    worker = _Worker()
    worker.ledger.append(
        ["2-22222222"], [0], torch.tensor([4]), torch.tensor([value]), torch.tensor([1])
    )
    with pytest.raises(ValueError, match="finite"):
        rollout_logprobs.collect(worker, [_output("2", [4], [value], 0)], drop=False)
    ledger = worker.ledger.entries(["2"])
    entry = ledger["2"]
    record = rollout_logprobs.RolloutLogprobs(
        "2", entry.token_ids, entry.logprobs, "raw_logprobs", entry.adapter_id, entry.capture_id
    )
    with pytest.raises(rollout_logprobs.LogprobSourceError, match="finite"):
        rollout_logprobs.check_source(record, ledger)
