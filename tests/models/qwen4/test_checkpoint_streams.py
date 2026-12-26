# SPDX-License-Identifier: Apache-2.0
"""The normal IPC path and separate PLE stream share one verl update callback."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from rl_engine.models.qwen4 import checkpoint as ck
from rl_engine.models.qwen4 import checkpoint_streams as streams
from rl_engine.models.qwen4 import tp_readback

REV = ck.REVISIONS["huggingface"]
NAME = "model.language_model.layers.0.linear_attn.A_log"
BUFFER = ck._EMBEDDING + "layer_multipliers"


class _Receiver:
    _is_engram_model = True
    _engram_weights_loaded = False

    def __init__(self):
        self.model_runner = SimpleNamespace(
            vllm_config=SimpleNamespace(engram_config=SimpleNamespace(disk_offload=False)),
            get_model=lambda: self.model,
        )
        self.model = {}

    def _update_weights(self, weights, peft_config, base_sync_done):
        self.last_batch = weights
        for key, value in weights:
            self.model[key] = value.clone()

    def _load_engram_weights_from_safetensors(self):
        self._update_weights([(BUFFER, torch.arange(3))], None, False)
        self._engram_weights_loaded = True

    def update_weights_from_ipc(self, weights, *, reload=True, fail=False, widen=False):
        self._update_weights(weights, None, False)
        if reload:
            self._load_engram_weights_from_safetensors()
        if fail:
            raise RuntimeError("finish_reload failed")
        if widen:
            self.model[NAME] = self.model[NAME].float()


class _Worker(streams.CheckpointReloadMixin, _Receiver):
    pass


@pytest.mark.parametrize("widen", [False, True])
def test_export_ipc_and_ple_observed_separately(monkeypatch, widen):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(get_tp_group=lambda: SimpleNamespace(cpu_group="TP")),
    )

    def read(model, *, revision, moe_backend, cpu_group, fp32_a_log):
        assert cpu_group == "TP" and moe_backend == "flashinfer_cutlass"
        assert fp32_a_log is widen
        capture = ck.WeightCapture("rollout", revision=revision, fp32_a_log=fp32_a_log)
        for key, value in model.items():
            capture.record(key, value)
        return capture.to_dict()

    monkeypatch.setattr(tp_readback, "capture_rollout_tp2", read)
    weight = torch.arange(32).bfloat16()
    engine = SimpleNamespace(get_per_tensor_param=lambda: ([(NAME, weight)], None))
    sync = ck.WeightCapture("sync", revision=REV)
    export, peft = streams.observe_veomni_export(engine, sync)
    assert peft is None and not sync.tensors
    worker = _Worker()
    worker.start_checkpoint_audit(REV)
    worker.update_weights_from_ipc(list(export), widen=widen)
    weight.zero_()
    if widen:
        worker.model[NAME].view(torch.int32)[0] ^= 1
        report = worker.finish_checkpoint_audit(fp32_a_log=True)
    else:
        report = worker.finish_checkpoint_audit()
    second = dict(report, rollout=None)
    result = streams.merge_rollout_workers([report, second], sync=sync.to_dict())
    assert result["ple_stream"]["tensors"].keys() == {BUFFER}
    assert sync.tensors.keys() == {NAME}
    assert sync.tensors[NAME] == ck._tensor_record(torch.arange(32).bfloat16())
    observed = result["rollout"]["tensors"][NAME]
    if widen:
        assert observed != ck._widened_record(torch.arange(32).bfloat16())
    else:
        assert observed == sync.tensors[NAME]
    for field, reason in (("sync", "IPC differs"), ("ple_stream", "reload differs")):
        with pytest.raises(ValueError, match=reason):
            streams.merge_rollout_workers(
                [report, dict(second, **{field: {}})], sync=sync.to_dict()
            )
    with pytest.raises(RuntimeError, match="no completed"):
        worker.finish_checkpoint_audit()


@pytest.mark.parametrize("batch_type", [list, tuple])
def test_audit_preserves_receiver_batch(batch_type):
    worker = _Worker()
    worker.start_checkpoint_audit(REV)
    batch = batch_type([(NAME, torch.ones(32).bfloat16())])
    worker._update_weights(batch, None, False)
    assert worker.last_batch is batch
    assert worker._audit["sync"].tensors[NAME] == ck._tensor_record(worker.model[NAME])


def test_audit_rejects_iterator_before_consumption():
    worker = _Worker()
    worker.start_checkpoint_audit(REV)
    batch = [(NAME, torch.ones(32).bfloat16())]
    weights = (pair for pair in batch)
    with pytest.raises(TypeError, match="list or tuple"):
        worker.update_weights_from_ipc(weights)
    assert next(weights) is batch[0]
    assert not worker.model and worker._audit is None
    with pytest.raises(RuntimeError, match="no completed"):
        worker.finish_checkpoint_audit()


def test_unaudited_update_passes_iterator_through():
    worker = _Worker()
    weights = iter([(NAME, torch.ones(32).bfloat16())])
    worker._update_weights(weights, None, False)
    assert worker.last_batch is weights
    assert NAME in worker.model


def test_direct_update_invalidates_completed_audit():
    worker = _Worker()
    worker.start_checkpoint_audit(REV)
    worker.update_weights_from_ipc([(NAME, torch.ones(32).bfloat16())])
    with pytest.raises(RuntimeError, match="before checkpoint readback"):
        worker._update_weights([(NAME, torch.zeros(32).bfloat16())], None, False)
    assert worker.model[NAME].all()
    assert worker._audit is None
    with pytest.raises(RuntimeError, match="no completed"):
        worker.finish_checkpoint_audit()


@pytest.mark.parametrize("failure", ["peft", "record", "receiver"])
def test_failed_direct_update_allows_fresh_audit(failure):
    worker = _Worker()
    worker.start_checkpoint_audit(REV)
    batch = [(NAME, torch.ones(32).bfloat16())]
    if failure == "peft":
        with pytest.raises(ValueError, match="PEFT"):
            worker._update_weights(batch, {}, False)
    elif failure == "record":
        with pytest.raises(ValueError, match="duplicate tensor"):
            worker._update_weights(batch + batch, None, False)
    else:
        error = RuntimeError("receiver failed")
        with patch.object(_Receiver, "_update_weights", side_effect=error):
            with pytest.raises(RuntimeError, match="receiver failed"):
                worker._update_weights(batch, None, False)
    with pytest.raises(RuntimeError, match="no completed"):
        worker.finish_checkpoint_audit()
    worker.start_checkpoint_audit(REV)
    worker.update_weights_from_ipc(batch)
    assert worker._audit_ready


def test_skip_reload_failure_or_repeated_ipc_cannot_pass():
    batch = [(NAME, torch.ones(32).bfloat16())]
    for kw, reason in (({"reload": False}, "separate PLE"), ({"fail": True}, "finish_reload")):
        worker = _Worker()
        worker.start_checkpoint_audit(REV)
        with pytest.raises(RuntimeError, match=reason):
            worker.update_weights_from_ipc(batch, **kw)
        with pytest.raises(RuntimeError, match="no completed"):
            worker.finish_checkpoint_audit()
    worker = _Worker()
    worker.start_checkpoint_audit(REV)
    worker.update_weights_from_ipc(batch)
    with pytest.raises(RuntimeError, match="second IPC"):
        worker.update_weights_from_ipc(batch)
    with pytest.raises(RuntimeError, match="no completed"):
        worker.finish_checkpoint_audit()


def test_insist_on_non_disk_dummy_reload():
    worker = _Worker()
    worker.model_runner.vllm_config.engram_config.disk_offload = True
    with pytest.raises(ValueError, match="disk-backed"):
        worker.start_checkpoint_audit(REV)
    worker = _Worker()
    worker._engram_weights_loaded = True
    with pytest.raises(ValueError, match="dummy-initialized"):
        worker.start_checkpoint_audit(REV)


def test_check_actor_settings_before_registration(monkeypatch):
    config = SimpleNamespace(
        mixed_precision=False,
        enable_fsdp_offload=False,
        ep_sharded_stream_load=True,
        broadcast_model_weights_from_rank0=False,
        freeze_ple_embeddings=True,
        frozen_ple_dtype="bfloat16",
        expert_parallel_size=2,
        ple_parallel_size=2,
        ulysses_parallel_size=1,
    )
    for field in (
        "mixed_precision",
        "enable_fsdp_offload",
        "ep_sharded_stream_load",
        "broadcast_model_weights_from_rank0",
        "freeze_ple_embeddings",
        "frozen_ple_dtype",
    ):
        invalid = SimpleNamespace(**{**vars(config), field: None})
        with pytest.raises(ValueError, match=field):
            streams.register_veomni_actor(invalid)
    module = SimpleNamespace(
        VeOmniBringupConfig=SimpleNamespace, register_qwen4_verl_veomni=lambda cfg: cfg
    )
    monkeypatch.setitem(
        sys.modules, "rl_engine.integrations.qwen4.verl_veomni.registration", module
    )
    assert vars(streams.register_veomni_actor(config)) == {
        "ep_size": 2,
        "ple_parallel_size": 2,
        "sp_size": 1,
    }
