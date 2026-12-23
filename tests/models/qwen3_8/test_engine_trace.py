# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""The engine trace captures of Qwen3.8-27B, without the engines (RFC #954 row 04).

The captures themselves run only in the pinned VIME / Megatron / vLLM environment; these
tests cover the recorder they share and the files and flags they hand to the engines.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from rl_engine.models.qwen3_8 import megatron_trace, vllm_trace
from rl_engine.models.qwen3_8.operator_sites import GDN_LAYER, MODEL_SCOPE
from rl_engine.models.qwen3_8.trace_recorder import TraceRecorder, write_and_report
from rl_engine.runtime.provenance.operator_trace import OperatorTrace


class _Kernels:
    @staticmethod
    def conv(x):
        return x * 2, None


def _recorder(side="train", phase="forward"):
    recorder = TraceRecorder(OperatorTrace(side), "engine.native")
    recorder.phase, recorder.active = phase, True
    return recorder


def test_hooks_record_the_layer_scope_and_close_removes_them():
    recorder = _recorder()
    layer = torch.nn.Sequential(torch.nn.Linear(4, 4))
    recorder.layer_scope(layer, 2, GDN_LAYER)
    recorder.hook(layer[0], (("dense_gemm", "out_proj"),))
    layer(torch.ones(1, 4))
    (record,) = recorder.trace.records
    assert (record.layer_id, record.layer_type) == (2, GDN_LAYER)
    assert record.kernel_id == "torch.nn.modules.linear.Linear"
    assert recorder.scope == (None, MODEL_SCOPE)

    recorder.close()
    assert not layer._forward_hooks and not layer._forward_pre_hooks
    assert not layer[0]._forward_hooks


def test_backward_is_recorded_only_when_the_gradient_arrives():
    recorder = _recorder()
    recorder.backward = True
    used, unused = torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)
    recorder.hook(used, (("dense_gemm", "o_proj"),))
    recorder.hook(unused, (("dense_gemm", "out_proj"),))
    out = used(torch.ones(1, 4))
    unused(torch.ones(1, 4))
    out.sum().backward()
    assert {(r.phase, r.tensor_role) for r in recorder.trace.records} == {
        ("forward", "o_proj"),
        ("forward", "out_proj"),
        ("backward", "o_proj"),
    }
    kernels = {(r.phase, r.tensor_role): r.kernel_id for r in recorder.trace.records}
    assert kernels["forward", "o_proj"] == "torch.nn.modules.linear.Linear"
    assert kernels["backward", "o_proj"] is None


def test_wrapped_functions_are_named_after_the_kernel_and_restored():
    owner, original = SimpleNamespace(conv=_Kernels.conv), _Kernels.conv
    recorder = _recorder("rollout", "decode")
    recorder.state_slot = 3
    assert recorder.wrap(owner, "conv", (("gdn_causal_conv", "qkv"),))
    assert not recorder.wrap(owner, "absent", (("gdn_recurrence", "state"),))
    owner.conv(torch.ones(2))
    recorder.close()
    assert owner.conv is original

    (record,) = recorder.trace.records
    assert record.kernel_id.endswith("_Kernels.conv")
    assert (record.state_slot, record.kv_page) == (3, None)


def test_instance_attributes_fall_back_to_the_class_method_after_close():
    class Mixer:
        def gate(self, x):
            return x

    mixer, recorder = Mixer(), _recorder()
    recorder.wrap(mixer, "gate", (("gdn_gates_l2norm", "gates"),))
    mixer.gate(torch.ones(2))
    recorder.close()
    assert "gate" not in vars(mixer) and len(recorder.trace.records) == 1


def test_nothing_is_recorded_while_inactive():
    recorder = _recorder()
    recorder.active = False
    recorder.emit((("embedding", "tokens"),), "k", torch.ones(1))
    assert not recorder.trace.records


def test_write_and_report_fails_on_an_absent_site(tmp_path, capsys):
    recorder = _recorder("rollout", "prefill")
    recorder.emit((("embedding", "tokens"),), "k", torch.ones(1))
    assert write_and_report(recorder.trace.to_dict(), tmp_path, 4, "rollout") == 1
    assert (tmp_path / "rollout.json").is_file()
    assert "records=1 " in capsys.readouterr().out


def test_vllm_model_dir_is_a_text_only_view_of_the_fixture(tmp_path):
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "model.safetensors").write_bytes(b"weights")
    text = {"num_hidden_layers": 4, "hidden_size": 8}
    (fixture / "config.json").write_text(json.dumps({"text_config": text, "vision_config": {}}))

    work = vllm_trace.write_vllm_model_dir(fixture, tmp_path / "work")

    config = json.loads((work / "config.json").read_text())
    assert config["architectures"] == ["Qwen3_5ForCausalLM"]
    assert config["model_type"] == "qwen3_5_text" and "vision_config" not in config
    assert config["num_hidden_layers"] == 4
    assert (work / "model.safetensors").read_bytes() == b"weights"


def test_vllm_model_dir_follows_the_fixture_it_was_last_built_from(tmp_path):
    fixtures = []
    for name in ("l4", "l8"):
        fixture = tmp_path / name
        fixture.mkdir()
        (fixture / "model.safetensors").write_bytes(name.encode())
        (fixture / "config.json").write_text(json.dumps({"text_config": {}}))
        fixtures.append(fixture)

    for fixture in fixtures:
        work = vllm_trace.write_vllm_model_dir(fixture, tmp_path / "work")
    assert (work / "model.safetensors").read_bytes() == b"l8"

    with pytest.raises(ValueError, match="must differ"):
        vllm_trace.write_vllm_model_dir(fixtures[0], fixtures[0])
    assert (fixtures[0] / "model.safetensors").read_bytes() == b"l4"


def test_recipe_flags_name_the_native_gdn_and_the_fixture(tmp_path):
    argv = megatron_trace.recipe_argv(tmp_path, 8)
    assert argv[argv.index("--qwen-gdn-implementation") + 1] == "megatron"
    assert argv[argv.index("--num-layers") + 1] == "8"
    assert argv[argv.index("--load") + 1] == str(tmp_path)


def test_train_batch_needs_a_prompt():
    with pytest.raises(ValueError, match="non-empty prompt"):
        megatron_trace.train_batch([1, 2], 2)
