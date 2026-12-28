# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from rl_engine.models.wan import require_fixture
from rl_engine.validation.models import wan_reference as native
from rl_engine.validation.models.native_reference import differences
from tools.validation.models import wan_native_reference as wan


def test_differences_rejects_unpaired_or_broadcastable_taps():
    observed = {"q": torch.ones(1, 3)}
    with pytest.raises(ValueError, match="unpaired"):
        differences(observed, {"k": torch.ones(1, 3)})
    with pytest.raises(ValueError, match="q:"):
        differences(observed, {"q": torch.ones(3)})


def test_latent_seed_does_not_advance_window_or_sde_noise():
    fixture = require_fixture("wan5-recipe", "wan2.2-ti2v-5b")
    fixture["latent"] = dict(channels=1, frames=1, height=2, width=2)
    rng, x, window = native.initial_conditions(fixture, 123, 456, "cpu")
    expected = torch.Generator().manual_seed(456)
    start = int(torch.randint(0, 4, (1,), generator=expected))
    assert window == range(start, start + 2)
    assert torch.equal(x, torch.randn(x.shape, generator=torch.Generator().manual_seed(123)))
    assert torch.equal(rng.get_state(), expected.get_state())


def test_compiled_trace_requires_real_regions_and_lowered_sdpa():
    events = [SimpleNamespace(name="aten::_scaled_dot_product_flash_attention")] * 2
    with pytest.raises(RuntimeError, match="compiled"):
        wan.execution(events, 1, compiled=True, rollout=False)
    events.append(SimpleNamespace(name="Torch-Compiled Region: 0/0"))
    assert wan.execution(events, 1, compiled=True, rollout=False)["sdpa_calls"] == 2


def test_rotary_requires_positive_dispatch_evidence(monkeypatch):
    events = [
        SimpleNamespace(
            name="aten::scaled_dot_product_attention", device_type=torch.autograd.DeviceType.CPU
        )
    ] * 2
    trace = SimpleNamespace(events=lambda: events)
    monkeypatch.setattr(torch.profiler, "profile", lambda: nullcontext(trace))

    def forward_native():
        pass

    rotary = SimpleNamespace(forward_native=forward_native)

    class Model:
        blocks = [SimpleNamespace(attn1=SimpleNamespace(rotary_embedding=rotary))]

        def __call__(self, fallback=False):
            if fallback:
                for _ in range(2):
                    rotary.forward_native()

    cuda = torch.autograd.DeviceType.CUDA
    events.append(SimpleNamespace(name="other_kernel", device_type=cuda))
    with pytest.raises(RuntimeError, match="rotary"):
        wan.trace_forward(Model(), {}, rollout=True)
    _, info = wan.trace_forward(Model(), {"fallback": True}, rollout=True)
    assert info["rotary_path"] == "forward_native"
    events.extend([SimpleNamespace(name="rotary_kernel", device_type=cuda)] * 2)
    _, info = wan.trace_forward(Model(), {}, rollout=True)
    assert info["rotary_path"] == "vllm_flash_attn"


def test_capture_requires_one_passive_call_per_tap(monkeypatch):
    rng = torch.Generator().manual_seed(42)
    inputs = {"hidden_states": torch.zeros(1)}
    hooks = MagicMock()
    payload = {"tensors": {"output": inputs["hidden_states"]}}

    class Model(torch.nn.Module):
        def forward(self, hidden_states):
            return (hidden_states,)

    def capture(effect):
        model = Model()
        hooks.register_module_tap.side_effect = lambda *a, **kw: model.register_forward_hook(effect)
        return wan.capture_once(model, inputs, {"patch": model}, hooks, rollout=False, rng=rng)

    monkeypatch.setattr(wan, "trace_forward", lambda model, inputs, **kw: (model(**inputs), {}))
    for count in (0, 2):
        hooks.get_captured_payloads.return_value = [payload] * count
        with pytest.raises(RuntimeError, match=f"patch, got {count}"):
            capture(lambda *args: None)
    hooks.get_captured_payloads.return_value = [payload]
    tensors, _ = capture(lambda *args: None)
    assert tensors["patch"] is payload["tensors"]
    with pytest.raises(RuntimeError, match="model output"):
        capture(lambda module, args, out: (-out[0],))

    for generator in (torch.default_generator, rng):

        def draw_noise(*args, g=generator):
            torch.rand(1, generator=g)

        before = generator.get_state()
        with pytest.raises(RuntimeError, match="RNG"):
            capture(draw_noise)
        assert torch.equal(generator.get_state(), before)


def test_scores_same_rollout_action_only_in_sde_window(monkeypatch):
    targets = []

    class Scheduler:
        timesteps = torch.tensor([900.5, 800.5])

        def set_begin_index(self, index):
            self.step_index = index

        def step(self, velocity, t, x, *, generator, return_logprobs, **kwargs):
            assert return_logprobs == (self.step_index == 1)
            self.step_index += 1
            action = x + velocity + torch.rand(1, generator=generator)
            return action, action if return_logprobs else None, x + velocity, None

        def sample_previous_step(self, *, sample, model_output, prev_sample, **kw):
            assert kw["timestep"].item() in (900.5, 800.5)
            targets.append(prev_sample)
            score = prev_sample - model_output if kw.get("return_logprobs", True) else None
            return prev_sample, score, sample + model_output, None

    def inputs(trainer, cfg, x, t, prompts):
        return ({"timestep": t.long()},), ({"timestep": t},)

    def predict(model, inputs, scale, step=None):
        return inputs[0]["timestep"] + model

    monkeypatch.setattr(native, "model_inputs", inputs)
    monkeypatch.setattr(native, "predict", predict)
    monkeypatch.setattr(wan, "predict", predict)
    cfg = SimpleNamespace(
        pipeline=SimpleNamespace(true_cfg_scale=5, num_inference_steps=2),
        algo=SimpleNamespace(noise_level=1.2, sde_type="dance_sde"),
    )
    setup = native.SamplingPlan(
        cfg, Scheduler(), torch.Generator().manual_seed(42), torch.zeros(1), range(1, 2)
    )
    first, last = wan.run_pair(0, 0, None, setup)
    assert "logp" not in first and "actor_logp" not in first
    assert torch.equal(last["latent"], first["next_latent"])
    assert torch.equal(last["actor_logp"], last["next_latent"] - last["actor_velocity"])
    assert torch.equal(wan.run_pair(0, 0, None, setup)[1]["logp"], last["logp"])
    delta = wan.compile_delta(1, (None, None), setup, [first, last])
    assert delta["steps"] == [1] and delta["max_abs_logp"] == 1
    assert all(torch.equal(v, last["next_latent"]) for v in targets[-2:])

    rows = [first, last]
    wan.validate_trajectory(rows, setup)
    for bad, reason in (
        ([first], "steps"),
        ([first, first], "timesteps"),
        ([dict(first, logp=last["logp"]), last], "SDE window"),
        ([first, dict(last, actor_logp=None)], "SDE window"),
        ([first, dict(last, logp=torch.ones(2))], "SDE window"),
    ):
        with pytest.raises(ValueError, match=reason):
            wan.summarize(bad, bad, setup)
        with pytest.raises(ValueError, match=reason):
            wan.summarize(rows, bad, setup)
