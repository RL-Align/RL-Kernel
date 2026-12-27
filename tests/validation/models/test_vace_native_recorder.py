# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json
import math
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from rl_engine.models.wan.fixtures import require_fixture
from rl_engine.validation.models import vace_native_inputs as contract
from tools.validation.models import vace_native_inputs as recorder

FIXTURE = require_fixture("vace-recipe", "wan2.1-vace-1.3b")
SIGMAS = FIXTURE["sampler"]["sigmas"]


def random(*shape, seed=0, dtype=torch.float32):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)).to(dtype)


def make_condition(references=2):
    """Kept and changed content of an all-zero video, references in front, and the mask."""
    video = random(1, 16, 9, 4, 4)
    images = [random(1, 16, 1, 4, 4, seed=1 + i) for i in range(references)]
    kept = torch.cat([*images[::-1], video], dim=2)
    changed = torch.cat([torch.zeros(1, 16, references, 4, 4), video], dim=2)
    mask = torch.ones(1, 64, 9 + references, 4, 4)
    mask[:, :, :references] = 0
    return torch.cat([kept, changed, mask], dim=1), images


@pytest.mark.parametrize("references", [0, 1, 2])
def test_condition_content(references):
    condition, images = make_condition(references)
    recorder.check_condition_content(condition, images)


@pytest.mark.parametrize("fault", ["order", "source video", "swapped image", "missing image"])
def test_wrong_condition_content(fault):
    condition, images = make_condition()
    if fault == "order":
        images = images[::-1]
    elif fault == "source video":  # Only the changed content shows a video under a mask of ones.
        condition[:, 16:32, 5] += 1
    elif fault == "swapped image":
        condition[:, :16, :2] = condition[:, :16, :2].flip(2)
    else:
        images = images[:1]
    with pytest.raises(ValueError, match="source video" if "video" in fault else "image"):
        recorder.check_condition_content(condition, images)


def scheduler_table(sigmas=SIGMAS, timesteps=FIXTURE["sampler"]["timesteps"]):
    return SimpleNamespace(
        sigmas=torch.tensor(sigmas, dtype=torch.float32),
        timesteps=torch.tensor(timesteps, dtype=torch.int64),
    )


def test_table():
    recorder.check_table(scheduler_table(), FIXTURE)


@pytest.mark.parametrize("fault", ["sigma", "length", "timestep", "dtype"])
def test_wrong_table(fault):
    table = scheduler_table()
    if fault == "sigma":
        table.sigmas[3] = torch.nextafter(table.sigmas[3], torch.tensor(0.0))
    elif fault == "length":
        table.sigmas = table.sigmas[1:]
    elif fault == "timestep":
        table.timesteps[2] += 1
    else:
        table.timesteps = table.timesteps.float()
    with pytest.raises(ValueError, match="table"):
        recorder.check_table(table, FIXTURE)


def sde_step(scheduler, velocity, timestep, sample, prev_sample):
    """Equation of the recipe in FP64, with its noise level ``sigma * sigma_max``."""
    i = scheduler.timesteps.tolist().index(timestep.item())
    table = scheduler.sigmas.double()
    sigma, dt, eta = table[i], table[i + 1] - table[i], table[1] * table[i]
    drift = sample.double() * (1 + eta**2 / (2 * sigma) * dt)
    mean = drift + velocity.double() * (1 + eta**2 * (1 - sigma) / (2 * sigma)) * dt
    std = eta * torch.sqrt(-dt)
    log_prob = -((prev_sample - mean) ** 2) / (2 * std**2) - torch.log(std)
    log_prob = (log_prob - math.log(math.sqrt(2 * math.pi))).mean(dim=(1, 2, 3, 4))
    return prev_sample, log_prob, mean, std


def make_rollout(steps=3):
    table = scheduler_table()
    shape = (1, 2, 3, 2, 2)
    rollout = SimpleNamespace(
        latents=[random(*shape, seed=99).double()],
        noise=[random(*shape, seed=i).double() for i in range(steps)],
        velocity={
            branch: [random(*shape, seed=10 * k + i).double() for i in range(steps)]
            for k, branch in ((1, "positive"), (2, "negative"))
        },
        log_probs=[],
    )
    for i in range(steps):
        negative, positive = (rollout.velocity[b][i] for b in ("negative", "positive"))
        velocity, zero = negative + 4.5 * (positive - negative), torch.zeros(shape).double()
        step = (table, velocity, table.timesteps[i : i + 1], rollout.latents[i])
        _, _, mean, std = sde_step(*step, zero)
        rollout.latents.append(mean + std * rollout.noise[i])
        rollout.log_probs.append(sde_step(*step, rollout.latents[-1])[1])
    return table, rollout


def test_replay():
    table, rollout = make_rollout()
    velocities, means = recorder.replay_steps(sde_step, table, rollout, 4.5)
    negative, positive = (rollout.velocity[b][1] for b in ("negative", "positive"))
    assert torch.equal(velocities[1], negative + 4.5 * (positive - negative))
    std = SIGMAS[1] * SIGMAS[1] * math.sqrt(SIGMAS[1] - SIGMAS[2])
    expected = rollout.latents[2] - std * rollout.noise[1]
    torch.testing.assert_close(means[1], expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("fault", ["roles", "noise", "latent", "log_prob", "scale", "neighbour"])
def test_wrong_replay(fault):
    table, rollout = make_rollout()
    scale = 4.5
    if fault == "roles":
        velocity = rollout.velocity
        velocity["positive"], velocity["negative"] = velocity["negative"], velocity["positive"]
    elif fault == "noise":
        rollout.noise[1], rollout.noise[2] = rollout.noise[2], rollout.noise[1]
    elif fault == "latent":
        rollout.latents[2] = rollout.latents[2] + 1e-9
    elif fault == "log_prob":
        rollout.log_probs[2] = rollout.log_probs[2] + 1e-9
    elif fault == "scale":
        scale = 5.0
    else:
        rollout.velocity["positive"][1] = rollout.velocity["positive"][0]
    with pytest.raises(RuntimeError, match="step"):
        recorder.replay_steps(sde_step, table, rollout, scale)


class Block(torch.nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, hidden, text, control=None):
        output = hidden * self.factor + text.mean()
        return output if control is None else (output.bfloat16(), control)


class Model(torch.nn.Module):
    """The call order of Diffusers: all control blocks, then the main blocks."""

    def __init__(self):
        super().__init__()
        self.vace_blocks = torch.nn.ModuleList(Block(2.0 + i) for i in range(2))
        self.blocks = torch.nn.ModuleList(Block(0.5) for _ in range(2))

    def forward(self, hidden_states, timestep, encoder_hidden_states):
        hints = [b(hidden_states, encoder_hidden_states, hidden_states) for b in self.vace_blocks]
        for block, (hint, _) in zip(self.blocks, hints, strict=True):
            hidden_states = block(hidden_states, encoder_hidden_states) + hint
        return (hidden_states,)


def call_model(order=("positive", "negative"), timesteps=((900, 900), (500, 500))):
    model, text = Model(), {"positive": random(1, 3, 4, seed=5), "negative": random(1, 3, 4)}
    hidden = random(1, 6, 4, seed=7)
    with recorder.Observer(model, text, hint_step=1) as seen:
        for pair in timesteps:
            for branch, timestep in zip(order, pair, strict=True):
                model(
                    hidden_states=hidden,
                    timestep=torch.tensor([timestep]),
                    encoder_hidden_states=text[branch].clone(),
                )
    return seen, hidden, text


def test_observer():
    seen, hidden, text = call_model()
    assert seen.branches == ("positive", "negative")
    assert seen.timesteps == [900, 500]
    # The digest rule of #1551, written out here.
    hint = (hidden * 3 + text["negative"].mean()).bfloat16()
    data = hint.view(torch.uint8).numpy().tobytes()
    digest = hashlib.sha256(b"bfloat16|(6, 4)|contiguous|" + data).digest()
    digests = seen.hint_digests(("negative", "positive"))
    assert digests.shape == (2, 2, 2, 32) and digests.dtype == torch.uint8
    assert bytes(digests[1, 0, 1].tolist()) == digest
    assert torch.equal(seen.hint_digests(("positive", "negative")), digests.flip(1))
    first = (hidden * 2 + text["positive"].mean()).bfloat16()
    assert torch.equal(seen.hints[0], first) and len(seen.hints) == 2
    assert [len(x) for x in seen.velocity.values()] == [2, 2]


@pytest.mark.parametrize(
    "calls",
    [
        {"order": ("positive", "positive")},
        {"timesteps": ((900, 500), (500, 500))},
        {"timesteps": ((500, 500), (900, 900))},
    ],
)
def test_wrong_pairs(calls):
    with pytest.raises(RuntimeError, match="CFG pair|decrease"):
        call_model(**calls)


def test_unknown_text():
    model, text = Model(), {"positive": random(1, 3, 4), "negative": random(1, 3, 4, seed=1)}
    with (
        pytest.raises(RuntimeError, match="neither prompt"),
        recorder.Observer(model, text, hint_step=0),
    ):
        model(
            random(1, 6, 4), timestep=torch.tensor([1]), encoder_hidden_states=text["positive"] * 2
        )


@pytest.mark.parametrize("fault", ["output", "blocking", "override"])
def test_refused_start(fault, tmp_path, monkeypatch):
    for name in ("CUDA_LAUNCH_BLOCKING", *recorder.common.UNSET_VARIABLES):
        monkeypatch.delenv(name, raising=False)
    recorder.check_start(tmp_path / "new")
    out = tmp_path / "new"
    if fault == "output":
        out.mkdir()
    else:
        name = {"blocking": "CUDA_LAUNCH_BLOCKING", "override": "NVIDIA_TF32_OVERRIDE"}[fault]
        monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match="exists|unset"):
        recorder.check_start(out)


EARLIER = {"run_id": "a", "vace-recipe": {"condition": "1", "positive": "2", "negative": "3"}}


def test_repeated_inputs():
    recorder.check_repeat(EARLIER, EARLIER | {"run_id": "b"}, "vace-recipe")


@pytest.mark.parametrize("fault", ["same process", "condition", "roles"])
def test_changed_inputs(fault):
    later = {"run_id": "b", "vace-recipe": dict(EARLIER["vace-recipe"])}
    if fault == "same process":
        later["run_id"] = "a"
    elif fault == "condition":
        later["vace-recipe"]["condition"] = "0"
    else:
        later["vace-recipe"] |= {"positive": "3", "negative": "2"}
    with pytest.raises(ValueError, match="process"):
        recorder.check_repeat(EARLIER, later, "vace-recipe")


LAYOUT = contract.CaseLayout("vace-recipe")
BLOCKS = ("vace_blocks.1", "blocks.1")


def test_adapter_covers_both_chains():
    adapter = recorder.make_adapter(LAYOUT)
    modules = {
        f"base_model.model.{chain}.{i}.attn{j}.{projection}"
        for chain, count in (("blocks", 30), ("vace_blocks", 15))
        for i in range(count)
        for j in (1, 2)
        for projection in ("to_q", "to_k", "to_v", "to_out.0")
    }
    assert len(modules) == 360
    assert adapter.keys() == {f"{m}.lora_{f}.weight" for m in modules for f in "AB"}
    assert all(value.dtype == torch.bfloat16 and value.any() for value in adapter.values())
    again = recorder.make_adapter(LAYOUT)
    assert all(torch.equal(value, again[name]) for name, value in adapter.items())
    assert len({contract.tensor_sha256(value) for value in adapter.values()}) == 720


def test_take_function(tmp_path):
    path = tmp_path / "heavy.py"
    path.write_text(
        "import not_installed\n\ndef add(x: missing.Type, y=1):\n    return x + y + z\n"
    )
    assert recorder.take_function(path, "add", {"z": 10})(5) == 16
    with pytest.raises(ValueError, match="subtract"):
        recorder.take_function(path, "subtract", {})


def backward_events(backend="flash", dtype="c10::BFloat16", calls=4):
    name = f"aten::_scaled_dot_product_{backend}_attention_backward"
    return [SimpleNamespace(name=name, input_dtypes=["float", dtype, dtype]) for _ in range(calls)]


def test_backward_kernel():
    noise = [SimpleNamespace(name="aten::_scaled_dot_product_flash_attention", input_dtypes=["x"])]
    found = recorder.check_backward(backward_events() + noise, 4, "flash", "c10::BFloat16")
    assert found == {"backend": "flash", "query_dtype": "c10::BFloat16", "calls": 4}


@pytest.mark.parametrize(
    "events",
    [
        [],
        backward_events(calls=3),
        backward_events(calls=5),
        backward_events(dtype="float"),
        backward_events("efficient"),
        backward_events(calls=3) + backward_events("efficient", calls=1),
        backward_events() + backward_events("fused", calls=1),
    ],
)
def test_wrong_backward_kernel(events):
    with pytest.raises(RuntimeError, match="backward"):
        recorder.check_backward(events, 4, "flash", "c10::BFloat16")


def test_fp32_attention():
    assert 0 < recorder.check_fp32_attention("cpu", tokens=64) < 1e-5


@pytest.mark.parametrize("fault", ["output", "gradient"])
def test_wrong_fp32_attention(monkeypatch, fault):
    right = torch.nn.functional.scaled_dot_product_attention

    def wrong(*args):
        output = right(*args)
        return output * 1.00002 if fault == "output" else output + 1e-4 * (output - output.detach())

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", wrong)
    with pytest.raises(RuntimeError, match="FP64"):
        recorder.check_fp32_attention("cpu", tokens=64)


def make_trajectory():
    return SimpleNamespace(
        all_latents=random(1, 3, 4, 2, 4, 4),
        all_timesteps=torch.tensor([[900, 500]]),
        prompt_embeds=random(1, 5, 16, seed=1),
        negative_prompt_embeds=random(1, 5, 16, seed=2),
        condition_latents=random(1, 12, 2, 4, 4, seed=3, dtype=torch.bfloat16),
        hint_scales=torch.ones(3),
    )


@pytest.mark.parametrize("arm", ["diffusers_bf16", "diffusers_fp32_adapter", "recipe_adapter"])
def test_arm_inputs(arm):
    trajectory = make_trajectory()
    inputs = recorder.arm_inputs(trajectory, arm, 1, "negative", "cpu")
    latent, rounded = trajectory.all_latents[:, 1], trajectory.all_latents[:, 1].bfloat16()
    assert not torch.equal(latent, rounded.float())
    assert torch.equal(inputs["hidden_states"], latent if arm == "recipe_adapter" else rounded)
    assert torch.equal(
        inputs["encoder_hidden_states"],
        (
            trajectory.negative_prompt_embeds.bfloat16()
            if arm == "diffusers_bf16"
            else trajectory.negative_prompt_embeds
        ),
    )
    assert inputs["timestep"].tolist() == [500] and inputs["timestep"].dtype == torch.int64
    dtype = torch.bfloat16 if arm == "diffusers_bf16" else torch.float32
    names = ("hidden_states", "control_hidden_states", "control_hidden_states_scale")
    assert all(inputs[name].dtype == dtype for name in names)


@pytest.fixture
def model():
    pytest.importorskip("diffusers")
    from diffusers import WanVACETransformer3DModel

    torch.manual_seed(0)
    model = WanVACETransformer3DModel(
        num_attention_heads=2, attention_head_dim=12, in_channels=4, out_channels=4, text_dim=16,
        freq_dim=32, ffn_dim=48, num_layers=4, vace_layers=[0, 1, 3], vace_in_channels=12,
    )  # fmt: skip
    # The projections of the hints start at zero.
    for block in model.vace_blocks:
        torch.nn.init.normal_(block.proj_out.weight, std=0.1)
    return model.requires_grad_(False)


def tiny_velocity(model, step=0):
    return model(**recorder.arm_inputs(make_trajectory(), "recipe", step, "positive", "cpu"))[0]


def test_cast_parameters(model):
    model.register_buffer("table", torch.ones(1) / 3)
    before = {name: value.clone() for name, value in model.named_parameters()}
    assert recorder.cast_parameters(model, torch.bfloat16) is model
    assert all(torch.equal(v, before[k].bfloat16()) for k, v in model.named_parameters())
    assert {value.dtype for value in model.parameters()} == {torch.bfloat16}
    assert model.table.dtype == torch.float32


def test_observed_hints_and_swap(model):
    with recorder.observed_hints(model) as hints:
        velocity = tiny_velocity(model)
    assert len(hints) == 3 and not torch.equal(hints[0], hints[1])
    with recorder.observed_hints(model, dict(enumerate(hints))):
        assert torch.equal(tiny_velocity(model), velocity)
    with recorder.observed_hints(model, {0: hints[1], 1: hints[0]}) as own:
        assert not torch.equal(tiny_velocity(model), velocity)
    assert torch.equal(own[0], hints[0])


def test_capture_and_replay_give_the_gradients_of_the_whole_model(model):
    """Oracle: one ordinary backward of the whole model without gradient checkpointing."""
    target = random(1, 4, 2, 4, 4, seed=9)
    kept = {}

    def keep(name):
        def hook(_, args, output):
            values = output if isinstance(output, tuple) else (output,)
            kept[name] = values
            for value in values:
                value.retain_grad()

        return hook

    hooks = [model.get_submodule(name).register_forward_hook(keep(name)) for name in BLOCKS]
    model.requires_grad_(True)
    (tiny_velocity(model) * target).sum().backward()
    for hook in hooks:
        hook.remove()
    expected = {name: value.grad for name, value in model.named_parameters()}
    model.requires_grad_(False)

    model.enable_gradient_checkpointing()

    def loss():
        with torch.no_grad():  # The other branch, which has no gradient, comes first.
            other = tiny_velocity(model, step=1)
        return ((tiny_velocity(model) - other) * target).sum()

    captured, outputs = recorder.capture_blocks(model, BLOCKS, loss)
    assert not any(value.requires_grad for value in model.parameters())
    names = {"vace_blocks.1": ("hint", "control_hidden_states"), "blocks.1": ("hidden_states",)}
    for block, values in kept.items():
        for name, value in zip(names[block], values, strict=True):
            assert torch.equal(outputs[f"{block}.output.{name}"], value)
            reference = value.grad
            if name == "control_hidden_states":  # Without the path through the hint of the block.
                reference = reference - values[0].grad @ model.vace_blocks[1].proj_out.weight
                assert reference.abs().max() > 1e-3
            gradient = captured[f"{block}.output_grad.{name}"]
            torch.testing.assert_close(gradient, reference, rtol=1e-4, atol=1e-6)
    assert "vace_blocks.1.input.hidden_states" not in captured

    result = recorder.replay_blocks(model, BLOCKS, captured, torch.float32, adapter=False)
    digests = {name: contract.tensor_sha256(value) for name, value in outputs.items()}
    recorder.check_digests(digests, result)
    weights = {k: v for k, v in result.items() if ".weight_grad." in k}
    assert {k.replace(".weight_grad", "") for k in weights} == {
        name for name in expected if name.startswith(tuple(f"{b}." for b in BLOCKS))
    }
    for name, value in weights.items():
        reference = expected[name.replace(".weight_grad", "")]
        torch.testing.assert_close(
            value, reference, rtol=1e-4, atol=1e-6, msg=lambda m, n=name: f"{n}: {m}"
        )

    other = {k: v.roll(1, -1) if k.endswith("input.temb") else v for k, v in captured.items()}
    with pytest.raises(RuntimeError, match="captured"):
        recorder.check_digests(
            digests, recorder.replay_blocks(model, BLOCKS, other, torch.float32, adapter=False)
        )


@pytest.fixture
def adapter(model, tmp_path):
    pytest.importorskip("peft")
    from safetensors.torch import save_file

    chains = {"blocks": model.blocks, "vace_blocks": model.vace_blocks}
    factors = {}
    for chain, blocks in chains.items():
        for i in range(len(blocks)):
            for module in contract._LORA_MODULES:
                name = f"base_model.model.{chain}.{i}.{module}.lora_"
                factors[f"{name}A.weight"] = random(32, 24, seed=len(factors), dtype=torch.bfloat16)
                factors[f"{name}B.weight"] = random(24, 32, seed=len(factors), dtype=torch.bfloat16)
    save_file(factors, tmp_path / "adapter_model.safetensors")
    recorder.write_adapter_config(tmp_path)
    return tmp_path


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_adapter_is_loaded_exactly(model, adapter, dtype):
    from safetensors.torch import load_file

    recorder.cast_parameters(model, dtype)
    before = tiny_velocity(model.float()) if dtype == torch.float32 else None
    peft = recorder.attach_adapter(model, adapter)
    stored = load_file(adapter / "adapter_model.safetensors")
    module = model.blocks[2].attn1.to_q
    prefix = "base_model.model.blocks.2.attn1.to_q.lora_"
    assert module.lora_A["default"].weight.dtype == dtype
    assert torch.equal(module.lora_B["default"].weight, stored[f"{prefix}B.weight"].to(dtype))
    if before is not None:
        after = tiny_velocity(model)
        assert not torch.equal(after, before)
        with peft.disable_adapter():
            assert torch.equal(tiny_velocity(model), before)
        # The adapter adds B A x with a factor of 1, as alpha is the rank.
        x = random(1, 3, 24, seed=5)
        update = x @ stored[f"{prefix}A.weight"].float().T @ stored[f"{prefix}B.weight"].float().T
        torch.testing.assert_close(module(x), module.base_layer(x) + update)


def test_incomplete_adapter(model, adapter):
    from safetensors.torch import load_file, save_file

    path = adapter / "adapter_model.safetensors"
    stored = load_file(path)
    path.unlink()
    save_file({k: v for k, v in stored.items() if ".vace_blocks.1." not in k}, path)
    with pytest.raises(ValueError, match="adapter"):
        recorder.attach_adapter(model, adapter)


def test_replay_with_adapter_has_only_its_factors(model, adapter):
    recorder.attach_adapter(model, adapter)
    captured, _ = recorder.capture_blocks(
        model, BLOCKS, lambda: tiny_velocity(model).square().sum()
    )
    result = recorder.replay_blocks(model, BLOCKS, captured, torch.float32, adapter=True)
    names = {
        f"{block}.weight_grad.{module}.lora_{factor}.weight"
        for block in BLOCKS
        for module in contract._LORA_MODULES
        for factor in "AB"
    }
    assert {k for k in result if ".weight_grad." in k} == names
    assert all(result[name].any() for name in names)


class FakeArm:
    """Velocity and hints that name their step and branch, with a fixed error in all of them."""

    def __init__(self, name, error):
        self.name, self.error = name, error

    def __call__(self, trajectory, step, branch, replacements=None, **changes):
        base = 1.0 + step + 100 * (branch == "positive")
        hints = [torch.full((1, 2, 4), base + i) * (1 + self.error) for i in range(15)]
        velocity = torch.full((1, 16, 1, 2, 2), base) * (1 + self.error)
        return velocity * (1 + len(replacements or {}) + 10 * len(changes)), hints


def test_measured_steps():
    layout = contract.CaseLayout("vace-recipe")
    trajectory = SimpleNamespace(condition_latents=random(1, 96, 1, 2, 2).bfloat16())
    trajectory.hint_scales = torch.ones(15)
    names = "diffusers_bf16", "diffusers_fp32", "diffusers_autocast"
    arms = [FakeArm(name, error) for name, error in zip(names, (0.25, 0.0, 0.5), strict=True)]
    result = recorder.measure_steps(layout, trajectory, arms, None)
    wanted = {k: v for k, v in layout.errors["base"].items() if "pass" not in k}
    assert {k: set(v) for k, v in result["errors"].items()} == {
        k: set(v) for k, v in wanted.items()
    }
    for errors in result["errors"].values():
        assert all(pair == pytest.approx([0.25, 0.25]) for pair in errors.values())
    controls = result["controls"]["step-03/positive"]
    assert controls["swapped_hints"] == pytest.approx([2, 2])
    assert controls["hint_scale_0.9"] == pytest.approx([10, 10])
    assert controls["swapped_hint_tensors"] == pytest.approx([1 / 111, 1 / 111])


def test_collected_order():
    collector, arm = recorder.Collector(), FakeArm("x", 0)
    calls = {(s, b): arm(None, s, b) for s in (0, 1) for b in ("positive", "negative")}
    for (_, branch), values in calls.items():
        collector.add(branch, *values)
    tensors = collector.tensors()
    for step in (0, 1):
        for index, branch in enumerate(("negative", "positive")):
            velocity, hints = calls[step, branch]
            assert torch.equal(tensors[branch][step], velocity[0])
            digests = torch.cat([recorder.tensor_digest(hint) for hint in hints])
            assert torch.equal(tensors["hint_digests"][step, index], digests)
    seen = SimpleNamespace(
        cfg_branches=("positive", "negative"), hint_digests=tensors["hint_digests"].flip(1)[None]
    )
    assert recorder._same_hints(seen, tensors["hint_digests"])
    seen.cfg_branches = ("negative", "positive")
    assert not recorder._same_hints(seen, tensors["hint_digests"])


@pytest.mark.parametrize("fault", [False, True])
def test_replay_kernels(fault, monkeypatch):
    found = []
    monkeypatch.setattr(
        recorder.common,
        "check_attention",
        lambda events, calls, **kernel: found.append((len(events), calls, kernel)),
    )
    events = backward_events() + backward_events("efficient", "float", 1) * fault
    events += [SimpleNamespace(name="aten::_scaled_dot_product_flash_attention")] * 4
    if fault:
        with pytest.raises(RuntimeError, match="expected 4 flash backward calls"):
            recorder.replay_kernels(events, torch.bfloat16)
        return
    recorder.replay_kernels(events, torch.bfloat16)
    # The calls of the backward do not count as calls of the forward.
    assert found == [(4, 4, {"backend": "flash", "dtype": "c10::BFloat16"})]


def test_result_is_not_replaced(tmp_path):
    layout = contract.CaseLayout("vace-noref")
    recorder.write_result(tmp_path, layout, "recipe", 0.0, runs={})
    with pytest.raises(FileExistsError):
        recorder.write_result(tmp_path, layout, "recipe", 0.0, runs={})


def omni_checkpoint(tmp_path):
    """Released weights by their names, the parameters of the engine that hold them, the folder."""
    names = ("scale_shift_table", "blocks.0.scale_shift_table", "blocks.0.ffn.net.0.proj.weight")
    names += ("blocks.0.ffn.net.2.weight", "vace_blocks.0.attn2.to_out.0.bias")
    names += tuple(f"blocks.0.attn1.to_{k}.weight" for k in "qkv")
    released = {name: random(2, 4, seed=i) for i, name in enumerate(names)}
    (tmp_path / "transformer").mkdir()
    save_file(released, tmp_path / "transformer/model.safetensors")
    ours = ("output_scale_shift_prepare.scale_shift_table", "blocks.0.scale_shift_table")
    ours += ("blocks.0.ffn.net_0.proj.weight", "blocks.0.ffn.net_2.weight")
    ours += ("vace_blocks.0.attn2.to_out.bias",)
    engine = {k: released[name].bfloat16() for k, name in zip(ours, names)}
    fused = torch.cat([released[name] for name in names[-3:]])
    return released, engine | {"blocks.0.attn1.to_qkv.weight": fused.bfloat16()}, tmp_path


def test_omni_weights(tmp_path):
    released, engine, folder = omni_checkpoint(tmp_path)
    model = SimpleNamespace(named_parameters=engine.items)
    assert recorder.omni_weights(model, folder) == contract.weights_record(
        {name: value.bfloat16() for name, value in released.items()}
    )


@pytest.mark.parametrize("fault", ["roles", "value", "missing", "dtype"])
def test_wrong_omni_weights(fault, tmp_path):
    released, engine, folder = omni_checkpoint(tmp_path)
    name = "blocks.0.attn1.to_qkv.weight"
    if fault == "roles":
        engine[name] = engine[name].roll(2, 0)
    elif fault == "value":
        engine[name][0, 0] *= 2
    elif fault == "missing":
        del engine["blocks.0.ffn.net_2.weight"]
    else:
        engine = {k: v.float() for k, v in engine.items()}
    with pytest.raises(ValueError, match="other weights"):
        recorder.omni_weights(SimpleNamespace(named_parameters=engine.items), folder)


@pytest.mark.parametrize("branch", ["negative", "positive"])
def test_omni_inputs(branch):
    trajectory = make_trajectory()
    trajectory.hint_scales = torch.tensor([1.0, 0.5, 0.25])
    inputs = recorder.omni_inputs(trajectory, 1, branch, "cpu")
    expected = recorder.arm_inputs(trajectory, "diffusers_bf16", 1, branch, "cpu")
    assert inputs.pop("vace_context_scale") == [1.0, 0.5, 0.25]
    assert torch.equal(inputs.pop("vace_context"), expected.pop("control_hidden_states"))
    del expected["control_hidden_states_scale"]
    assert inputs.pop("return_dict") is expected.pop("return_dict") is False
    assert inputs.keys() == expected.keys()
    for name, value in inputs.items():
        assert value.dtype == expected[name].dtype and torch.equal(value, expected[name])


class FakeOmni(FakeArm):
    def __call__(self, trajectory, step, branch, timestep=None):
        velocity, hints = super().__call__(trajectory, step, branch)
        change = 1 if timestep is None else timestep
        return velocity * change, [hint * change for hint in hints]


@pytest.mark.parametrize("fixture", ["vace-noref", "vace-long"])
def test_measured_omni(fixture, tmp_path):
    layout, trajectory = contract.CaseLayout(fixture), None
    for name, error in (("diffusers_bf16", 0.0), ("diffusers_fp32", 1.0)):
        collector, arm = recorder.Collector(), FakeArm(name, error)
        for step in layout.steps:
            for branch in contract.BRANCHES:
                collector.add(branch, *arm(trajectory, step, branch))
        hints = dict(zip(layout.hint_names, arm(None, layout.hint_step, "positive")[1]))
        for folder, tensors in (("velocity", collector.tensors()), ("hints", hints)):
            (tmp_path / folder).mkdir(exist_ok=True)
            save_file(tensors, tmp_path / folder / f"{name}.safetensors")
    tensors, report = recorder.measure_omni(layout, trajectory, FakeOmni("omni", 0.5), tmp_path)
    places = {f"step-{s:02d}/{b}" for s in layout.steps for b in contract.BRANCHES}
    assert report["differences"].keys() == report["controls"].keys() == places
    for found in report["differences"].values():
        assert found["diffusers_bf16"] == pytest.approx([0.5, 0.5])
        assert found["diffusers_fp32"] == pytest.approx([0.25, 0.25])
        assert found["same_hints"] is False
    for arm, error in (("diffusers_bf16", 0.5), ("diffusers_fp32", 0.25)):
        found = report["hint_differences"][arm]
        assert found.keys() == set(layout.hint_names)
        assert all(value == pytest.approx([error, error]) for value in found.values())
    # The control of a step takes the timestep of the next one, and the last step the one before.
    timesteps = layout.fixture["sampler"]["timesteps"]
    others = [*timesteps[1:], timesteps[-2]]
    for step in layout.steps:
        found = report["controls"][f"step-{step:02d}/negative"]["other_timestep"]
        assert found == pytest.approx([1.5 * others[step] - 1] * 2)
    assert torch.equal(tensors["negative"][0], FakeArm("x", 0.5)(None, 0, "negative")[0][0])
    same = recorder.measure_omni(layout, trajectory, FakeOmni("omni", 0.0), tmp_path)[1]
    assert all(found["same_hints"] is True for found in same["differences"].values())


@pytest.mark.parametrize("tf32", [False, True])
def test_omni_run_record(tf32, monkeypatch):
    backend = SimpleNamespace(matmul=SimpleNamespace(allow_tf32=tf32))
    monkeypatch.setattr(torch.backends, "cuda", backend)
    run = recorder.run_record(
        "omni",
        "c",
        kernels={"forward": {"backend": "flash", "query_dtype": "c10::BFloat16", "calls": 90},
                 "backward": None},
        identity={"versions": {"torch": "1", "diffusers": "2"}, "gpu": "A B", "sm": [12, 0]},
        sources={"vllm_omni": {}},
        adapter_sha256="none",
        **contract.weights_record({"x": torch.ones(1, dtype=torch.bfloat16)}),
    )  # fmt: skip
    contract.check_run("omni", run, "c")
    assert run["program"] == "vllm-omni" and run["flags"]["matmul_allow_tf32"] is tf32


def process_result(process, stored, arms):
    return {
        "process_id": process,
        "stored": stored,
        "minutes": 1,
        "peak_reserved_bytes": 2,
        "load_average": 3,
        "runs": {arm: f"{arm} of {process}" for arm in arms},
        "errors": process,
        "report": {},
    }


def test_merged_results():
    limits = ("diffusers_bf16", "diffusers_bf16/blocks")
    results = [
        ("diffusers", process_result("a", False, (*limits, "diffusers_autocast"))),
        ("diffusers", process_result("b", True, (*limits, "diffusers_autocast"))),
        ("recipe", process_result("c", True, ("recipe",))),
    ]
    metrics, runs = recorder.merge_results(results, {}, "condition")
    assert metrics["processes"] == {
        x: {"runs": {arm: f"{arm} of {x}" for arm in limits}, "errors": x} for x in "ab"
    }
    assert runs == results[1][1]["runs"] | {"recipe": "recipe of c"}
    assert metrics["report"]["processes"].keys() == set("abc")
    with pytest.raises(ValueError, match="twice"):
        recorder.merge_results([*results, results[0]], {}, "condition")
    with pytest.raises(ValueError, match="must have stored"):
        recorder.merge_results([results[0], results[2]], {}, "condition")
    omni = [("omni", process_result(x, True, ("omni",))) for x in "de"]
    metrics, with_omni = recorder.merge_results([*results, omni[0]], {}, "condition")
    assert with_omni == runs | {"omni": "omni of d"}
    assert metrics["processes"].keys() == set("ab")
    with pytest.raises(ValueError, match="must have stored"):
        recorder.merge_results([*results, *omni], {}, "condition")
    results[0][1]["stored"] = True
    with pytest.raises(ValueError, match="must have stored"):
        recorder.merge_results(results, {}, "condition")


def test_refused_finish_can_run_again(tmp_path, monkeypatch):
    layout = contract.CaseLayout("vace-noref")
    (tmp_path / layout.case_id).mkdir()
    recorded = {"runs": {"record": {"condition_sha256": "c"}}, "encoding": {}}
    (tmp_path / f"{layout.case_id}.record.json").write_text(json.dumps(recorded))
    monkeypatch.setattr(recorder, "program_differences", lambda *_: {})
    monkeypatch.setattr(recorder, "merge_results", lambda *_: ({"processes": {}}, {}))
    metrics = tmp_path / layout.case_id / contract.METRICS
    args = SimpleNamespace(set=tmp_path, runs=tmp_path, fixtures=["vace-noref"])

    def refuse(*_, **__):
        assert metrics.exists()
        raise ValueError("refused")

    monkeypatch.setattr(contract, "write_manifest", refuse)
    for _ in range(2):
        with pytest.raises(ValueError, match="refused"):
            recorder.finish(args)
        assert not metrics.exists()
    monkeypatch.setattr(contract, "write_manifest", lambda *_, **__: "digest")
    recorder.finish(args)
    assert metrics.exists()
    with pytest.raises(FileExistsError):
        recorder.finish(args)
    assert metrics.exists()
