# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json
import math
from contextlib import nullcontext
from copy import deepcopy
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


def test_mask_of_another_number_of_images():
    condition, images = make_condition()
    condition[:, 32:, 1] = 1  # The content of both images is right.
    with pytest.raises(ValueError, match="1 latent frames without mask"):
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


class Fixed:
    """A backend that ignores what is set."""

    allow_tf32 = property(lambda self: True, lambda self, value: None)
    benchmark = deterministic = False


@pytest.fixture
def backends(monkeypatch):
    def use(matmul, cudnn):
        monkeypatch.setattr(torch.backends, "cuda", SimpleNamespace(matmul=matmul))
        monkeypatch.setattr(torch.backends, "cudnn", cudnn)

    def switch():
        return SimpleNamespace(allow_tf32=True, benchmark=False, deterministic=False)

    use(switch(), switch())
    return SimpleNamespace(use=use, switch=switch)


def tf32_flags(flags=None):
    flags = flags or recorder.read_flags()
    return [flags["matmul_allow_tf32"], flags["cudnn_allow_tf32"]]


def test_fp32_attention(backends, monkeypatch):
    found, right = [], torch.nn.functional.scaled_dot_product_attention

    def attention(*args):
        found.append(tf32_flags())
        return right(*args)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", attention)
    assert 0 < recorder.check_fp32_attention("cpu", tokens=64) < 1e-5
    assert found == [[False, False]]


@pytest.mark.parametrize("arm", ["diffusers_bf16", "diffusers_fp32_adapter", "recipe_adapter"])
def test_arm_sets_and_reads_tf32(arm, backends):
    limits = arm.startswith("diffusers")
    adapter = torch.nn.Module()
    adapter.disable_adapter = nullcontext
    for before in (True, False):
        recorder.set_tf32(before)
        own = recorder.Arm(arm, torch.nn.Module(), adapter)
        own.check_adapter = nullcontext
        with own.settings():
            assert tf32_flags() == [not limits] * 2
        assert tf32_flags(own.flags) == [not limits] * 2
    # What torch reports is recorded, not what was asked for.
    for matmul, cudnn in ((Fixed(), backends.switch()), (backends.switch(), Fixed())):
        backends.use(matmul, cudnn)
        with own.settings():
            pass
        asked = [not limits] * 2
        assert tf32_flags(own.flags) == [
            x or isinstance(y, Fixed) for x, y in zip(asked, (matmul, cudnn))
        ]


def enabled_backends():
    cuda = torch.backends.cuda
    names = {"flash": "flash", "efficient": "mem_efficient", "cudnn": "cudnn", "math": "math"}
    return {name for name, flag in names.items() if getattr(cuda, f"{flag}_sdp_enabled")()}


@pytest.mark.parametrize("arm", ["diffusers_bf16", "diffusers_bf16_adapter"])
@pytest.mark.parametrize("kernel", [None, "flash", "efficient", "cudnn"])
def test_an_arm_runs_with_its_kernel(arm, kernel):
    before = enabled_backends()
    adapter = SimpleNamespace(disable_adapter=nullcontext)
    own = recorder.Arm(arm, torch.nn.Module(), adapter, kernel=kernel)
    own.check_adapter = nullcontext
    with own.settings():
        assert enabled_backends() == ({kernel} if kernel else before)
    assert enabled_backends() == before


@pytest.mark.parametrize(
    "arm, kernel",
    [
        ("diffusers_fp32", "flash"),
        ("diffusers_fp32_adapter", "efficient"),
        ("diffusers_autocast", "cudnn"),
        ("recipe_adapter", "flash"),
        ("diffusers_bf16", "math"),
    ],
)
def test_no_other_arm_and_no_other_kernel_can_be_chosen(arm, kernel):
    with pytest.raises(ValueError, match="kernel"):
        recorder.Arm(arm, torch.nn.Module(), None, kernel=kernel)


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


def test_capture_of_a_block_with_the_main_chain_is_refused(model):
    assert model.vace_blocks[0].proj_in is not None
    with pytest.raises(ValueError, match="vace_blocks.0 uses the hidden states"):
        recorder.capture_blocks(
            model, ("vace_blocks.0", "blocks.1"), lambda: tiny_velocity(model).sum()
        )
    assert not any(value.requires_grad for value in model.parameters())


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

    captured, outputs, events = recorder.capture_blocks(model, BLOCKS, loss)
    # Only the backward is in the trace, with the forward of the checkpointed blocks after these.
    assert any("scaled_dot_product" in event.name for event in events)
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

    result, used = recorder.replay_blocks(model, BLOCKS, captured, torch.float32, adapter=False)
    assert used.keys() == captured.keys()
    assert all(torch.equal(used[name], value) for name, value in captured.items())
    rounded = recorder.replay_blocks(
        deepcopy(model).bfloat16(), BLOCKS, captured, torch.bfloat16, adapter=False
    )[1]
    for name, value in rounded.items():  # What the blocks got, not what was captured.
        right = captured[name] if ".rotary_emb." in name else captured[name].bfloat16()
        assert value.dtype == right.dtype and torch.equal(value, right)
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
            digests, recorder.replay_blocks(model, BLOCKS, other, torch.float32, adapter=False)[0]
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


@pytest.mark.parametrize("name", ["diffusers_fp32", "diffusers_fp32_adapter"])
def test_adapter_runs_only_in_its_arms(name, model, adapter):
    peft, trajectory = recorder.attach_adapter(model, adapter), make_trajectory()
    arm = recorder.Arm(name, model, peft, device="cpu")
    velocity, hints = arm(trajectory, 0, "positive")
    with nullcontext() if arm.adapted else peft.disable_adapter():
        inputs = recorder.arm_inputs(trajectory, name, 0, "positive", "cpu")
        assert torch.equal(model(**inputs)[0], velocity)
    assert len(hints) == 3
    # The state of the model decides, whatever the arm asked for.
    arm.adapter = SimpleNamespace(disable_adapter=nullcontext)
    with pytest.raises(RuntimeError, match="adapter") if not arm.adapted else nullcontext():
        arm(trajectory, 0, "positive")
    with pytest.raises(RuntimeError, match="adapter") if arm.adapted else nullcontext():
        with peft.disable_adapter():
            arm(trajectory, 0, "positive")
    model.blocks[2].attn1.to_q.enable_adapters(not arm.adapted)  # One layer of 56 is enough.
    arm.adapter = peft if arm.adapted else SimpleNamespace(disable_adapter=nullcontext)
    with pytest.raises(RuntimeError, match="adapter"):
        arm(trajectory, 0, "positive")


def test_a_call_without_the_layers_of_the_adapter_is_refused(model, adapter):
    arm = recorder.Arm("diffusers_fp32", model, recorder.attach_adapter(model, adapter))
    with pytest.raises(RuntimeError, match="adapter"), arm.settings():
        pass


@pytest.mark.parametrize("fault", ["value", "dtype"])
def test_adapter_with_other_factors_is_refused(fault, model, adapter, monkeypatch):
    from peft import PeftModel

    load = PeftModel.from_pretrained

    def other(*args, **kwargs):
        peft = load(*args, **kwargs)
        factor = model.blocks[2].attn1.to_q.lora_B["default"].weight
        if fault == "value":
            factor.data[0, 0] = torch.nextafter(factor.data[0, 0], torch.tensor(9.0))
        else:  # The values are the same: the file has BF16.
            factor.data = factor.data.bfloat16()
        return peft

    monkeypatch.setattr(PeftModel, "from_pretrained", other)
    with pytest.raises(ValueError, match="not loaded exactly.*blocks.2.attn1.to_q"):
        recorder.attach_adapter(model, adapter)


AUTOCAST = {
    "diffusers_bf16": "none",
    "diffusers_fp32_adapter": "none",
    "diffusers_autocast": "bfloat16",
    "recipe_adapter": "bfloat16",
}


def wrap(model, dtype):
    """Autocast around the forward, as Accelerate does; outside of it nothing is seen."""
    if dtype is not None:
        model.forward = torch.autocast("cpu", dtype)(model.forward)


@pytest.mark.parametrize("name", AUTOCAST)
@pytest.mark.parametrize("wrapped", [None, torch.bfloat16, torch.float16])
def test_arm_reads_autocast_inside_the_model(name, wrapped, model, adapter):
    if name == "diffusers_bf16":
        recorder.cast_parameters(model, torch.bfloat16)
    arm = recorder.Arm(name, model, recorder.attach_adapter(model, adapter), device="cpu")
    wrap(model, wrapped)
    inside = {None: "none", torch.bfloat16: "bfloat16", torch.float16: "float16"}[wrapped]
    if name == "diffusers_autocast" and wrapped is None:
        inside = "bfloat16"  # Only this arm sets it itself.
    right = inside == AUTOCAST[name]
    with nullcontext() if right else pytest.raises(RuntimeError, match=f"autocast.*{inside}"):
        arm(make_trajectory(), 0, "positive")
    assert arm.autocast == [inside]


def test_autocast_in_one_layer_is_refused(model):
    wrap(model.blocks[2].ffn, torch.bfloat16)
    with pytest.raises(RuntimeError, match="autocast"):
        with recorder.checked_autocast(model, "none"):
            tiny_velocity(model)


@pytest.mark.parametrize("wrong", [False, True])
def test_autocast_of_a_replay(wrong, model, adapter):
    captured, _, _ = recorder.capture_blocks(
        model, BLOCKS, lambda: tiny_velocity(model).square().sum()
    )
    peft = recorder.attach_adapter(model, adapter)
    arm = recorder.Arm("diffusers_fp32", model, peft, device="cpu")
    wrap(model.get_submodule(BLOCKS[1]), torch.bfloat16 if wrong else None)
    with pytest.raises(RuntimeError, match="autocast") if wrong else nullcontext():
        with arm.settings():
            recorder.replay_blocks(model, BLOCKS, captured, torch.float32, adapter=False)


def test_a_run_needs_what_was_read():
    kernels = {"forward": {"backend": "flash"}, "backward": None}
    identity = {"versions": {"torch": "1", "diffusers": "2"}, "gpu": "A B", "sm": [12, 0]}
    with pytest.raises(KeyError, match="autocast"):
        recorder.run_record("recipe", "c", kernels=kernels, identity=identity)


@pytest.mark.parametrize("fault", [None, "no gradient", "autocast"])
def test_trainer_log_probs(fault, model, adapter, monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    trajectory = make_trajectory()
    trajectory.cfg_scale, trajectory.sigma_table = 4.5, torch.ones(3)
    peft, steps = recorder.attach_adapter(model, adapter), []
    for name, value in model.named_parameters():
        value.requires_grad_(".lora_" in name)
    wrap(model, None if fault == "autocast" else torch.bfloat16)

    def compute(transformer, pipeline, sample, step, *_, conditioning_scale):
        assert transformer.training and pipeline.transformer is transformer
        assert torch.equal(sample["next_latents"][:, step], trajectory.all_latents[:, step + 1])
        steps.append(step)
        inputs = recorder.arm_inputs(trajectory, "recipe_adapter", step, "positive", "cpu")
        value = transformer(**inputs)[0].float().square().mean()
        return None, value.detach() if fault == "no gradient" else value

    match = {"no gradient": "no gradient", "autocast": "autocast"}.get(fault)
    with pytest.raises(RuntimeError, match=match) if fault else nullcontext():
        found = recorder.trainer_log_probs(compute, peft, trajectory, (0, 1))
        assert len(found) == 2 and steps == [0, 1]
    assert not model.training and not any(x.requires_grad for x in model.parameters())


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
    captured, _, _ = recorder.capture_blocks(
        model, BLOCKS, lambda: tiny_velocity(model).square().sum()
    )
    result, _ = recorder.replay_blocks(model, BLOCKS, captured, torch.float32, adapter=True)
    names = {
        f"{block}.weight_grad.{module}.lora_{factor}.weight"
        for block in BLOCKS
        for module in contract._LORA_MODULES
        for factor in "AB"
    }
    assert {k for k in result if ".weight_grad." in k} == names
    assert all(result[name].any() for name in names)


class FakeArm:
    """Velocity and hints that name their step and branch, with a fixed error in all of them.

    The velocity grows with each of hints 7 and 8 that is replaced by the other, and follows the
    mean of a given hint scale.
    """

    def __init__(self, name, error):
        self.name, self.error = name, error

    def __call__(
        self, trajectory, step, branch, replacements=None, *, control_hidden_states_scale=None
    ):
        base = 1.0 + step + 100 * (branch == "positive")
        hints = [torch.full((1, 2, 4), base + i) * (1 + self.error) for i in range(15)]
        velocity = torch.full((1, 16, 1, 2, 2), base) * (1 + self.error)
        swapped = sum(torch.equal(h, hints[15 - i]) for i, h in (replacements or {}).items())
        if control_hidden_states_scale is not None:
            velocity = velocity * control_hidden_states_scale.float().mean()
        return velocity * (1 + swapped), hints


def test_measured_steps():
    layout = contract.CaseLayout("vace-recipe")
    trajectory = SimpleNamespace(condition_latents=random(1, 96, 1, 2, 2).bfloat16())
    trajectory.hint_scales = torch.ones(15)
    names = "diffusers_bf16", "diffusers_fp32", "diffusers_autocast"
    arms = [FakeArm(name, error) for name, error in zip(names, (0.25, 0.0, 0.5), strict=True)]
    result = recorder.measure_steps(layout, trajectory, arms, None)
    places = {f"step-{s:02d}/{b}" for s in range(25) for b in ("negative", "positive")}
    names = {"velocity", *(f"hint.{i}" for i in range(15))}
    # BF16 is 1.25, FP32 is 1 and autocast is 1.5 times the same tensors.
    for part, error in (("errors", 0.25), ("autocast", 0.25 / 1.5)):
        assert result[part].keys() == places
        for errors in result[part].values():
            assert errors.keys() == names
            assert all(pair == pytest.approx([error, error]) for pair in errors.values())
    assert result["controls"].keys() == places
    for branch, base in (("negative", 4), ("positive", 104)):
        controls = result["controls"][f"step-03/{branch}"]
        assert controls["swapped_hints"] == pytest.approx([2, 2])
        # 0.9 is 0.8984 in BF16.
        assert controls["hint_scale_0.9"] == pytest.approx([0.1016, 0.1016], abs=1e-4)
        other = controls["other_branch"]
        assert other.keys() == names and other["velocity"] == pytest.approx([100 / base] * 2)
        for i in range(15):
            assert other[f"hint.{i}"] == pytest.approx([100 / (base + i)] * 2)
        swapped = controls["swapped_hint_tensors"]
        assert swapped.keys() == {f"hint.{i}/hint.{i + 1}" for i in range(14)}
        for i in range(14):
            assert swapped[f"hint.{i}/hint.{i + 1}"] == pytest.approx([1 / (base + i)] * 2)


def fake_blocks(monkeypatch, tmp_path, native_values, other_input=None):
    """``measure_blocks`` with tensors that name their step and pass; the arms run no model."""
    layout = SimpleNamespace(case_id="case", block_steps=(0, 5, 9), blocks=("b",))
    passes = {}

    def replay(transformer, blocks, captured, dtype, *, adapter):
        step = int(captured["step"])
        passes[transformer, step] = number = passes.get((transformer, step), 0) + 1
        value = native_values[step] * (1 if transformer == "bf16" else 2) + 0.5 * (number - 1)
        used = {"b.input.x": captured["x"].to(dtype)}
        if (transformer, step, number) == other_input:
            used["b.input.x"] = used["b.input.x"] + 1
        return {"b.output.x": torch.full((2,), float(value))}, used

    (tmp_path / "case/blocks").mkdir(parents=True)
    for step in layout.block_steps:
        save_file(
            {"step": torch.tensor(step), "x": torch.full((2,), step + 1.0).bfloat16()},
            tmp_path / f"case/blocks/{step:02d}-inputs.safetensors",
        )
    outputs = {
        str(step): {"b.output.x": contract.tensor_sha256(torch.full((2,), float(value)))}
        for step, value in native_values.items()
    }
    (tmp_path / "case.capture.json").write_text(json.dumps({"outputs": outputs}))
    load = recorder.load_file
    monkeypatch.setattr(recorder, "load_file", lambda path, device=None: load(path))
    monkeypatch.setattr(recorder, "replay_blocks", replay)
    kernels = []
    monkeypatch.setattr(
        recorder, "replay_kernels", lambda events, dtype: kernels.append(dtype) or dtype
    )
    arms = [
        SimpleNamespace(name=f"diffusers_{x}", transformer=x, settings=nullcontext)
        for x in ("bf16", "fp32")
    ]
    return layout, arms, kernels


def test_measured_blocks(monkeypatch, tmp_path):
    layout, arms, kernels = fake_blocks(monkeypatch, tmp_path, {0: 1, 5: 2, 9: 4})
    result = recorder.measure_blocks(tmp_path, layout, "c", arms, False)
    assert result["errors"]["step-05/pass-1"]["b.output.x"] == pytest.approx([0.5, 0.5])
    assert result["errors"]["step-05/pass-2"]["b.output.x"] == pytest.approx([2 / 4.5] * 2)
    repeat = result["repeats"]["step-09"]["diffusers_bf16"]["b.output.x"]
    assert repeat == pytest.approx([0.125, 0.125])
    # The gradients of each other step instead of its own.
    found = {k: v["b.output.x"] for k, v in result["other_step"].items()}
    assert found == {
        "step-00/step-05": pytest.approx([1, 1]), "step-00/step-09": pytest.approx([3, 3]),
        "step-05/step-00": pytest.approx([0.5, 0.5]), "step-05/step-09": pytest.approx([1, 1]),
        "step-09/step-00": pytest.approx([0.75] * 2), "step-09/step-05": pytest.approx([0.5] * 2),
    }  # fmt: skip
    for arm in arms:  # Digests as BF16 values in both arms.
        assert result["block_inputs"][arm.name] == {
            f"step-{step:02d}": {
                "b.input.x": contract.tensor_sha256(torch.full((2,), step + 1.0).bfloat16())
            }
            for step in layout.block_steps
        }
    assert len(kernels) == 3 * 2 * 2  # Every replay: step, pass, arm.


@pytest.mark.parametrize("arm", ["bf16", "fp32"])
def test_second_pass_with_other_inputs_is_refused(arm, monkeypatch, tmp_path):
    values = {0: 1, 5: 2, 9: 4}
    layout, arms, _ = fake_blocks(monkeypatch, tmp_path, values, other_input=(arm, 5, 2))
    with pytest.raises(RuntimeError, match="other inputs"):
        recorder.measure_blocks(tmp_path, layout, "c", arms, False)


def test_replay_of_other_outputs_is_refused(monkeypatch, tmp_path):
    layout, arms, _ = fake_blocks(monkeypatch, tmp_path, {0: 1, 5: 2, 9: 4})
    path = tmp_path / "case.capture.json"
    recorded = json.loads(path.read_text())
    recorded["outputs"]["9"] = recorded["outputs"]["5"]
    path.write_text(json.dumps(recorded))
    with pytest.raises(RuntimeError, match="captured outputs"):
        recorder.measure_blocks(tmp_path, layout, "c", arms, False)


@pytest.mark.parametrize("kernel", [None, "flash", "efficient", "cudnn"])
def test_only_flash_must_repeat_the_captured_outputs(kernel, monkeypatch, tmp_path):
    layout, arms, _ = fake_blocks(monkeypatch, tmp_path, {0: 1, 5: 2, 9: 4})
    (tmp_path / "case.capture.json").write_text(
        json.dumps({"outputs": {str(step): {"b.output.x": "other"} for step in (0, 5, 9)}})
    )
    used = []
    monkeypatch.setattr(
        recorder, "replay_kernels", lambda _, dtype, *own: used.append((dtype, own))
    )
    exact = kernel in (None, "flash")
    with pytest.raises(RuntimeError, match="captured outputs") if exact else nullcontext():
        recorder.measure_blocks(tmp_path, layout, "c", arms, False, kernel=kernel)
    # The kernel of the reference stays.
    own = (kernel,) if kernel else ()
    assert set(used) == {(torch.bfloat16, own), (torch.float32, ())}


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


@pytest.mark.parametrize("backend", ["efficient", "cudnn"])
def test_replay_of_a_chosen_kernel(backend):
    def forward(name):
        op = f"aten::_scaled_dot_product_{name}_attention"
        return [SimpleNamespace(name=op, input_dtypes=["c10::BFloat16"], device_type=None)] * 4

    events = forward(backend) + backward_events(backend)
    found = recorder.replay_kernels(events, torch.bfloat16, backend)
    assert [found[x]["backend"] for x in ("forward", "backward")] == [backend] * 2
    for wrong, message in (
        (forward("flash") + backward_events(backend), f"expected 4 {backend} calls"),
        (forward(backend) + backward_events("flash"), f"expected 4 {backend} backward calls"),
    ):
        with pytest.raises(RuntimeError, match=message):
            recorder.replay_kernels(wrong, torch.bfloat16, backend)


class Reached(Exception):
    """The command went on after the check."""


def reached(*_, **__):
    raise Reached


@pytest.mark.parametrize("wrong", [False, True])
def test_record_refuses_other_timesteps(wrong, monkeypatch, tmp_path):
    seen = SimpleNamespace(
        timesteps=[t + (wrong and i == 7) for i, t in enumerate(FIXTURE["sampler"]["timesteps"])],
        velocity={},
    )
    recipe = SimpleNamespace(pipeline=SimpleNamespace(transformer=Model(), scheduler=None))
    recipe.sources = {}
    (tmp_path / "encoded.json").write_text("{}")
    for name, value in {
        "verify_snapshot": {}, "environment": {}, "make_adapter": {"x": torch.ones(1)},
        "attach_adapter": None, "write_adapter_config": None, "encode_text": {},
        "Observer": nullcontext(seen), "profiled_call": nullcontext([]),
        "checked_adapter": nullcontext(), "checked_autocast": nullcontext(["bfloat16"]),
        "sample_recipe": ([torch.zeros(1)] * 26, [torch.zeros(1)] * 25, None), "check_table": None,
    }.items():  # fmt: skip
        monkeypatch.setattr(recorder, name, lambda *_, value=value, **__: value)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(recorder.common, "load_recipe", lambda *_: recipe)
    monkeypatch.setattr(contract, "weights_record", lambda _: {})
    monkeypatch.setattr(recorder, "reference_images", reached)
    args = SimpleNamespace(
        model=None, recipe=None, encoded=tmp_path / "encoded.json", fixtures=["vace-recipe"]
    )
    error = pytest.raises(RuntimeError, match="timesteps") if wrong else pytest.raises(Reached)
    with error:
        recorder.record(args)


@pytest.mark.parametrize("wrong", [False, True])
def test_diffusers_refuses_another_adapter(wrong, monkeypatch, tmp_path):
    for name, value in {
        "check_fp32_attention": 0.0, "environment": {}, "attach_adapter": torch.nn.Module(),
        "load_diffusers": ([torch.nn.Module()] * 3, {}), "load_file": {},
    }.items():  # fmt: skip
        monkeypatch.setattr(recorder, name, lambda *_, value=value, **__: value)
    monkeypatch.setattr(torch.nn.Module, "cuda", lambda self: self)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(contract, "weights_record", lambda _: {})
    monkeypatch.setattr(contract, "read_trajectory", reached)
    # First the adapter that is attached, then that of the case.
    digests = iter(["a", "b" if wrong else "a"])
    monkeypatch.setattr(contract, "adapter_sha256", lambda _: next(digests))
    args = SimpleNamespace(model=None, set=tmp_path, fixtures=["vace-noref"])
    error = pytest.raises(ValueError, match="another adapter") if wrong else pytest.raises(Reached)
    with error:
        recorder.diffusers(args)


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


@pytest.mark.parametrize("tf32", [(False, True), (True, False)])
def test_omni_run_record(tf32, backends):
    torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    run = recorder.run_record(
        "omni",
        "c",
        kernels={"forward": {"backend": "flash", "query_dtype": "c10::BFloat16", "calls": 90},
                 "backward": None},
        identity={"versions": {"torch": "1", "diffusers": "2"}, "gpu": "A B", "sm": [12, 0]},
        sources={"vllm_omni": {}},
        adapter_sha256="none",
        autocast="none",
        **contract.weights_record({"x": torch.ones(1, dtype=torch.bfloat16)}),
    )  # fmt: skip
    contract.check_run("omni", run, "c")
    # The engine keeps its own setting.
    assert run["program"] == "vllm-omni" and tuple(tf32_flags(run["flags"])) == tf32


def recorded_trajectory():
    """A trajectory of three steps whose log-probabilities follow from the equation above."""
    table, rollout = make_rollout()
    trajectory = SimpleNamespace(
        sigma_table=table.sigmas,
        all_timesteps=table.timesteps[None, :3],
        all_latents=torch.stack(rollout.latents, dim=1),
        cfg_scale=4.5,
        all_log_probs=torch.stack(rollout.log_probs, dim=1),
    )

    def step(scheduler, velocity, timestep, sample, prev_sample):
        assert scheduler.index_for_timestep(timestep) == table.timesteps.tolist().index(timestep)
        return sde_step(table, velocity, timestep, sample, prev_sample)

    return trajectory, rollout.velocity, step


def test_recipe_log_prob():
    trajectory, velocity, step = recorded_trajectory()
    for i in range(3):
        pair = {branch: values[i] for branch, values in velocity.items()}
        found = recorder.recipe_log_prob(step, trajectory, i, pair)
        # The recorder computes with FP32 velocities.
        torch.testing.assert_close(found, trajectory.all_log_probs[:, i], rtol=0, atol=1e-5)
        swapped = dict(zip(pair, reversed(pair.values()), strict=True))
        other = recorder.recipe_log_prob(step, trajectory, i, swapped)
        assert (other - trajectory.all_log_probs[:, i]).abs() > 1e-2


@pytest.mark.parametrize("fault", [None, "sampler_log_prob", "trainer_log_prob", "short"])
def test_log_probs_of_the_recipe(fault):
    recorded = [0.25, -0.5, 0.125]
    report = {name: list(recorded) for name in ("sampler_log_prob", "trainer_log_prob")}
    if fault == "short":
        report["trainer_log_prob"].pop()
    elif fault:
        report[fault][1] = math.nextafter(-0.5, 0)
    with pytest.raises(ValueError, match="log-prob") if fault else nullcontext():
        recorder.check_log_probs(recorded, {"recipe": {}, "recipe_adapter": report})


def test_loss_of_the_captured_gradients(model, monkeypatch):
    """Both branches enter through CFG, only the positive one has gradients, each has its kernel."""
    trajectory, seen = make_trajectory(), []
    trajectory.cfg_scale, trajectory.sigma_table = 4.5, torch.ones(3)

    def step(_, velocity, timestep, sample, prev_sample):
        assert int(timestep) == 500 and torch.equal(sample, trajectory.all_latents[:, 1])
        assert torch.equal(prev_sample, trajectory.all_latents[:, 2])
        return None, velocity.square().mean(dim=(1, 2, 3, 4))

    def check(events, calls):
        seen.append(sum("scaled_dot_product_attention" in event.name for event in events))
        return {"calls": calls}

    monkeypatch.setattr(recorder.common, "check_attention", check)
    recorder.cast_parameters(model, torch.bfloat16)
    model.blocks[1].requires_grad_(True)
    loss, kernels = recorder.captured_loss(model, trajectory, 1, step)
    assert seen == [14, 14] and kernels == {b: {"calls": 90} for b in ("negative", "positive")}
    negative, positive = (
        model(**recorder.arm_inputs(trajectory, "diffusers_bf16", 1, b, "cpu"))[0].float()
        for b in ("negative", "positive")
    )

    def expected(negative):
        return -(negative + 4.5 * (positive - negative)).square().mean()

    torch.testing.assert_close(loss, expected(negative.detach()))
    weight = model.blocks[1].ffn.net[2].weight
    ours, own, both = (
        torch.autograd.grad(x, weight, retain_graph=True)[0]
        for x in (loss, expected(negative.detach()), expected(negative))
    )
    torch.testing.assert_close(ours, own)
    assert not torch.allclose(ours, both)


def stored_case(tmp_path, omni=True):
    """Velocities of all arms of one fixture: BF16 is 1.25, FP32 1, autocast and recipe 1.5."""
    layout, factors = contract.CaseLayout("vace-noref"), {"bf16": 1.25, "fp32": 1, "autocast": 1.5}
    arms = {f"diffusers_{k}{s}": v for k, v in factors.items() for s in ("", "_adapter")}
    arms |= {"recipe": 1.5, "recipe_adapter": 1.5} | ({"omni": 2.0} if omni else {})
    folder = tmp_path / layout.case_id / "velocity"
    folder.mkdir(parents=True)
    for name, factor in arms.items():
        collector = recorder.Collector()
        for branch in contract.BRANCHES:
            collector.add(branch, *FakeArm(name, factor - 1)(None, 0, branch))
        save_file(collector.tensors(), folder / f"{name}.safetensors")
    return layout, tmp_path / layout.case_id


@pytest.mark.parametrize("omni", [False, True])
def test_program_differences(omni, tmp_path):
    layout, case = stored_case(tmp_path, omni)
    found = recorder.program_differences(case, layout)
    common = {"recipe/diffusers_autocast": 0.0, "diffusers_bf16/diffusers_autocast": 0.25 / 1.5}
    engine = {"omni/diffusers_bf16": 0.75 / 1.25, "omni/diffusers_fp32": 1.0} if omni else {}
    for kind, expected in (("base", common | engine), ("adapter", common)):
        assert found[kind].keys() == expected.keys()
        for pair, error in expected.items():
            assert found[kind][pair].keys() == {"step-00/negative", "step-00/positive"}
            for values in found[kind][pair].values():
                assert values["velocity"] == pytest.approx([error, error])
                assert values["same_hints"] is (error == 0)


@pytest.mark.parametrize("fault", [None, "autocast", "omni", "position"])
def test_reports_must_fit_the_stored_tensors(fault, tmp_path):
    layout, case = stored_case(tmp_path)
    places = [f"step-00/{branch}" for branch in contract.BRANCHES]
    autocast = {x: {"velocity": [0.25 / 1.5] * 2, "hint.0": [1, 1]} for x in places}
    engine = {
        x: {"diffusers_bf16": [0.6, 0.6], "diffusers_fp32": [1.0, 1.0], "same_hints": False}
        for x in places
    }
    if fault == "autocast":
        autocast[places[1]]["velocity"] = [0.25 / 1.5, 0.25 / 1.5 * (1 + 1e-6)]
    elif fault == "omni":
        engine[places[0]]["diffusers_fp32"] = [1.000001, 1.0]
    elif fault == "position":
        del engine[places[0]]
    results = [
        (
            "diffusers",
            {"stored": True, "report": {k: {"autocast": autocast} for k in ("base", "adapter")}},
        ),
        ("omni", {"stored": True, "report": {"differences": engine}}),
        # Without stored tensors there is nothing to compare with.
        ("diffusers", {"stored": False, "report": {}}),
        ("recipe", {"stored": True, "report": {}}),
    ]
    differences = recorder.program_differences(case, layout)
    with pytest.raises(ValueError, match="stored tensors") if fault else nullcontext():
        recorder.check_reports(results, differences)


@pytest.mark.parametrize("fault", [None, "value", "order", "branch"])
@pytest.mark.parametrize("arm", ["diffusers_bf16", "diffusers_fp32_adapter"])
def test_stored_hints_must_have_the_stored_digests(arm, fault, tmp_path):
    layout, case = stored_case(tmp_path)
    factor = 1.25 if "bf16" in arm else 1
    branch = "negative" if fault == "branch" else "positive"
    hints = [x.contiguous() for x in FakeArm(arm, factor - 1)(None, layout.hint_step, branch)[1]]
    if fault == "value":
        hints[14][0, 1, 3] = torch.nextafter(hints[14][0, 1, 3], torch.tensor(0.0))
    elif fault == "order":
        hints[3], hints[4] = hints[4], hints[3]
    (case / "hints").mkdir()
    named = dict(zip(layout.hint_names, hints, strict=True))
    save_file(named, case / f"hints/{arm}.safetensors")
    with pytest.raises(ValueError, match=f"{arm}.*digests") if fault else nullcontext():
        recorder.check_stored_hints(case, layout)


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
    trajectory = SimpleNamespace(all_log_probs=torch.zeros(1, 1))
    monkeypatch.setattr(contract, "read_trajectory", lambda *_: trajectory)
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


@pytest.mark.parametrize("fault", [None, "log_prob", "autocast", "older"])
def test_finish_checks_the_reports_and_adds_the_capture(fault, tmp_path, monkeypatch):
    layout = contract.CaseLayout("vace-recipe")
    (tmp_path / layout.case_id).mkdir()
    (tmp_path / "1").mkdir()
    record = {"runs": {"record": {"condition_sha256": "c"}}, "encoding": {}}
    logs = {"sampler_log_prob": [0.5], "trainer_log_prob": [0.25 if fault == "log_prob" else 0.5]}
    autocast = {"step-00/negative": {"velocity": [0.2 if fault == "autocast" else 0.1] * 2}}
    exact = {"diffusers_bf16/diffusers_autocast": {"step-00/negative": {"velocity": [0.1, 0.1]}}}
    kinds = ("base", "adapter")
    for name, content in {
        f"{layout.case_id}.record": record,
        f"{layout.case_id}.capture": {"runs": {"capture": {"kernels": "k"}}, "outputs": {}},
        f"1/{layout.case_id}.recipe": {"stored": False, "report": {"recipe_adapter": logs}},
        f"1/{layout.case_id}.diffusers": {
            "stored": True,
            "report": {kind: {"autocast": autocast} for kind in kinds},
        },
    }.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(content))
    if fault == "older":
        path = tmp_path / f"1/{layout.case_id}.diffusers.json"
        path.write_text(json.dumps({"stored": True, "report": {kind: {} for kind in kinds}}))
    checked = []
    monkeypatch.setattr(recorder, "check_stored_hints", lambda *args: checked.append(args))
    monkeypatch.setattr(recorder, "program_differences", lambda *_: dict.fromkeys(kinds, exact))
    trajectory = SimpleNamespace(all_log_probs=torch.full((1, 1), 0.5))
    monkeypatch.setattr(contract, "read_trajectory", lambda *_: trajectory)
    monkeypatch.setattr(recorder, "merge_results", lambda *_: ({"processes": {}}, {"recipe": {}}))
    written = []
    monkeypatch.setattr(
        contract, "write_manifest", lambda *_, runs, **__: written.append(runs) or "digest"
    )
    args = SimpleNamespace(set=tmp_path, runs=tmp_path, fixtures=["vace-recipe"])
    match = {
        "log_prob": "trainer_log_prob",
        "autocast": "stored tensors",
        "older": "no 'autocast'.*another version of the recorder",
    }.get(fault)
    with pytest.raises(ValueError, match=match) if fault else nullcontext():
        recorder.finish(args)
    assert written == (
        [] if fault else [{"recipe": {}, **record["runs"], "capture": {"kernels": "k"}}]
    )
    assert checked == [(tmp_path / layout.case_id, layout)]
