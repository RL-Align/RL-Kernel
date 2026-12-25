# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the CPS transition contract of the LTX FlowGRPO recipe (RFC #1208 row 37).

An FP64 oracle in another form grades the values and the gradients. ``REFERENCE`` comes from the
pinned scheduler and is compared anywhere. To also run that scheduler, point ``VERL_OMNI_PATH`` at
a checkout of verl-omni at ``CODE_REVISION`` and install diffusers.
"""

import math
import os
import re
import runpy
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from rl_engine.models.ltx import cps
from rl_engine.models.ltx.evidence import (
    ComponentIdentity,
    EvidenceError,
    EvidenceTrace,
    TensorRecord,
)
from rl_engine.models.ltx.schedule import compute_sigma_schedule
from tests.models.ltx.test_evidence_schema import BASE_SHA, _manifest
from tests.models.ltx.test_multimodal_guidance_combine import _same_bits, _tier_ratio, _tier_ratios
from tests.models.ltx.test_native_euler_schedule import _pattern

CODE_REVISION = "db64a0c7f94825f39304039ce09158c3d7027302"
CHECKPOINT = ("dg845/LTX-2.3-Diffusers", "01fc4e67e5c88bf8c44f5217b9669b7e496fb985")
OFFICIAL_RUNTIME = {
    "vllm_omni_revision": "6039984e397d3b4b28afd4538fa0207594e3ecba",
    "verl_revision": "f4fb2b63fd00af9bf4c9f584c336436e3cdbc72c",
    "height": 256,
    "width": 384,
    "num_frames": 81,
    "frame_rate": 24.0,
    "guidance_scale": 4.0,
}

# Three latent frames of four video rows, the first one conditioned, and seven audio rows, the
# last two of them padding.
ROWS = {"video": torch.arange(12) >= 4, "audio": torch.arange(7) < 5}
COUNTS = (8, 5)
SIGMAS = compute_sigma_schedule(cps.NUM_STEPS)

# For three steps: the noise level, and the std, the SHA-256 prefixes of mean and next latent and
# the scores of the pinned scheduler. Step 1 is scored. Step 0 is outside the window, so its noise
# level is 0. The last step has no variance at any level, because it ends at sigma 0.
REFERENCE = {
    1: (
        0.8,
        0.9340508580207825,
        "9039a04958097f4b",
        "31cf372fa6142e00",
        (-1.1717039346694946, -1.079342246055603),
    ),
    0: (0.0, 0.0, "5ddcd2e4558fbc24", "5ddcd2e4558fbc24", None),
    19: (0.8, 0.0, "ed33784d09e480f9", "ed33784d09e480f9", None),
}


@pytest.fixture
def inputs():
    """Latent, guided velocity and noise of the generated rows."""
    return {
        name: cps.generated_rows(
            {"video": _pattern((2, 12, 8), salt), "audio": _pattern((2, 7, 8), salt + 1)}, ROWS
        )
        for name, salt in (("latent", 1), ("velocity", 3), ("noise", 5))
    }


def _step(inputs, step):
    return cps.cps_transition(
        **inputs, sigma=SIGMAS[step], sigma_next=SIGMAS[step + 1], noise_level=REFERENCE[step][0]
    )


def _oracle_step(inputs, step):
    """Mean, std and next latent in FP64, from the clean latent and the noise of the model."""
    latent, velocity, noise = (inputs[name].double() for name in ("latent", "velocity", "noise"))
    sigma, sigma_next = SIGMAS[step].double(), SIGMAS[step + 1].double()
    angle = REFERENCE[step][0] * math.pi / 2
    noise_estimate = latent + (1 - sigma) * velocity
    clean = latent - sigma * velocity
    mean = clean + sigma_next * (math.cos(angle) * noise_estimate - clean)
    std = sigma_next * math.sin(angle)
    return mean, std, mean + std * noise


def test_scored_steps():
    # From ``_select_sde_steps`` of the pinned rollout adapter, for the first three updates.
    global_state = torch.get_rng_state()
    assert [cps.scored_steps(i).tolist() for i in (1, 2, 3)] == [[1, 6, 8], [4, 6, 7], [4, 5, 9]]
    assert torch.equal(torch.get_rng_state(), global_state)


def test_generated_rows():
    video, audio = _pattern((2, 12, 8), 1), _pattern((2, 7, 8), 2)
    joined = cps.generated_rows({"audio": audio, "video": video}, ROWS)
    assert _same_bits(joined, torch.cat([video[:, 4:], audio[:, :5]], dim=1).float())


@pytest.mark.parametrize("step", REFERENCE)
def test_transition_tier(inputs, step):
    noise = {"noise": inputs.pop("noise")}
    cotangent = _pattern((2, 13, 8), 7).float()
    for index in (0, 2):  # mean and next latent
        ratios = _tier_ratios(
            lambda x: _step({**x, **noise}, step)[index],
            lambda x: _oracle_step({**x, **noise}, step)[index],
            inputs,
            cotangent,
            "elementwise",
        )
        assert all(ratio <= 1 for ratio in ratios.values()), ratios


@pytest.mark.parametrize("step", REFERENCE)
def test_reference_step(inputs, step):
    _, expected_std, *digests, scores = REFERENCE[step]
    mean, std, next_latent = _step(inputs, step)
    oracle_std = _oracle_step(inputs, step)[1]
    assert std.item() == expected_std
    assert std == oracle_std == 0 or _tier_ratio(std, oracle_std, "elementwise") <= 1
    records = [TensorRecord.capture(x, name="x", layout="BNC") for x in (mean, next_latent)]
    assert [record.sha256[:16] for record in records] == digests
    if scores:
        expected = torch.tensor(scores, dtype=torch.float64)
        assert _tier_ratio(cps.cps_score(next_latent, mean), expected, "reduction") <= 1


def test_score_tier(inputs):
    """The gradient reaches the velocity, and the sampled state is a constant for it."""
    noise = {"noise": inputs.pop("noise")}

    def score(x):
        mean, _, next_latent = _step({**x, **noise}, 1)
        return cps.cps_score(next_latent, mean)

    def oracle(x):
        mean, _, oracle_next_latent = _oracle_step({**x, **noise}, 1)
        residual = oracle_next_latent.detach() - mean
        return -residual.flatten(1).square().sum(dim=1) / (13 * 8)

    ratios = _tier_ratios(score, oracle, inputs, torch.ones(2), "reduction")
    assert all(ratio <= 1 for ratio in ratios.values()), ratios


def test_joint_score(inputs):
    mean, _, next_latent = _step(inputs, 1)
    squared = (next_latent.double() - mean.double()).square()
    scores = cps.stream_scores(next_latent, mean, COUNTS)
    for score, part in zip(scores, (squared[:, :8], squared[:, 8:]), strict=True):
        assert _tier_ratio(score, -part.mean(dim=(1, 2)), "reduction") <= 1
    expected = -squared.mean(dim=(1, 2))
    assert _tier_ratio(cps.joint_score(scores, COUNTS), expected, "reduction") <= 1
    for counts in ((5, 8), (1, 1)):  # swapped, and the plain mean of both scores
        assert _tier_ratio(cps.joint_score(scores, counts), expected, "reduction") > 1
    assert _same_bits(cps.cps_score(mean, mean), torch.zeros(2))  # not -0.0, as in the recipe


def test_rejected_format(inputs):
    mean, _, next_latent = _step(inputs, 1)
    pair = {"next_latent": next_latent, "mean": mean}
    for call, tensors in ((lambda **values: _step(values, 1), inputs), (cps.cps_score, pair)):
        for name, tensor in tensors.items():
            with pytest.raises(EvidenceError, match=f"^{name}: must be torch.float32"):
                call(**{**tensors, name: tensor.bfloat16()})
            with pytest.raises(EvidenceError, match="must be torch.float32"):
                call(**{**tensors, name: tensor[:1]})
    message = "next_latent: must be torch.float32 (2, 13, 8), got torch.bfloat16 (1, 13, 8)"
    with pytest.raises(EvidenceError, match=re.escape(message)):
        cps.cps_score(next_latent[:1].bfloat16(), mean)


@pytest.fixture
def tensors(inputs):
    """The scored transitions of the first update, with the names of a CPS trace."""
    steps = cps.scored_steps(1)
    sigma, sigma_next = SIGMAS[steps], SIGMAS[steps + 1]
    stacked = {name: torch.stack([tensor] * 3, dim=1) for name, tensor in inputs.items()}
    grid = {"sigma": sigma.view(-1, 1, 1), "sigma_next": sigma_next.view(-1, 1, 1)}
    mean, std, next_latent = cps.cps_transition(**stacked, **grid, noise_level=0.8)
    video, audio = cps.stream_scores(next_latent, mean, COUNTS)
    return {
        "cps.step": steps,
        "cps.sigma": sigma,
        "cps.sigma_next": sigma_next,
        "video.cps.rows": ROWS["video"],
        "audio.cps.rows": ROWS["audio"],
        **{f"cps.{name}": tensor for name, tensor in stacked.items()},
        "cps.next_latent": next_latent.bfloat16().float(),  # as the rollout stores it
        "cps.mean": mean,
        "cps.std": std.flatten(),
        "cps.score": cps.cps_score(next_latent, mean),
        "video.cps.score": video,
        "audio.cps.score": audio,
    }


def _make_manifest(producer="official"):
    """Only an official run has to name the pinned code and settings."""
    manifest = _manifest(
        producer,
        fixture_version="verl-omni-ltx-2.3-cps-v1",
        components={"transformer": ComponentIdentity(*CHECKPOINT, BASE_SHA)},
        inputs=(),
        absent_inputs=(),
        plan=None,
    )
    if producer == "native":
        return manifest
    runtime = {**manifest.runtime, **OFFICIAL_RUNTIME}
    return replace(manifest, code_revision=CODE_REVISION, runtime=runtime)


def test_trace_round_trip(tensors):
    for producer in ("official", "native"):
        trace = cps.build_trace(_make_manifest(producer), tensors)
        cps.check_trace(trace, global_step=1)
        assert EvidenceTrace.from_json(trace.to_json()) == trace
    records = [*trace.manifest.inputs, *trace.captures]
    assert {record.name.split(".")[0] for record in records} == {"cps"}
    assert len(records) == len(tensors)


def _rejects(trace, path, global_step=1):
    with pytest.raises(EvidenceError, match=f"^{re.escape(path)}: "):
        cps.check_trace(trace, global_step)


def test_rejected_manifest(tensors):
    manifest = _make_manifest()
    other = {"transformer": ComponentIdentity(CHECKPOINT[0], "main", BASE_SHA)}
    for path, change in (
        ("fixture_version", {"fixture_version": "synthetic-v1"}),
        ("components.transformer", {"components": other}),
        ("code_revision", {"code_revision": "main"}),
        *(
            (f"runtime.{key}", {"runtime": {**manifest.runtime, key: 1}})
            for key in OFFICIAL_RUNTIME
        ),
        ("runtime.frame_rate", {"runtime": {**manifest.runtime, "frame_rate": 24}}),
    ):
        _rejects(cps.build_trace(replace(manifest, **change), tensors), f"manifest.{path}")


def test_rejected_tensors(tensors):
    manifest, zero = _make_manifest(), torch.tensor([1.0, 1.0, 0.0])

    def make_trace(**changes):
        return cps.build_trace(manifest, {**tensors, **changes})

    valid = make_trace()
    _rejects(valid, "cps.step", global_step=2)
    for path, name, invalid in (
        ("manifest.inputs[5]", "cps.latent", tensors["cps.latent"].bfloat16()),
        ("captures[3]", "cps.score", tensors["cps.score"].double()),
        ("manifest.inputs[6].shape", "cps.noise", tensors["cps.noise"][..., :4]),
        ("manifest.inputs[5].shape", "audio.cps.rows", torch.arange(7) < 6),
        ("captures[3].nonfinite_count", "cps.score", tensors["cps.score"] / 0),
        ("cps.sigma", "cps.sigma", tensors["cps.sigma_next"]),
        ("cps.sigma_next", "cps.sigma_next", tensors["cps.sigma"]),
        ("cps.std", "cps.std", tensors["cps.std"] * zero),  # a step without variance
        ("cps.std", "cps.std", tensors["cps.sigma_next"]),  # noise level 1
    ):
        _rejects(make_trace(**{name: invalid}), path)
    for path, captures in (
        ("captures[3]", (*valid.captures[:3], *valid.captures[4:])),  # no joint score
        ("captures[5]", valid.captures[:5]),
        ("captures[6]", (*valid.captures, TensorRecord.capture(zero, name="x", layout="S"))),
    ):
        _rejects(EvidenceTrace.seal(valid.manifest, captures=captures), path)


@pytest.fixture
def verl_omni():
    root = os.environ.get("VERL_OMNI_PATH")
    if not root:
        pytest.skip("VERL_OMNI_PATH does not point at a verl-omni checkout")
    head = ["git", "-C", root, "rev-parse", "HEAD"]
    assert subprocess.check_output(head, text=True).strip() == CODE_REVISION
    return Path(root)


@pytest.fixture
def scheduler(verl_omni):
    """The pinned scheduler with the config of the pinned checkpoint and the recipe's grid."""
    folder = verl_omni / "verl_omni/pipelines"
    module = runpy.run_path(str(folder / "schedulers/flow_match_sde.py"))
    scheduler = module["FlowMatchSDEDiscreteScheduler"](
        base_image_seq_len=1024,
        max_image_seq_len=4096,
        base_shift=0.95,
        max_shift=2.05,
        shift_terminal=0.1,
        use_dynamic_shifting=True,
    )
    common = runpy.run_path(str(folder / "ltx2_flow_grpo/common.py"))
    common["set_ltx23_timesteps"](scheduler, cps.NUM_STEPS, "cpu")
    return scheduler


def test_live_rollout(scheduler, inputs):
    """All steps of a rollout, with the draws that the pinned scheduler takes from one generator."""
    assert _same_bits(scheduler.sigmas, SIGMAS)
    pinned, own = (torch.Generator().manual_seed(17) for _ in range(2))
    latent, velocity, steps = inputs["latent"], inputs["velocity"], cps.scored_steps(1)
    for step, timestep in enumerate(scheduler.timesteps):
        scored = step in steps
        noise_level = cps.NOISE_LEVEL if scored else 0.0
        expected = scheduler.step(
            velocity,
            timestep,
            latent,
            generator=pinned,
            noise_level=noise_level,
            sde_type="cps",
            return_logprobs=scored,
            return_dict=False,
        )
        noise = torch.randn(latent.shape, generator=own)
        mean, std, next_latent = cps.cps_transition(
            latent, velocity, noise, SIGMAS[step], SIGMAS[step + 1], noise_level
        )
        assert _same_bits(next_latent, expected[0]) and _same_bits(mean, expected[2])
        assert std == expected[3] and (std > 0) == scored
        if scored:
            assert _same_bits(cps.cps_score(next_latent, mean), expected[1])
        latent = next_latent


def test_live_scoring(scheduler, inputs):
    """The trainer scores stored states, each sample at its own step, and differentiates."""
    steps = torch.tensor([6, 1])
    sigma, sigma_next = (SIGMAS[steps + i].view(-1, 1, 1) for i in (0, 1))
    stored = inputs["noise"]
    own, pinned = (inputs["velocity"].clone().requires_grad_() for _ in range(2))
    mean, std, _ = cps.cps_transition(
        inputs["latent"], own, stored, sigma, sigma_next, cps.NOISE_LEVEL
    )
    score = cps.cps_score(stored, mean)
    _, expected, expected_mean, expected_std = scheduler.sample_previous_step(
        inputs["latent"],
        pinned,
        timestep=scheduler.timesteps[steps],
        noise_level=cps.NOISE_LEVEL,
        prev_sample=stored,
        sde_type="cps",
    )
    score.sum().backward()
    expected.sum().backward()
    pairs = ((score, expected), (mean, expected_mean), (std, expected_std), (own.grad, pinned.grad))
    assert all(_same_bits(*pair) for pair in pairs)


def test_live_recipe(verl_omni):
    folder = verl_omni / "examples/flowgrpo_trainer/ltx2"
    script = (folder / "run_ltx2_3_t2av_lora_v1.sh").read_text()
    assert f"MODEL_PATH=${{MODEL_PATH:-{CHECKPOINT[0]}}}\n" in script
    (_, rollout_revision), (_, actor_revision), *settings = OFFICIAL_RUNTIME.items()
    for name, value in (
        *((f"pipeline.{name}", value) for name, value in settings),
        ("pipeline.num_inference_steps", cps.NUM_STEPS),
        ("algo.noise_level", cps.NOISE_LEVEL),
        ("algo.sde_type", "cps"),
        ("algo.sde_window_range", f'"[0,{cps.WINDOW_STEPS}]"'),
        ("algo.sde_window_size", cps.WINDOW_SIZE),
        ("algo.sde_contiguous", False),
        ("algo.sde_window_seed", cps.WINDOW_SEED),
    ):
        assert f" actor_rollout_ref.rollout.{name}={value} " in script
    pins = (verl_omni / "pyproject.toml").read_text()
    assert rollout_revision in pins and actor_revision in pins
