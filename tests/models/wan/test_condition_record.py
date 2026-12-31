# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
from dataclasses import fields, replace

import pytest
import torch

from rl_engine.models.wan import load_checkpoint_profile, require_fixture
from rl_engine.models.wan.checkpoint_identity import expected_transformer_schema
from rl_engine.models.wan.condition_record import (
    VaceTrajectory,
    check_vace_profile,
    sample_digest,
    tensor_digest,
)
from rl_engine.models.wan.trajectory import TrajectoryMismatch, WanTrajectory, compare_trajectories

SMALL, LARGE = "wan2.1-vace-1.3b", "wan2.1-vace-14b"
SAMPLER = require_fixture("vace-recipe", SMALL)["sampler"]
TABLE = torch.tensor(SAMPLER["sigmas"], dtype=torch.float32)
TIMESTEPS = torch.tensor(SAMPLER["timesteps"], dtype=torch.int64)
VAE_SHA256 = "d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793"
BATCH_WIDE = ("hint_scales", "sigma_table")


def make_record(samples=2, steps=3, references=2, **changes):
    """The first steps of ``vace-recipe`` on a small latent, other values in each sample."""
    generator = torch.Generator().manual_seed(7)

    def normal(*shape, dtype=torch.float32):
        return torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype)

    frames = references + 2
    condition = normal(samples, 96, frames, 4, 6, dtype=torch.bfloat16)
    condition[:, 16:32, :references] = 0
    condition[:, 32:, :references] = 0
    condition[:, 32:, references:] = 1
    prompt, negative = (normal(samples, 3, 4, dtype=torch.bfloat16) for _ in range(2))
    latents = normal(samples, steps + 1, 16, frames, 4, 6)
    timesteps = TIMESTEPS[:steps].expand(samples, -1)
    digests = tensor_digest(condition)
    arguments = {
        "profile_id": "strict-1",
        "adapter_version": "lora-3",
        "cfg_branches": ("negative", "positive"),
        "cfg_scale": 4.5,
        "prompt_embeds": prompt,
        "negative_prompt_embeds": negative,
        "all_latents": latents,
        "all_timesteps": timesteps,
        "model_timesteps": timesteps.float(),
        "sigma": TABLE[:steps].expand(samples, -1),
        "sigma_next": TABLE[1 : steps + 1].expand(samples, -1),
        "velocity": normal(*latents[:, 1:].shape, dtype=torch.bfloat16),
        "noise": normal(*latents[:, 1:].shape),
        "all_log_probs": normal(samples, steps),
        "run_id": "rollout-1",
        "checkpoint_id": SMALL,
        "control_blocks": tuple(range(0, 30, 2)),
        "hint_scales": torch.full((15,), 0.7, dtype=torch.bfloat16),
        "condition_kind": "reference_images" if references else "default",
        "reference_frames": references,
        "condition_latents": condition,
        "condition_digests": digests,
        "sample_digests": sample_digest(digests, prompt, negative, latents[:, 0]),
        "encoder": "AutoencoderKLWan",
        "encoder_version": "diffusers 0.35.0",
        "encoder_sha256": VAE_SHA256,
        "encoder_dtype": "float32",
        "encoding_batch_size": 1,
        "noise_formula": "identity_grpo",
        "sigma_table": TABLE,
        "log_prob_frames": tuple(range(frames)),
        "hint_digests": tensor_digest(normal(samples * steps * 2 * 15, 5)).reshape(
            samples, steps, 2, 15, 32
        ),
        "mean_digests": tensor_digest(normal(samples * steps, 5)).reshape(samples, steps, 32),
    }
    return VaceTrajectory(**arguments | changes)


@pytest.fixture(scope="module")
def record():
    return make_record()


def seal(record, **changes):
    """Compute both digests again, so that only the changed condition itself can be rejected."""
    condition = changes.get("condition_latents", record.condition_latents)
    changes["condition_digests"] = tensor_digest(condition)
    changes["sample_digests"] = sample_digest(
        changes["condition_digests"],
        record.prompt_embeds,
        record.negative_prompt_embeds,
        record.all_latents[:, 0],
    )
    return changes


def per_sample(record):
    tensors = {name: v for name, v in vars(record).items() if isinstance(v, torch.Tensor)}
    return [name for name in tensors if name not in BATCH_WIDE]


def pick(record, index, names):
    return {name: getattr(record, name)[index] for name in names}


def edit(tensor, index, value):
    tensor = tensor.clone()
    tensor[index] = value
    return tensor


# Digests


def test_digest_rules_are_pinned():
    """The literals come from ``sha256sum``. A later version of the format needs a new schema."""
    first, second = bytes.fromhex("803f20c0"), bytes.fromhex("003f4040")
    tensor = torch.tensor([[1.0, -2.5], [0.5, 3.0]], dtype=torch.bfloat16)
    expected = [hashlib.sha256(b"bfloat16|(2,)|contiguous|" + b).digest() for b in (first, second)]
    digests = tensor_digest(tensor)
    assert digests.dtype == torch.uint8 and digests.shape == (2, 32)
    assert [bytes(row.tolist()) for row in digests] == expected
    assert expected[0].hex() == "319878403bfe164f437651bd83a3741c0f75ee1612ee0948ac675c562e9ca5aa"

    condition = bytes(range(32))
    prompt, negative = (
        hashlib.sha256(b"bfloat16|(1, 2)|contiguous|" + b).digest() for b in (first, second)
    )
    latent = torch.tensor([[0.25, -1.0]], dtype=torch.float32)
    initial = hashlib.sha256(b"float32|(2,)|contiguous|" + bytes.fromhex("0000803e000080bf"))
    arguments = [torch.tensor([list(condition)], dtype=torch.uint8), tensor[None, :1], latent]
    for negatives, header, parts, literal in (
        (
            tensor[None, 1:],
            b"uint8|(4, 32)|contiguous|",
            condition + prompt + negative,
            "0eb342db291f72704d5626371896ed49563ed6334343009d1d44b7d1b917d076",
        ),
        (
            None,
            b"uint8|(3, 32)|contiguous|",
            condition + prompt,
            "f466696389c20ec7b6a7b15cf50e17f37429ac8c81e9be24136b80c0a2a17046",
        ),
    ):
        binding = sample_digest(arguments[0], arguments[1], negatives, arguments[2])
        expected_binding = hashlib.sha256(header + parts + initial.digest())
        assert bytes(binding[0].tolist()).hex() == expected_binding.hexdigest() == literal


def test_digest_depends_on_one_sample_only():
    hint = torch.randn(3, 6, 8, dtype=torch.float32).bfloat16()
    digests = tensor_digest(hint)
    assert torch.equal(tensor_digest(hint[1:2]), digests[1:2])
    # Neither the memory layout nor a gradient changes the bytes.
    view = hint.transpose(1, 2).contiguous().transpose(1, 2).requires_grad_()
    assert not view.is_contiguous() and torch.equal(tensor_digest(view), digests)
    # A UINT8 tensor is hashed like any other one, although it may be a digest itself.
    assert not torch.equal(tensor_digest(digests), digests)


def test_digest_rejects_what_has_no_samples(record):
    for tensor in (torch.ones(4), torch.ones(2, 0), torch.ones(0, 2)):
        with pytest.raises(ValueError, match="batch"):
            tensor_digest(tensor)
    prompt, latents = record.prompt_embeds, record.all_latents[:, 0]
    digests = record.condition_digests
    for wrong in (record.condition_latents, digests.long(), digests[..., :31]):
        with pytest.raises(ValueError, match="condition_digests"):
            sample_digest(wrong, prompt, None, latents)
    with pytest.raises(ValueError, match="same batch"):
        sample_digest(digests, prompt[:1], None, latents)


# Files


class Text(str):
    pass


@pytest.mark.parametrize("references", [0, 1, 2])
@pytest.mark.parametrize("optional", [True, False])
def test_round_trip(tmp_path, references, optional):
    changes = {} if optional else {"hint_digests": None, "mean_digests": None}
    changes["control_blocks"] = list(range(0, 30, 2))
    record = make_record(references=references, **changes)
    # torch.__version__ is such a str too, and weights_only refuses it.
    text = {name: Text(v) for name, v in vars(record).items() if isinstance(v, str)}
    assert len(text) == 10
    record = replace(record, **text)
    path = tmp_path / "record.pt"
    record.save(path)
    loaded = VaceTrajectory.load(path)
    assert type(loaded) is VaceTrajectory
    assert compare_trajectories(record, loaded) is None
    for name, value in vars(record).items():
        other = getattr(loaded, name)
        assert type(other) is type(value), name
        if isinstance(value, torch.Tensor):
            assert other.dtype == value.dtype and torch.equal(other, value), name
        else:
            assert other == value, name


def test_load_rejects_another_file(record, tmp_path):
    path = tmp_path / "record.pt"
    record.save(path)
    with pytest.raises(ValueError, match="schema"):
        WanTrajectory.load(path)
    payload = torch.load(path, weights_only=True)
    assert payload["schema"] == "wan-vace-trajectory-v1"
    names = {item.name for item in fields(WanTrajectory)}
    wan = WanTrajectory(**{name: v for name, v in payload.items() if name in names})
    wan.save(path)
    with pytest.raises(ValueError, match="schema"):
        VaceTrajectory.load(path)
    torch.save(record.condition_latents, path)
    with pytest.raises(ValueError, match="schema"):
        VaceTrajectory.load(path)

    for name in payload:
        torch.save({key: value for key, value in payload.items() if key != name}, path)
        with pytest.raises(ValueError, match="schema" if name == "schema" else name):
            VaceTrajectory.load(path)
    torch.save(payload | {"extra": 1}, path)
    with pytest.raises(ValueError, match="extra"):
        VaceTrajectory.load(path)


@pytest.mark.parametrize(
    "name, message",
    [
        ("condition_latents", "condition_digests"),
        ("prompt_embeds", "sample_digests"),
        ("negative_prompt_embeds", "sample_digests"),
        ("all_latents", "sample_digests"),
    ],
)
def test_load_detects_a_changed_value(record, tmp_path, name, message):
    path = tmp_path / "record.pt"
    record.save(path)
    payload = torch.load(path, weights_only=True)
    payload[name].view(-1)[0] += 1
    torch.save(payload, path)
    with pytest.raises(ValueError, match=message):
        VaceTrajectory.load(path)


# Condition and sample


def test_condition_of_another_sample():
    record = make_record(samples=3)
    other = torch.tensor([1, 2, 0])
    everything = per_sample(record)
    condition = ["condition_latents", "condition_digests", "sample_digests"]
    rest = [name for name in everything if name not in condition]
    for names, message in (
        (condition[:1], "condition_digests"),
        (condition[:2], "sample_digests"),
        (condition, "sample_digests"),
        (rest, "sample_digests"),
        (["all_latents"], "sample_digests"),
        (["prompt_embeds"], "sample_digests"),
        (["negative_prompt_embeds"], "sample_digests"),
    ):
        with pytest.raises(ValueError, match=message):
            replace(record, **pick(record, other, names))
    # Control: a shuffled batch and one sample alone are records of their own.
    shuffled = replace(record, **pick(record, other, everything))
    alone = replace(record, **pick(record, slice(1, 2), everything))
    assert torch.equal(shuffled.condition_latents[0], alone.condition_latents[0])


def test_record_that_starts_at_a_later_step(record):
    names = [name for name in per_sample(record) if getattr(record, name).shape[1] in (3, 4)]
    names = [name for name in names if "prompt" not in name]
    later = pick(record, (slice(None), slice(1, None)), names)
    with pytest.raises(ValueError, match="sample_digests"):
        replace(record, **later, sigma_table=TABLE[1:])
    sealed = sample_digest(
        record.condition_digests,
        record.prompt_embeds,
        record.negative_prompt_embeds,
        later["all_latents"][:, 0],
    )
    with pytest.raises(ValueError, match="sigma_table"):
        replace(record, **later, sample_digests=sealed)


def test_prompt_dtype(record):
    prompt, negative = record.prompt_embeds, record.negative_prompt_embeds

    def with_prompts(prompt, negative):
        sealed = sample_digest(record.condition_digests, prompt, negative, record.all_latents[:, 0])
        changes = {"prompt_embeds": prompt, "negative_prompt_embeds": negative}
        return replace(record, **changes, sample_digests=sealed)

    assert with_prompts(prompt.float(), negative.float()).prompt_embeds.dtype == torch.float32
    pairs = [(prompt.to(dtype), negative.to(dtype)) for dtype in (torch.float16, torch.float64)]
    pairs += [(prompt.long(), negative.long()), (prompt, negative.float())]
    for pair in pairs:
        with pytest.raises(ValueError, match="prompt_embeds must both be"):
            with_prompts(*pair)


@pytest.mark.parametrize("name", ["condition_latents", "condition_digests", "sample_digests"])
def test_missing_tensor(record, name):
    with pytest.raises(ValueError, match=name):
        replace(record, **{name: None})


def test_missing_scale(record):
    ones = torch.ones(15, dtype=torch.float32)
    assert replace(record, hint_scales=ones).hint_scales.dtype == torch.float32
    for scales in (None, 0.7, [0.7] * 15, ones[:14], ones[:1], ones[0], ones.double()):
        with pytest.raises(ValueError, match="hint_scales"):
            replace(record, hint_scales=scales)
    with pytest.raises(ValueError, match="hint_scales must contain only finite"):
        replace(record, hint_scales=edit(ones, 3, torch.nan))
    with pytest.raises(ValueError, match="control_blocks"):
        replace(record, hint_scales=ones[:14], control_blocks=record.control_blocks[:14])


def test_control_blocks_belong_to_the_checkpoint(record):
    large = tuple(range(0, 40, 5))
    changes = {"hint_scales": torch.ones(8, dtype=torch.float32), "hint_digests": None}
    accepted = replace(record, checkpoint_id=LARGE, control_blocks=large, **changes)
    assert accepted.control_blocks == large
    for checkpoint, blocks in ((LARGE, record.control_blocks), (SMALL, large), (SMALL, None)):
        with pytest.raises(ValueError, match="control_blocks"):
            replace(record, checkpoint_id=checkpoint, control_blocks=blocks, **changes)
    with pytest.raises(ValueError, match="no control branch"):
        replace(record, checkpoint_id="wan2.1-t2v-1.3b")
    with pytest.raises(ValueError, match="unknown Wan checkpoint"):
        replace(record, checkpoint_id="wan2.1-vace-2b")


@pytest.mark.parametrize("references", [0, 1, 2])
def test_reference_frames_match_the_mask(references):
    record = make_record(references=references)
    latents = record.condition_latents
    for count in (references - 1, references + 1, bool(references), 1.0, None, latents.shape[2]):
        kind = "reference_images" if count else "default"
        with pytest.raises(ValueError, match="reference_frames|mask"):
            replace(record, reference_frames=count, condition_kind=kind)
    for kind in {"default", "reference_images", "video"} - {record.condition_kind}:
        with pytest.raises(ValueError, match="condition_kind"):
            replace(record, condition_kind=kind)


def test_reference_frames_without_a_video(record):
    latents = record.condition_latents.clone()
    latents[:, 16:] = 0
    with pytest.raises(ValueError, match="from 0 to 3"):
        replace(record, **seal(record, condition_latents=latents), reference_frames=4)


def set_zero(channels, frame):
    return lambda x: edit(x, (0, channels, frame), 0)


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda x: torch.cat([x[:, 16:32], x[:, :16], x[:, 32:]], 1), "content"),
        (lambda x: torch.cat([x[:, 32:], x[:, :32]], 1), "mask"),
        (lambda x: edit(x, (slice(None), slice(32, None)), 1), "mask"),
        (lambda x: edit(x, (0, 40, 3, 1, 1), 0), "mask"),
        (lambda x: edit(x, (1, 95, 0, 3, 5), 1), "mask"),
        (lambda x: edit(x, (1, slice(32, None), 3), 0.5), "mask"),
        (lambda x: edit(x, (1, 20, 1, 0, 0), 1), "content"),
        (set_zero(slice(0, 16), 0), "content"),
        (set_zero(slice(0, 16), 3), "content"),
        (set_zero(slice(16, 32), 2), "content"),
        (lambda x: x.flip(2), "mask"),
        (lambda x: x.float(), "condition_latents"),
        (lambda x: x[:, :, :3], "condition_latents"),
        (lambda x: x[:, :95], "condition_latents"),
        (lambda x: x.transpose(3, 4), "condition_latents"),
        (lambda x: edit(x, (0, 0, 0, 0, 0), torch.nan), "finite"),
    ],
    ids=(
        "swapped content,mask first,mask of ones,hole,reference in mask,half mask,"
        "content to change,no reference,no kept frame,no changed frame,reversed frames,"
        "FP32,frame missing,channel missing,sides swapped,NaN"
    ).split(","),
)
def test_wrong_condition(record, change, message):
    """Each condition is sealed again, so the digests agree with it."""
    changes = seal(record, condition_latents=change(record.condition_latents))
    with pytest.raises(ValueError, match=message):
        replace(record, **changes)


def test_odd_latent_size(record):
    names = ("condition_latents", "velocity", "noise", "all_latents")
    cut = {name: getattr(record, name)[..., :5] for name in names}
    with pytest.raises(ValueError, match="patch"):
        replace(record, **cut)
    cut = {name: getattr(record, name)[..., :3, :] for name in names}
    with pytest.raises(ValueError, match="patch"):
        replace(record, **cut)
    channels = {name: getattr(record, name)[:, :, :8] for name in names[1:]}
    with pytest.raises(ValueError, match="condition_latents"):
        replace(record, **channels)


# Schedule, formula and evidence


def test_schedule_comes_from_the_table(record):
    assert isinstance(record.sigma_max, float) and isinstance(record.sigma_min, float)
    assert (record.sigma_max, record.sigma_min) == (SAMPLER["sigmas"][1], 0.0)
    assert record.token_grid == (4, 2, 3)
    for steps in (1, 24, 25):
        part = make_record(samples=1, steps=steps)
        assert (part.sigma_max, part.sigma_min) == (SAMPLER["sigmas"][1], 0.0)


def neighbour(record):
    return {"all_timesteps": TIMESTEPS[1:4].expand(2, -1)}


def rounded(record):
    timesteps = record.all_timesteps.bfloat16()
    assert timesteps[0, 0] == 1000 != record.all_timesteps[0, 0]
    return {"model_timesteps": timesteps.float()}


@pytest.mark.parametrize(
    "change, message",
    [
        (
            lambda r: neighbour(r) | {"model_timesteps": neighbour(r)["all_timesteps"].float()},
            "belong",
        ),
        (neighbour, "belong"),
        (
            lambda r: {"all_timesteps": edit(r.all_timesteps, (1, 2), int(TIMESTEPS[2]) - 1)},
            "belong",
        ),
        (
            lambda r: {"model_timesteps": neighbour(r)["all_timesteps"].float()},
            "model_timesteps",
        ),
        (rounded, "model_timesteps"),
        (lambda r: {"all_timesteps": r.all_timesteps.float()}, "all_timesteps"),
        (lambda r: {"model_timesteps": r.all_timesteps}, "model_timesteps"),
        (lambda r: {"sigma": edit(r.sigma, (1, 2), 0.97)}, "sigma_table"),
        (lambda r: {"sigma": torch.nextafter(r.sigma, torch.zeros(()))}, "sigma_table"),
        (lambda r: {"sigma_next": r.sigma}, "sigma_table"),
        (lambda r: {"sigma_next": edit(r.sigma_next, (1, 0), 0.98)}, "sigma_table"),
        (lambda r: {"sigma": r.sigma.double()}, "sigma must be FP32"),
        (lambda r: {"sigma_next": r.sigma_next.double()}, "sigma_next must be FP32"),
        (lambda r: {"sigma_table": TABLE.double()}, "sigma_table"),
        (lambda r: {"sigma_table": None}, "sigma_table"),
        (lambda r: {"sigma_table": TABLE[None]}, "sigma_table"),
        (lambda r: {"sigma_table": TABLE[:3]}, "sigma_table"),
        (lambda r: {"sigma_table": TABLE[1:]}, "sigma_table"),
        (lambda r: {"sigma_table": TABLE[:-1]}, "final"),
        (lambda r: {"sigma_table": edit(TABLE, 9, float(TABLE[8]))}, "decreas"),
        (lambda r: {"sigma_table": TABLE.flip(0)}, "decreas"),
        (lambda r: {"sigma_table": TABLE[:, None]}, "sigma_table"),
        (
            lambda r: {
                "all_timesteps": r.all_timesteps * 2 + 1,
                "model_timesteps": r.model_timesteps * 2 + 1,
                "sigma": r.sigma * 2,
                "sigma_next": r.sigma_next * 2,
                "sigma_table": TABLE * 2,
            },
            "at 1 or below",
        ),
        (lambda r: {"sigma_table": edit(TABLE, 9, torch.nan)}, "finite"),
        (lambda r: {"noise": r.noise.bfloat16()}, "noise must be FP32"),
        (lambda r: {"all_log_probs": r.all_log_probs.bfloat16()}, "all_log_probs must be FP32"),
        (lambda r: {"velocity": r.velocity.double()}, "velocity"),
        (
            lambda r: {"noise": r.noise[:, 1:], "all_log_probs": r.all_log_probs[:, 1:]},
            "every step",
        ),
        (
            lambda r: {
                "noise": r.noise[:, 1:],
                "all_log_probs": r.all_log_probs[:, 1:],
                "sde_start": 1,
            },
            "every step",
        ),
        (lambda r: {"noise_formula": "dance_grpo"}, "noise_formula"),
        (lambda r: {"noise_formula": None}, "noise_formula"),
        (lambda r: {"log_prob_frames": (2, 3)}, "log_prob_frames"),
        (lambda r: {"log_prob_frames": (0, 1, 3, 2)}, "log_prob_frames"),
        (lambda r: {"log_prob_frames": None}, "log_prob_frames"),
    ],
)
def test_formula_rules(record, change, message):
    with pytest.raises(ValueError, match=message):
        replace(record, **change(record))


def test_table_without_the_final_entry():
    """One step uses only two entries, so the slices cannot show that the last one is missing."""
    assert make_record(steps=1).sigma_min == 0
    with pytest.raises(ValueError, match="final"):
        make_record(steps=1, sigma_table=TABLE[:-1])
    with pytest.raises(ValueError, match="sigma_table"):
        make_record(
            steps=1, sigma_table=torch.tensor([TABLE[0], 0.0]), sigma_next=torch.zeros(2, 1)
        )


def test_table_that_starts_at_one():
    table = edit(TABLE, 0, 1.0)
    timesteps = edit(TIMESTEPS[:1], 0, 1000)[None]
    make_record(
        samples=1,
        steps=1,
        sigma_table=table,
        sigma=table[None, :1],
        all_timesteps=timesteps,
        model_timesteps=timesteps.float(),
    )


def test_fp32_velocity_is_accepted(record):
    """The recipe combines the CFG branches in FP32."""
    assert replace(record, velocity=record.velocity.float()).velocity.dtype == torch.float32


@pytest.mark.parametrize(
    "name, values",
    [
        ("run_id", ["", " ", None, "unknown"]),
        ("profile_id", ["", " ", "unknown"]),
        ("adapter_version", ["", " ", "auto"]),
        ("encoder", ["", "auto", None]),
        ("encoder_version", ["", "Unknown", 0.35]),
        ("encoder_sha256", ["", None, VAE_SHA256[:-1] + "0"]),
        ("encoder_dtype", ["float16", "bf16", torch.float32, None]),
        ("encoding_batch_size", [0, -1, 1.0, True, None]),
    ],
)
def test_text_fields(record, name, values):
    for value in values:
        with pytest.raises(ValueError, match=name):
            replace(record, **{name: value})


@pytest.mark.parametrize("name", ["hint_digests", "mean_digests"])
def test_evidence_digests(record, name):
    digests = getattr(record, name)
    unfilled = edit(digests, (1, 2), 0)
    for wrong in (digests[:, :2], digests[:1], digests[..., :31], digests.long(), unfilled, "x"):
        with pytest.raises(ValueError, match=name):
            replace(record, **{name: wrong})
    if name == "hint_digests":
        for wrong in (digests[:, :, :1], digests[:, :, :, :14], digests.transpose(2, 3)):
            with pytest.raises(ValueError, match=name):
                replace(record, **{name: wrong})


# Comparison

START = (None, 0)
CASES = {
    "profile_id": ("strict-2", (None, None)),
    "adapter_version": ("lora-4", (None, None)),
    "cfg_branches": (("positive", "negative"), (None, None)),
    "cfg_scale": (5.0, (None, None)),
    "sde_start": (1, (None, None)),
    "prompt_embeds": ((1, 0, 0), (None, None)),
    "negative_prompt_embeds": ((1, 0, 0), (None, None)),
    "all_latents": ((1, 2), (1, 1)),
    "all_timesteps": ((1, 2), (2, 1)),
    "model_timesteps": ((1, 2), (2, 1)),
    "sigma": ((1, 2), (2, 1)),
    "sigma_next": ((1, 2), (2, 1)),
    "velocity": ((1, 2), (2, 1)),
    "noise": ((1, 2), (2, 1)),
    "all_log_probs": ((1, 2), (2, 1)),
    "checkpoint_id": (LARGE, START),
    "control_blocks": (tuple(range(15)), START),
    "hint_scales": ((14,), START),
    "condition_kind": ("default", START),
    "reference_frames": (1, START),
    "condition_latents": ((1, 95, 3, 3, 5), (None, 1)),
    "encoder": ("AutoencoderKLWanVACE", START),
    "encoder_version": ("diffusers 0.43.0", START),
    "encoder_sha256": ("0" * 64, START),
    "encoder_dtype": ("bfloat16", START),
    "encoding_batch_size": (4, START),
    "noise_formula": ("dance_grpo", START),
    "sigma_table": ((20,), START),
    "log_prob_frames": ((2, 3), START),
    "hint_digests": ((1, 2, 1, 14, 31), (2, 1)),
    "mean_digests": ((1, 2, 31), (2, 1)),
}
# run_id names the run. The constructor computes both digests again from compared tensors.
NOT_COMPARED = {"run_id", "condition_digests", "sample_digests"}
REPORTED_AS = {
    "condition_latents": "condition_digests",
    "hint_digests": "hint_digests.positive.vace_blocks.14",
}


def past_the_constructor(record, **changes):
    changed = replace(record)
    for name, value in changes.items():
        object.__setattr__(changed, name, value)
    return changed


def test_every_field_has_a_case():
    names = {item.name for item in fields(VaceTrajectory)}
    assert names == CASES.keys() | NOT_COMPARED and not CASES.keys() & NOT_COMPARED


@pytest.mark.parametrize("name", CASES)
def test_every_field_is_compared(record, name):
    value, (step, sample) = CASES[name]
    tensor = getattr(record, name)
    if isinstance(tensor, torch.Tensor):
        value = edit(tensor, value, tensor[value] + 1)
    changed = past_the_constructor(record, **{name: value})
    mismatch = TrajectoryMismatch(REPORTED_AS.get(name, name), step, sample)
    assert compare_trajectories(record, changed) == mismatch
    assert compare_trajectories(changed, record) == mismatch


def test_hint_mismatch_names_branch_and_block(record):
    for branch, name in enumerate(record.cfg_branches):
        for block in (0, 7):
            digests = record.hint_digests
            index = (1, 1, branch, block, 0)
            changed = replace(record, hint_digests=edit(digests, index, digests[index] + 1))
            expected = f"hint_digests.{name}.vace_blocks.{block}"
            assert compare_trajectories(record, changed) == TrajectoryMismatch(expected, 1, 1)


def test_missing_evidence_is_a_mismatch(record):
    for name in ("hint_digests", "mean_digests"):
        without = replace(record, **{name: None})
        assert compare_trajectories(without, replace(without)) is None
        assert compare_trajectories(record, without) == TrajectoryMismatch(name, None, 0)
        assert compare_trajectories(without, record) == TrajectoryMismatch(name, None, 0)


def test_other_dtype_is_a_mismatch(record):
    """The dtype is part of the record, even if the values are equal."""
    changed = replace(record, hint_scales=record.hint_scales.float())
    assert compare_trajectories(record, changed) == TrajectoryMismatch("hint_scales")


def test_condition_encoded_in_another_dtype(record):
    """Ablation A02: the digest is named before the encoder's dtype and before any step."""
    latents = record.condition_latents
    changes = seal(record, condition_latents=edit(latents, (1, 3, 2), latents[1, 3, 2] * 1.01))
    other = replace(record, **changes, encoder_dtype="bfloat16", all_log_probs=record.sigma)
    assert compare_trajectories(record, other) == TrajectoryMismatch("condition_digests", None, 1)


def test_first_difference_follows_execution_order(record):
    """Each change comes before the ones already made."""
    order = "all_latents mean_digests noise velocity hint_digests sigma_next".split()
    changes = {}
    for name in order:
        tensor = getattr(record, name)
        index = (0, 1 + (name == "all_latents"))
        changes[name] = edit(tensor, index, tensor[index] + 1)
        expected = "hint_digests.negative.vace_blocks.0" if name == "hint_digests" else name
        mismatch = compare_trajectories(record, past_the_constructor(record, **changes))
        assert mismatch == TrajectoryMismatch(expected, 1, 0)


def test_lists_become_tuples(record):
    lists = {name: list(getattr(record, name)) for name in ("control_blocks", "log_prob_frames")}
    assert compare_trajectories(record, replace(record, **lists)) is None


def test_run_id_is_not_compared(record):
    assert compare_trajectories(record, replace(record, run_id="replay-1")) is None


# Profile


def sites(checkpoint=SMALL):
    """The modules with weights, by the names in the released files."""
    schema = expected_transformer_schema(load_checkpoint_profile(checkpoint)["config"])
    return {name.removesuffix(".weight") for name in schema if name.endswith(".weight")}


@pytest.mark.parametrize("checkpoint", [SMALL, LARGE])
def test_profile_scope(checkpoint):
    expected = {"condition_latents": "recorded", "control_branch": "strict"}
    assert check_vace_profile(dict.fromkeys(sites(checkpoint)), checkpoint) == expected


def test_profile_without_a_control_site():
    control = sorted(name for name in sites() if name.startswith("vace_"))
    assert len(control) == 15 * 16 + 2
    for name in control:
        with pytest.raises(ValueError, match=f"{name}'"):
            check_vace_profile(sites() - {name}, SMALL)


@pytest.mark.parametrize(
    "names, message",
    [
        (sites() | {"vae.encoder.conv_in"}, "recorded"),
        (sites() | {"pipeline.image_VAE"}, "recorded"),
        (sites(LARGE), "missing"),
        (sites() | {"vace_blocks.15.attn1.to_q"}, "vace_blocks.15"),
        (sites() | {"transformer.vace_blocks.0.proj_out"}, "unexpected"),
        (sites() | {"blocks.7.new"}, "vace_blocks.0.new"),
        ({name for name in sites() if name.startswith("vace_")}, "main block"),
        ({f"transformer.{name}" for name in sites()}, "main block"),
        (set(), "main block"),
    ],
    ids=(
        "VAE,VAE of a pipeline,14B,block 15,second prefix,new site,no main block,other prefix,empty"
    ).split(","),
)
def test_wrong_profile(names, message):
    with pytest.raises(ValueError, match=message):
        check_vace_profile(names, SMALL)


def test_profile_of_a_model_without_control_branch():
    with pytest.raises(ValueError, match="no control branch"):
        check_vace_profile(sites("wan2.1-t2v-1.3b"), "wan2.1-t2v-1.3b")
