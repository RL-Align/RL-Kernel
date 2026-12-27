# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan VACE rollout and training evidence with its condition (RFC #1353 row 02)."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from rl_engine.models.wan.checkpoint_identity import load_checkpoint_profile
from rl_engine.models.wan.trajectory import WanTrajectory, _tensor_bytes

_SCHEMA = "wan-vace-trajectory-v1"
_VAE_WEIGHTS = "vae/diffusion_pytorch_model.safetensors"
# The order of comparison. The digest of the condition comes before the claims about its encoder.
_COMPARED_ONCE = (
    "checkpoint_id",
    "control_blocks",
    "condition_kind",
    "reference_frames",
    "condition_digests",
    "hint_scales",
    "noise_formula",
    "sigma_table",
    "log_prob_frames",
    "encoder",
    "encoder_version",
    "encoder_sha256",
    "encoder_dtype",
    "encoding_batch_size",
    "hint_digests",
    "mean_digests",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def tensor_digest(tensor: Tensor) -> Tensor:
    """Hash each sample of a batch-first tensor; returns UINT8 ``[B, 32]`` on the CPU.

    A digest is the SHA-256 of ``"{dtype}|{shape}|contiguous|"``, such as
    ``"bfloat16|(4290, 1536)|contiguous|"``, and the bytes of the sample in row-major order. The
    shape is that of one sample, without the batch axis. UINT8 input is hashed like any other.

    Every digest stored in a :class:`VaceTrajectory` is made by this function. It cannot know what
    it is given, so each caller follows these rules:

    - **Condition:** ``condition_latents``, BF16, one sample ``[96, F, H, W]``.
    - **Hint:** what the output projection of the control block returns, *before* the scale, in the
      dtype that the projection returns (BF16 in the strict profile). One sample is
      ``[tokens, width]``, complete: gathered from all sequence-parallel ranks and without the
      tokens that pad a sequence for them.
    - **Mean:** ``prev_sample_mean`` of row 07, FP32, one sample ``[C, F, H, W]``.
    """
    _require(
        tensor.ndim >= 2 and tensor.numel() > 0, "a digest needs a nonempty batch-first tensor"
    )
    dtype = str(tensor.dtype).removeprefix("torch.")
    header = f"{dtype}|{tuple(tensor.shape[1:])}|contiguous|".encode()
    rows = []
    for sample in tensor:
        digest = hashlib.sha256(header)
        digest.update(_tensor_bytes(sample).contiguous().numpy())
        rows.append(list(digest.digest()))
    return torch.tensor(rows, dtype=torch.uint8)


def sample_digest(
    condition_digests: Tensor,
    prompt_embeds: Tensor,
    negative_prompt_embeds: Tensor | None,
    initial_latents: Tensor,
) -> Tensor:
    """Bind each sample's condition, prompts and initial latent ``[B, C, F, H, W]``.

    The digests of the four parts (three without a negative prompt) are stacked in this order to
    UINT8 ``[B, 4, 32]``, and :func:`tensor_digest` of that is the result.
    """
    _require(
        condition_digests.dtype == torch.uint8 and condition_digests.shape[1:] == (32,),
        "condition_digests must be UINT8 [B, 32]",
    )
    inputs = [prompt_embeds, negative_prompt_embeds, initial_latents]
    parts = [condition_digests.cpu()] + [tensor_digest(x) for x in inputs if x is not None]
    _require(len({len(part) for part in parts}) == 1, "all inputs must have the same batch size")
    return tensor_digest(torch.stack(parts, dim=1))


def _vace_config(profile: dict[str, Any]) -> dict[str, Any]:
    config = profile["config"]
    _require("vace_layers" in config, f"{profile['checkpoint_id']} has no control branch")
    return config


@dataclass(frozen=True, eq=False, kw_only=True)
class VaceTrajectory(WanTrajectory):
    """A :class:`WanTrajectory` with its VACE condition and the settings that use it.

    Tensors of the base class keep their shapes, with S = T: every step is stochastic.
    ``all_timesteps`` are the INT64 values of the scheduler, ``model_timesteps`` the same values in
    FP32. The SDE tensors are FP32; ``velocity``, after CFG, is BF16 or FP32. So are the prompt
    embeddings, both in the same dtype.

    - ``run_id`` names the run that made the record. It is stored, not compared.
    - ``control_blocks`` are the main blocks that take a hint, ``vace_layers`` of the checkpoint.
      ``hint_scales`` ``[L]`` has one scale for each, BF16 or FP32: 0.7 is another number in BF16.
      Multiply by the Python numbers of ``hint_scales.tolist()``, which keep the stored value and
      the dtype of the hint. A 0-dim FP32 tensor on the GPU is rounded to the BF16 of the hint
      first, and a slice ``[:1]`` of an FP32 tensor promotes the hint to FP32.
    - ``condition_latents`` is BF16 ``[B, 96, F, H, W]``: 16 channels of kept content, 16 of content
      to change, 64 of mask. The first ``reference_frames`` latent frames are reference images.
      ``condition_kind`` is ``"default"`` without them and ``"reference_images"`` with them.
    - ``condition_digests`` and ``sample_digests``, ``[B, 32]``, come from :func:`tensor_digest` and
      :func:`sample_digest`. **Seal once, where the condition is encoded and the initial latent is
      drawn, then carry both** through every shuffle and slice of the batch. Digests computed again
      after a wrong shuffle agree with it.
    - ``encoder_sha256`` is the VAE weight file. ``encoding_batch_size`` is that of the VAE call.
    - ``sigma_table`` is the scheduler's whole table ``[N+1]``, also if fewer steps were run.
    - ``log_prob_frames`` are the latent frames in the log-probability: all of them for
      ``noise_formula`` ``"identity_grpo"``, reference frames included.
    - ``hint_digests`` ``[B, T, G, L, 32]``, with G in the order of ``cfg_branches``, and
      ``mean_digests`` ``[B, T, 32]`` follow the rules in :func:`tensor_digest`. ``None`` means not
      captured, and two records without them compare as equal.

    The record accepts these wrong inputs; the rows of RFC #1353 in parentheses must check them:

    - Condition, prompts and initial latent that did not belong together, or had swapped roles, when
      they were sealed (03, and 21 for each prompt).
    - Content that was encoded wrongly, reference images in another order, or a source video under a
      mask of ones (03). Kept and changed content in swapped order if there is no reference frame;
      for the default condition both have the same values (03).
    - What the encoder fields say. ``encoder_sha256`` must have the pinned value, but no file is
      read: the caller hashes the file that it loaded (03).
    - Text in ``profile_id`` and ``adapter_version`` that does not describe the run
      (08, 09, 10, 16), and any finite ``cfg_scale`` (09).
    - Scales, blocks and weights that the model did not use (05, 06, 09, 10).
    - Another table with valid values, one without its first entries, and timesteps rounded in
      another way (03 and 08 compare with the fixture).
    - Log-probabilities, noise, velocities and latents that do not follow from each other (08).
    - Digests of a hint or mean of another sample, step, CFG branch or block, or hashed against the
      rules (08, 09, 10, 13). Only shape, dtype and an unfilled digest of zeros are checked.
    - Two records with the same ``run_id`` (08, 09, 10, 16), or both without hints or means
      (08, 09, 10).

    A file is checked like new arguments. The digests cover only what they name: a changed velocity
    or scale in a file is not found.

    :func:`compare_trajectories` reports a difference in a setting that this class adds for sample
    0, or without a sample if shape or dtype differ; settings of the base class have no sample. A
    hint is named by branch and control block, such as ``hint_digests.positive.vace_blocks.3``.
    """

    run_id: str
    checkpoint_id: str
    control_blocks: tuple[int, ...]
    hint_scales: Tensor
    condition_kind: str
    reference_frames: int
    condition_latents: Tensor
    condition_digests: Tensor
    sample_digests: Tensor
    encoder: str
    encoder_version: str
    encoder_sha256: str
    encoder_dtype: str
    encoding_batch_size: int
    noise_formula: str
    sigma_table: Tensor
    log_prob_frames: tuple[int, ...]
    hint_digests: Tensor | None
    mean_digests: Tensor | None

    def __post_init__(self, take_ownership: bool) -> None:
        super().__post_init__(take_ownership)
        profile = load_checkpoint_profile(self._check_text())
        self._check_model(profile)
        self._check_condition(profile["config"])
        self._check_schedule()
        self._check_evidence()

    def _check_text(self) -> str:
        names = "run_id profile_id adapter_version checkpoint_id condition_kind noise_formula"
        encoder = "encoder encoder_version encoder_sha256 encoder_dtype"
        for name in f"{names} {encoder}".split():
            text = getattr(self, name)
            known = isinstance(text, str) and text.strip().lower() not in ("", "unknown", "auto")
            _require(known, f"{name} is required")
            # torch.load(weights_only=True) refuses subclasses such as TorchVersion.
            object.__setattr__(self, name, str(text))
        return self.checkpoint_id

    def _check_model(self, profile: dict[str, Any]) -> None:
        blocks = _vace_config(profile)["vace_layers"]
        _require(
            isinstance(self.control_blocks, (tuple, list)) and list(self.control_blocks) == blocks,
            f"control_blocks must be {blocks} for {self.checkpoint_id}",
        )
        object.__setattr__(self, "control_blocks", tuple(blocks))
        scales = self.hint_scales
        _require(
            isinstance(scales, Tensor)
            and scales.dtype in (torch.bfloat16, torch.float32)
            and scales.shape == (len(blocks),),
            f"hint_scales must be a BF16 or FP32 tensor with {len(blocks)} values",
        )
        pinned = profile["files"][_VAE_WEIGHTS]["sha256"]
        _require(self.encoder_sha256 == pinned, f"encoder_sha256 must be {pinned}")
        _require(
            self.encoder_dtype in ("float32", "bfloat16"),
            "encoder_dtype must be 'float32' or 'bfloat16'",
        )
        size = self.encoding_batch_size
        _require(type(size) is int and size >= 1, "encoding_batch_size must be a positive integer")

    def _check_condition(self, config: dict[str, Any]) -> None:
        batch, _, channels, frames, height, width = self.all_latents.shape
        latents, shape = self.condition_latents, (batch, config["vace_in_channels"])
        _require(
            isinstance(latents, Tensor)
            and latents.dtype == torch.bfloat16
            and latents.shape == (*shape, frames, height, width)
            and channels == config["in_channels"],
            f"condition_latents must be BF16 {[*shape, 'F', 'H', 'W']}, with F, H and W of latents "
            f"with {config['in_channels']} channels",
        )
        patch = config["patch_size"]
        divisible = all(n % p == 0 for n, p in zip((frames, height, width), patch, strict=True))
        _require(divisible, f"the latent size must be a multiple of the patch size {patch}")

        count = self.reference_frames
        _require(
            type(count) is int and 0 <= count < frames,
            f"reference_frames must be an integer from 0 to {frames - 1}",
        )
        kind = "reference_images" if count else "default"
        _require(
            self.condition_kind == kind,
            f"condition_kind must be {kind!r} with {count} reference frames",
        )
        kept, changed = latents[:, :channels], latents[:, channels : 2 * channels]
        mask = latents[:, 2 * channels :]
        _require(
            not mask[:, :, :count].any() and bool((mask[:, :, count:] == 1).all()),
            f"the mask must be 0 in the {count} reference frames and 1 in all others",
        )
        # A frame that was never encoded is zero; the VAE does not return zeros for a black one.
        used = [part.ne(0).flatten(3).any(dim=3).any(dim=1) for part in (kept, changed)]
        _require(bool(used[0].all()), "kept content must not be zero in any latent frame")
        _require(
            not used[1][:, :count].any() and bool(used[1][:, count:].all()),
            "content to change must be zero in the reference frames and in no other frame",
        )

        prompts = {
            x.dtype for x in (self.prompt_embeds, self.negative_prompt_embeds) if x is not None
        }
        _require(
            prompts in ({torch.bfloat16}, {torch.float32}),
            "prompt_embeds and negative_prompt_embeds must both be BF16 or both FP32",
        )
        digests = tensor_digest(latents)
        self._check_digests("condition_digests", (batch,))
        _require(
            torch.equal(self.condition_digests.cpu(), digests),
            "condition_digests do not belong to condition_latents",
        )
        self._check_digests("sample_digests", (batch,))
        sealed = sample_digest(
            digests, self.prompt_embeds, self.negative_prompt_embeds, self.all_latents[:, 0]
        )
        _require(
            torch.equal(self.sample_digests.cpu(), sealed),
            "sample_digests do not belong to this condition, prompts and initial latent",
        )

    def _check_schedule(self) -> None:
        steps = self.all_timesteps.shape[1]
        _require(
            self.all_log_probs.shape[1] == steps,
            "every step must have noise and a log-probability",
        )
        for name in ("model_timesteps", "sigma", "sigma_next", "noise", "all_log_probs"):
            _require(getattr(self, name).dtype == torch.float32, f"{name} must be FP32")
        _require(
            self.velocity.dtype in (torch.bfloat16, torch.float32), "velocity must be BF16 or FP32"
        )

        table = self.sigma_table
        _require(
            isinstance(table, Tensor)
            and table.dtype == torch.float32
            and table.ndim == 1
            and len(table) > max(2, steps),
            "sigma_table must be FP32 [N+1] with N >= 2 and an entry for every step",
        )
        table = table.cpu()
        _require(bool((table[1:] < table[:-1]).all()), "sigma_table must decrease")
        _require(table[0].item() <= 1, "sigma_table must start at 1 or below")
        _require(table[-1].item() == 0, "sigma_table must hold the final entry 0")
        sigma = self.sigma.cpu()
        for name, pair, entries in (
            ("sigma", sigma, table[:steps]),
            ("sigma_next", self.sigma_next.cpu(), table[1 : steps + 1]),
        ):
            _require(
                torch.equal(pair, entries.expand_as(pair)),
                f"{name} must hold the first steps of sigma_table for every sample",
            )

        timesteps = self.all_timesteps.cpu()
        _require(timesteps.dtype == torch.int64, "all_timesteps must be INT64")
        # Compared in FP64: in BF16 a rounded timestep would look equal.
        exact = timesteps.double()
        _require(
            bool(((exact - 1000 * sigma.double()).abs() < 1).all()),
            "all_timesteps do not belong to the sigma of their step",
        )
        _require(
            torch.equal(self.model_timesteps.cpu().double(), exact),
            "model_timesteps must equal all_timesteps",
        )

    def _check_evidence(self) -> None:
        _require(self.noise_formula == "identity_grpo", "noise_formula must be 'identity_grpo'")
        batch, steps = self.all_timesteps.shape
        frames = self.all_latents.shape[3]
        counted = self.log_prob_frames
        _require(
            isinstance(counted, (tuple, list)) and list(counted) == list(range(frames)),
            f"log_prob_frames must be all {frames} latent frames for {self.noise_formula}",
        )
        object.__setattr__(self, "log_prob_frames", tuple(range(frames)))
        if self.hint_digests is not None:
            chains = (len(self.cfg_branches), len(self.control_blocks))
            self._check_digests("hint_digests", (batch, steps, *chains))
        if self.mean_digests is not None:
            self._check_digests("mean_digests", (batch, steps))

    def _check_digests(self, name: str, shape: tuple[int, ...]) -> None:
        digests = getattr(self, name)
        _require(
            isinstance(digests, Tensor)
            and digests.dtype == torch.uint8
            and digests.shape == (*shape, 32),
            f"{name} must be UINT8 {[*shape, 32]}",
        )
        _require(bool(digests.any(dim=-1).all()), f"{name} has an unfilled digest")

    @property
    def token_grid(self) -> tuple[int, int, int]:
        """Frames, height and width of the video tokens, reference frames included."""
        patch = load_checkpoint_profile(self.checkpoint_id)["config"]["patch_size"]
        frames, height, width = self.all_latents.shape[3:]
        return frames // patch[0], height // patch[1], width // patch[2]

    @property
    def sigma_max(self) -> float:
        """The second entry of the table, as the recipe reads it, not the first."""
        return self.sigma_table[1].item()

    @property
    def sigma_min(self) -> float:
        return self.sigma_table[-1].item()

    def save(self, path: str | Path) -> None:
        torch.save(dict(vars(self), schema=_SCHEMA), path)

    @classmethod
    def load(cls, path: str | Path) -> VaceTrajectory:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.pop("schema", None) != _SCHEMA:
            raise ValueError("unsupported Wan VACE trajectory schema")
        wrong = payload.keys() ^ {item.name for item in fields(cls)}
        _require(not wrong, f"missing or unexpected fields: {sorted(wrong)}")
        return cls(**payload, take_ownership=True)

    def _observations(self) -> Iterator[tuple[int | None, str, Tensor]]:
        for name in _COMPARED_ONCE:
            value = getattr(self, name)
            if name == "condition_digests":
                yield None, name, tensor_digest(self.condition_latents)
            elif name in ("hint_digests", "mean_digests"):
                yield None, name, _setting(value is None)
            else:
                yield None, name, value[None] if isinstance(value, Tensor) else _setting(value)
        for step, name, value in super()._observations():
            if name == "velocity" and self.hint_digests is not None:
                for g, branch in enumerate(self.cfg_branches):
                    for block in range(len(self.control_blocks)):
                        site = f"hint_digests.{branch}.vace_blocks.{block}"
                        yield step, site, self.hint_digests[:, step, g, block]
            if name == "all_latents" and step is not None and self.mean_digests is not None:
                yield step, "mean_digests", self.mean_digests[:, step]
            yield step, name, value


def _setting(value: object) -> Tensor:
    # One digest [1, 32], because the comparison reads tensors of equal shape.
    return tensor_digest(torch.tensor([list(repr(value).encode())], dtype=torch.uint8))


def check_vace_profile(site_names: Iterable[str], checkpoint_id: str) -> dict[str, str]:
    """Check that a strict profile covers the control branch and leaves the VAE out.

    ``site_names`` are the module paths that a strict profile lists, such as the keys of its
    operators. The main blocks define what a block consists of: each control block must list every
    site that any main block lists, and its projections. A path with ``vae`` in it, in any case, is
    rejected, because the latents of the condition are recorded and no VAE may run.

    **Rows 06, 08, 09, 10 and 16 call this before their run**; no other function does. It sees names
    only. A site that is missing from all blocks (06, and row 15 of RFC #1352) or from a main block
    (row 15 of RFC #1352), what really ran (the readback of the profile) and a VAE with another name
    or outside the profile (08) are not visible. Row 05 names the site of the hint addition and adds
    it here.
    """
    config = _vace_config(load_checkpoint_profile(checkpoint_id))
    names = set(site_names)
    vae = sorted(name for name in names if "vae" in name.lower())
    _require(not vae, f"the condition is recorded, so no VAE site may be listed: {vae}")
    kinds = {found[1] for name in names if (found := re.fullmatch(r"blocks\.\d+\.(.+)", name))}
    _require(bool(kinds), "the profile lists no main block")

    blocks = range(len(config["vace_layers"]))
    expected = {f"vace_blocks.{i}.{kind}" for i in blocks for kind in kinds | {"proj_out"}}
    expected |= {"vace_patch_embedding", "vace_blocks.0.proj_in"}
    missing = sorted(expected - names)
    _require(not missing, f"missing control branch sites: {missing}")
    extra = sorted(name for name in names - expected if re.search(r"(^|\.)vace_", name))
    _require(not extra, f"unexpected control branch sites: {extra}")
    return {"condition_latents": "recorded", "control_branch": "strict"}
