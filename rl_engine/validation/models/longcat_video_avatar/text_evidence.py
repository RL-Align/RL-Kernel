# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Record of one text encoder call of LongCat-Video-Avatar 1.6, linked to an AI2V trace by digests.

A record states what the caller passed in. It does not check that

- the token IDs are those of the prompts, or lie in the vocabulary,
- the states are those of the token IDs, or in the same order of samples,
- ``negative`` is right,
- the named checkpoint and versions made the token IDs and the states.

``check_text_record`` compares the digests of states and mask with those of a trace.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from rl_engine.models.longcat_video_avatar.checkpoint_identity import CHECKPOINT
from rl_engine.models.longcat_video_avatar.text_conditioning import MAX_TOKENS, TextStates
from rl_engine.validation.cross_config._execution import canonical_fingerprint
from rl_engine.validation.cross_config._json import strict_json_loads
from rl_engine.validation.cross_config.schema import SerializableModel

from .evidence_schema import AvatarTrace, TensorRecord, _check_digest, _record

SCHEMA = "longcat-video-avatar-1.6.text.v1"
TENSORS = ("token_ids", "prompt_attention_mask", "prompt_embeds")


@dataclass(frozen=True)
class TextRecord(SerializableModel):
    """Prompts, versions, and the digests of token IDs, mask and states. Roles are the trace's."""

    negative: bool
    prompts: tuple[str, ...]  # before the cleaning
    revision: str  # of the snapshot with the tokenizer and the encoder
    checkpoint_sha256: str  # as in CaptureProfile
    ftfy_version: str
    tokenizers_version: str
    transformers_version: str
    torch_version: str
    token_ids: TensorRecord
    prompt_attention_mask: TensorRecord
    prompt_embeds: TensorRecord

    def __post_init__(self) -> None:
        _check_digest(self.checkpoint_sha256)
        names = self.revision, self.ftfy_version, self.tokenizers_version
        names += self.transformers_version, self.torch_version
        if not all(isinstance(name, str) and name.strip() for name in names):
            raise ValueError("expected the revision and all versions")
        if type(self.negative) is not bool:
            raise ValueError("negative must be boolean")
        listed = isinstance(self.prompts, (list, tuple))
        if not listed or not all(isinstance(p, str) for p in self.prompts):
            raise ValueError("expected a list of prompts")
        object.__setattr__(self, "prompts", tuple(self.prompts))
        for name in TENSORS:
            if getattr(self, name).role != name:
                raise ValueError(f"wrong tensor role for {name}")
        batch = len(self.prompts)
        for name in TENSORS[:2]:
            if getattr(self, name).spec != ("BS", "torch.int64", (batch, MAX_TOKENS)):
                raise ValueError(f"expected int64 {name} shaped [batch, {MAX_TOKENS}]")
        layout, dtype, shape = self.prompt_embeds.spec
        if (layout, dtype, shape[:3]) != ("BNSD", "torch.bfloat16", (batch, 1, MAX_TOKENS)):
            raise ValueError(f"expected BF16 prompt_embeds shaped [batch, 1, {MAX_TOKENS}, C]")

    @classmethod
    def capture(cls, out: TextStates, prompts: Sequence[str], *, negative: bool) -> TextRecord:
        """Record one output. The mask must end at the last ``</s>``, with only padding after it.

        A token whose state is all zero is refused: the encoder's states at the padding are kept.
        """
        import ftfy
        import tokenizers
        import transformers

        record = cls(
            negative=negative,
            prompts=prompts,
            revision=CHECKPOINT["video"]["revision"],
            checkpoint_sha256=canonical_fingerprint(CHECKPOINT),
            ftfy_version=ftfy.__version__,
            tokenizers_version=tokenizers.__version__,
            transformers_version=transformers.__version__,
            torch_version=str(torch.__version__),
            token_ids=TensorRecord.capture(out.token_ids, "BS", role="token_ids"),
            prompt_attention_mask=TensorRecord.capture(
                out.mask, "BS", role="prompt_attention_mask"
            ),
            prompt_embeds=TensorRecord.capture(out.states, "BNSD", role="prompt_embeds"),
        )
        ids, mask = out.token_ids.cpu(), out.mask.cpu()
        words = ids.eq(1).flip(1).cumsum(1).flip(1) > 0  # up to the last </s>, which has ID 1
        if not words[:, 0].all() or not torch.equal(mask, words.long()) or ids[~words].any():
            raise ValueError("the mask does not end at the last end token of token_ids")
        if not out.states.any(-1).all():
            raise ValueError("prompt_embeds has zeroed tokens")
        return record

    def to_json(self, *, indent: int | None = None) -> str:
        payload = {"schema": SCHEMA, **self.to_dict()}
        payload["sha256"] = canonical_fingerprint(payload)
        return json.dumps(payload, sort_keys=True, indent=indent)

    @classmethod
    def from_json(cls, text: str) -> TextRecord:
        try:
            payload = strict_json_loads(text)
            digest = payload.pop("sha256")
            if digest != canonical_fingerprint(payload):
                raise ValueError("text record digest mismatch")
            if payload.pop("schema") != SCHEMA:
                raise ValueError("unsupported text record schema")
            return cls(**{k: _record(v) if k in TENSORS else v for k, v in payload.items()})
        except (KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"invalid text record: {error}") from error


def check_text_record(record: TextRecord, trace: AvatarTrace) -> None:
    """Refuse a record whose states, mask or checkpoint are not those of the trace.

    Equal states need the same card, software, batch and matmul flags as the trace, and a record
    does not hold the flags. ``strict_environment`` turns off PyTorch's reduced-precision reduction
    for BF16, which is on by default. That changes the states of the released encoder, so a right
    strict run is refused against a trace of the released code at its defaults. A trace has no token
    IDs and no negative prompt.
    """
    if record.negative:
        raise ValueError("a trace does not hold the negative prompt")
    if record.checkpoint_sha256 != trace.profile.checkpoint_sha256:
        raise ValueError("the checkpoint is not that of the trace")
    if record.revision != CHECKPOINT["video"]["revision"]:
        raise ValueError("the revision is not the pinned one")
    for name in TENSORS[1:]:
        if getattr(record, name) != getattr(trace, name):
            raise ValueError(f"{name} is not that of the trace")
