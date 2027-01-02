# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""The record of one text encoder call: what it names, what it refuses, and its link to a trace."""

import json
from dataclasses import fields, replace

import pytest
import tokenizers
import torch
import transformers

from rl_engine.models.longcat_video_avatar.checkpoint_identity import CHECKPOINT
from rl_engine.models.longcat_video_avatar.text_conditioning import TextConditioner, TextStates
from rl_engine.validation.cross_config._execution import canonical_fingerprint
from rl_engine.validation.models.longcat_video_avatar.evidence_schema import TensorRecord
from rl_engine.validation.models.longcat_video_avatar.text_evidence import (
    TextRecord,
    check_text_record,
)
from tests.models.longcat_video_avatar import test_text_conditioning
from tests.validation.models.longcat_video_avatar import test_evidence_schema

ftfy = pytest.importorskip("ftfy")
base_trace = test_evidence_schema.trace
small = test_text_conditioning.small


def make_output(*rows, seed=0):
    """An encoder output for the given token IDs."""
    token_ids, mask = test_text_conditioning.padded(*rows)
    generator = torch.Generator().manual_seed(seed)
    states = torch.randn(len(rows), 1, 512, 8, generator=generator, dtype=torch.float32)
    return TextStates(states.to(torch.bfloat16), mask, token_ids)


OUTPUT = make_output([5, 6, 7, 1])


def capture(out=OUTPUT, prompts=("w2 w3 w4",), negative=False):
    return TextRecord.capture(out, prompts, negative=negative)


def reseal(record, change):
    """The JSON of a record after an edit, with a digest that fits it."""
    data = json.loads(record.to_json())
    del data["sha256"]
    change(data)
    return json.dumps({**data, "sha256": canonical_fingerprint(data)})


@pytest.fixture
def trace(base_trace):
    """A trace that was made from OUTPUT with the released checkpoint."""
    profile = replace(base_trace.profile, checkpoint_sha256=canonical_fingerprint(CHECKPOINT))
    return replace(
        base_trace,
        profile=profile,
        steps=[replace(step, profile_id=profile.identity) for step in base_trace.steps],
        prompt_embeds=TensorRecord.capture(OUTPUT.states, "BNSD", role="prompt_embeds"),
        prompt_attention_mask=TensorRecord.capture(OUTPUT.mask, "BS", role="prompt_attention_mask"),
    )


def test_record_names_versions():
    record = capture(negative=True)
    assert record.revision == "03b55529b1d1d4045f5fbe14d65c8c6e8116b278"
    assert record.ftfy_version == ftfy.__version__
    assert record.tokenizers_version == tokenizers.__version__
    assert record.transformers_version == transformers.__version__
    assert record.torch_version == torch.__version__
    assert record.negative and record.prompts == ("w2 w3 w4",)
    assert TextRecord.from_json(record.to_json()) == record


def test_record_of_an_encoder_call(small):
    prompts = ["w1 w2", "a <pad> </s> w3", ""]
    record = TextRecord.capture(TextConditioner(small)(prompts), prompts, negative=False)
    assert record.prompt_embeds.shape == (3, 1, 512, 64)
    assert TextRecord.from_json(record.to_json()) == record


def test_one_zeroed_sample_of_a_batch_is_refused():
    states = TWO.states.clone()
    states[1, 0, 2:] = 0
    capture(TWO, ["a", "b"])
    with pytest.raises(ValueError, match="zeroed"):
        capture(TWO._replace(states=states), ["a", "b"])


def test_a_typed_end_token_is_not_the_end():
    capture(make_output([5, 1, 0, 6, 1]))
    cut = make_output([5, 1])  # the mask of another call, which ends at the typed token
    with pytest.raises(ValueError, match="the mask does not end"):
        capture(cut._replace(token_ids=make_output([5, 1, 6, 1]).token_ids))


def test_each_digest_follows_its_tensor():
    first, other = capture(), capture(make_output([5, 6, 8, 9, 1], seed=1))
    for name in ("token_ids", "prompt_attention_mask", "prompt_embeds"):
        assert getattr(first, name).sha256 != getattr(other, name).sha256


NAN = OUTPUT.states.clone()
NAN[0, 0, 511, 7] = float("nan")
TWO = make_output([5, 1], [6, 1])
ZEROED = OUTPUT.states * OUTPUT.mask[:, None, :, None]
FULL = make_output([*range(5, 516), 1])  # 512 tokens, so without padding


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(states=NAN), "nonfinite"),
        (dict(states=ZEROED), "zeroed"),
        (FULL._replace(states=0 * FULL.states)._asdict(), "zeroed"),
        (dict(states=OUTPUT.states.float()), "prompt_embeds"),
        (dict(states=OUTPUT.states[:, 0]), "one layout axis per dimension"),
        (dict(states=OUTPUT.states[:, :, :511]), "prompt_embeds"),
        (dict(states=TWO.states), "prompt_embeds"),
        (dict(mask=OUTPUT.mask.bool()), "prompt_attention_mask"),
        (dict(mask=TWO.mask), "prompt_attention_mask"),
        (dict(token_ids=OUTPUT.token_ids.int()), "token_ids"),
        (dict(token_ids=TWO.token_ids), "token_ids"),
        (
            dict(mask=make_output([5, 6, 1]).mask),
            "does not end",
        ),  # shorter and longer: another call
        (dict(mask=make_output([5, 6, 7, 8, 1]).mask), "does not end"),
        (dict(mask=2 * OUTPUT.mask), "does not end"),
        (dict(token_ids=make_output([5, 6, 7, 1, 9]).token_ids), "does not end"),
        (
            dict(token_ids=0 * OUTPUT.token_ids, mask=0 * OUTPUT.mask),
            "does not end",
        ),  # no end token
    ],
)
def test_wrong_output_is_refused(change, message):
    capture()
    with pytest.raises(ValueError, match=message):
        capture(OUTPUT._replace(**change))


@pytest.mark.parametrize(
    "prompts, message",
    [
        ("a", "list of prompts"),
        ([], r"token_ids shaped \[batch"),
        ([None], "list of prompts"),
        (["a", "b"], r"token_ids shaped \[batch"),
    ],
)
def test_prompts_must_fit_the_batch(prompts, message):
    with pytest.raises(ValueError, match=message):
        capture(prompts=prompts)


@pytest.mark.parametrize("name", ["schema", *(field.name for field in fields(TextRecord))])
def test_dropped_field_is_refused(name):
    record = capture()
    assert TextRecord.from_json(reseal(record, lambda data: None)) == record
    with pytest.raises(ValueError, match=name):
        TextRecord.from_json(reseal(record, lambda data: data.pop(name)))


VERSIONS = [field.name for field in fields(TextRecord) if field.name.endswith("_version")]


@pytest.mark.parametrize(
    "name, value",
    [(name, value) for name in ("revision", *VERSIONS) for value in ("", " ", None)]
    + [("negative", 0), ("negative", None), ("checkpoint_sha256", "abc"), ("schema", "v0")],
)
def test_empty_or_wrong_field_is_refused(name, value):
    with pytest.raises(ValueError):
        TextRecord.from_json(reseal(capture(), lambda data: data.update({name: value})))


def test_exchanged_tensor_records_are_refused():
    def exchange(data):
        data["token_ids"], data["prompt_attention_mask"] = (
            data["prompt_attention_mask"],
            data["token_ids"],
        )

    with pytest.raises(ValueError, match="token_ids"):
        TextRecord.from_json(reseal(capture(), exchange))


def test_edited_json_is_refused():
    text = capture().to_json()
    with pytest.raises(ValueError, match="digest"):
        TextRecord.from_json(text.replace("w2 w3 w4", "w2 w3 w5"))


def test_record_matches_trace(trace):
    check_text_record(capture(), trace)
    check_text_record(TextRecord.from_json(capture().to_json()), trace)


def test_record_of_another_call_does_not_match(trace):
    states, mask = make_output([5, 6, 7, 1], seed=1).states, make_output([5, 6, 1])
    for record, message in (
        (capture(negative=True), "negative"),
        (capture(OUTPUT._replace(states=states)), "prompt_embeds"),
        (capture(mask._replace(states=OUTPUT.states)), "prompt_attention_mask"),
        (replace(capture(), checkpoint_sha256="e" * 64), "checkpoint"),
        (replace(capture(), revision="other"), "revision"),
    ):
        with pytest.raises(ValueError, match=message):
            check_text_record(record, trace)
