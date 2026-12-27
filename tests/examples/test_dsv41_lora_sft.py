# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU guards for the DSv4.1 LoRA SFT example: rendering, loss mask alignment, NLL."""

import pytest
import torch

from examples.post_training.dsv41_lora_sft import (
    build_samples,
    check_batch_plan,
    keep_samples,
    make_synthetic_rows,
    masked_nll,
    plain_render,
    target_mask,
)


class _Encoding:
    def __init__(self, ids, offsets):
        self.ids = ids
        self.offsets = offsets


class _CharTokenizer:
    """One token per character; the offsets are the character spans."""

    def encode(self, text):
        return _Encoding([ord(c) % 251 for c in text], [(i, i + 1) for i in range(len(text))])


def test_plain_render_supports_the_three_row_shapes():
    assert plain_render({"prompt": "a", "response": "b"}) == [("a", "user"), ("b", "assistant")]
    assert plain_render({"text": "abc"}) == [("abc", "assistant")]
    assert plain_render(
        {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}
    ) == [("a", "user"), ("b", "assistant")]
    with pytest.raises(ValueError):
        plain_render({"unknown": 1})


def test_mask_supervises_only_the_assistant_piece():
    row = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}
    (sample,) = build_samples([row], _CharTokenizer())
    assert sample["ids"].numel() == 4
    assert sample["mask"].tolist() == [False, False, True, True]


def test_bos_is_not_supervised():
    row = {"prompt": "a", "response": "b"}
    (sample,) = build_samples([row], _CharTokenizer(), bos="<s>")
    assert sample["ids"].numel() == 5  # "<s>" + "a" + "b"
    assert sample["mask"].tolist() == [False, False, False, False, True]


def test_target_mask_points_at_the_predictor_of_each_target():
    mask = torch.tensor([False, True, True, False])
    # tokens 1 and 2 are targets -> positions 0 and 1 predict them
    assert target_mask(mask).tolist() == [True, True, False, False]
    # the last token predicts nothing, whatever the mask says
    assert not target_mask(torch.tensor([False, True]))[-1]


def test_masked_nll_uses_the_target_token_not_the_source_token():
    logp = torch.log(torch.tensor([0.5, 0.25, 0.125, 0.0625]))
    mask = torch.tensor([False, True, True, False])
    # supervised targets: token 1 (predictor 0) and token 2 (predictor 1)
    expected = -(logp[0] + logp[1])
    assert torch.allclose(masked_nll(logp, mask), expected)


def test_masked_nll_ignores_all_unsupervised_rows():
    logp = torch.tensor([0.0, -1.0, -2.0])
    assert float(masked_nll(logp, torch.zeros(3, dtype=torch.bool))) == 0.0


def test_synthetic_rows_are_deterministic_and_supervisable():
    a = make_synthetic_rows(4, seed=7)
    b = make_synthetic_rows(4, seed=7)
    assert a == b
    assert [plain_render(r)[-1][1] for r in a] == ["assistant"] * 4
    assert all(s["mask"].any() for s in build_samples(a, _CharTokenizer()))


def test_keep_samples_drops_sequences_without_a_target():
    def row(n, mask_positions):
        mask = torch.zeros(n, dtype=torch.bool)
        for i in mask_positions:
            mask[i] = True
        return {"ids": torch.zeros(n, dtype=torch.long), "mask": mask}

    samples = [
        row(1, [0]),  # one token: no target at all
        row(2, [1]),  # supervised next-token target -> kept
        row(5, []),  # prompt-only: the mask is all False -> dropped
        row(9, [8]),  # over max_len -> dropped
    ]
    assert [int(s["ids"].numel()) for s in keep_samples(samples, 8)] == [2]


def test_check_batch_plan_rejects_configurations_that_do_not_train():
    assert check_batch_plan(64, 16, 8) == 4
    assert check_batch_plan(17, 16, 8) == 1  # the remainder row is simply never sampled
    for n in (8, 0):  # fewer usable samples than one global batch
        with pytest.raises(SystemExit):
            check_batch_plan(n, 16, 8)
    for gb in (17, 4, 0, -8):  # not a positive multiple of world_size
        with pytest.raises(SystemExit):
            check_batch_plan(64, gb, 8)
