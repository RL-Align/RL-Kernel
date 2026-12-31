# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU guards for the DSv4.1 LoRA SFT example: rendering, loss mask alignment, NLL."""

import json
import os

import pytest
import torch

from examples.post_training.dsv41_lora_sft import (
    build_samples,
    check_batch_plan,
    keep_samples,
    load_adapter,
    load_rows,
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

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens  # build_samples must not ask for special tokens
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


def test_special_tokens_are_not_inserted_and_non_ascii_masks_align():
    """A tokenizer that would add <s>/</s> must not do so, and non-ASCII offsets still map."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.processors import TemplateProcessing

    tok = Tokenizer(BPE({"你": 0, "好": 1, "答": 2, "<s>": 3, "</s>": 4}, []))
    tok.post_processor = TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 3), ("</s>", 4)]
    )
    # Sanity: this tokenizer does add <s>/</s> unless told otherwise.
    assert tok.encode("你好答").ids == [3, 0, 1, 2, 4]

    row = {
        "messages": [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "答"},
        ]
    }
    (sample,) = build_samples([row], tok)
    assert sample["ids"].tolist() == [0, 1, 2]
    assert sample["mask"].tolist() == [False, False, True]

    # An explicit --bos prefix is prepended as text and stays unsupervised.
    (sample,) = build_samples([row], _CharTokenizer(), bos="<bos>")
    assert sample["ids"].numel() == 8
    assert sample["mask"].tolist() == [False] * 7 + [True]


def test_bpe_token_spanning_the_prompt_response_boundary_stays_supervised():
    """A BPE token that covers the tail of the prompt and the head of the response."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE

    tokenizer = Tokenizer(
        BPE({"h": 0, "i": 1, "o": 2, "k": 3, "hi": 4, "hio": 5}, [("h", "i"), ("hi", "o")])
    )
    assert tokenizer.encode("hiok").offsets == [(0, 3), (3, 4)]  # "hio" straddles offset 2
    row = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}
    (sample,) = build_samples([row], tokenizer)
    # Both tokens overlap the assistant piece ("ok", offsets 2..4): the first one starts
    # in the prompt, so a start-offset test would have silently dropped it.
    assert sample["mask"].tolist() == [True, True]


def test_empty_response_piece_is_not_supervised():
    """An empty assistant message must not supervise a token that merely touches it."""
    from tokenizers import Tokenizer
    from tokenizers.models import BPE

    tokenizer = Tokenizer(
        BPE({"h": 0, "i": 1, "o": 2, "k": 3, "hi": 4, "hio": 5}, [("h", "i"), ("hi", "o")])
    )
    row = {
        "messages": [
            {"role": "user", "content": "khi"},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": "ok"},
        ]
    }
    (sample,) = build_samples([row], tokenizer)
    # "hio" spans offsets (1, 4) and merely touches the empty assistant span (3, 3);
    # only a non-empty intersection counts, so the row has no supervised token.
    assert sample["mask"].tolist() == [False, False, False]


class _FakeAdapter:
    def __init__(self, rank, alpha, in_features=3, out_features=4):
        self.a = torch.zeros(rank, in_features, dtype=torch.bfloat16)
        self.b = torch.zeros(out_features, rank, dtype=torch.bfloat16)
        self.alpha = alpha

    @property
    def rank(self):
        return self.a.shape[0]


def _fake_layers(n_layers=2, rank=2, alpha=4.0):
    from types import SimpleNamespace

    layers = []
    for i in range(n_layers):
        w = SimpleNamespace(lora={"wq_a": _FakeAdapter(rank, alpha)})
        layers.append(SimpleNamespace(index=i, attn=SimpleNamespace(w=w)))
    return SimpleNamespace(layers=layers)


def _write_adapter_dir(path, n_layers=2, rank=2, alpha=4.0, fill=1.0, **cfg_overrides):
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    sd = {}
    for i in range(n_layers):
        sd[f"layers.{i}.attn.wq_a.lora_A.weight"] = torch.full(
            (rank, 3), (i + 1) * fill, dtype=torch.bfloat16
        )
        sd[f"layers.{i}.attn.wq_a.lora_B.weight"] = torch.full(
            (4, rank), fill, dtype=torch.bfloat16
        )
    save_file(sd, os.path.join(path, "adapter_model.safetensors"))
    cfg = {"peft_type": "LORA", "r": rank, "lora_alpha": alpha}
    cfg.update(cfg_overrides)
    with open(os.path.join(path, "adapter_config.json"), "w") as f:
        json.dump(cfg, f)
    return path


def test_load_adapter_checks_the_saved_rank_and_alpha(tmp_path):
    model = _fake_layers(n_layers=2, rank=2, alpha=4.0)
    d = _write_adapter_dir(str(tmp_path / "ok"))
    assert load_adapter(model, d) == 4  # 2 layers x (A, B)
    for i, layer in enumerate(model.layers):
        ad = layer.attn.w.lora["wq_a"]
        assert torch.equal(ad.a, torch.full((2, 3), float(i + 1), dtype=torch.bfloat16))
        assert torch.equal(ad.b, torch.ones(4, 2, dtype=torch.bfloat16))

    # Only the config value differs (tensors stay rank 2), so the r check itself is exercised.
    # The tensors use a distinct fill so a write before validation would be visible below.
    with pytest.raises(ValueError, match="checkpoint r=3"):
        load_adapter(model, _write_adapter_dir(str(tmp_path / "r"), r=3, fill=-7.0))
    with pytest.raises(ValueError, match="alpha=8.0"):
        load_adapter(model, _write_adapter_dir(str(tmp_path / "a"), lora_alpha=8.0, fill=-7.0))
    # A rejected checkpoint must not have touched the weights restored above.
    for i, layer in enumerate(model.layers):
        ad = layer.attn.w.lora["wq_a"]
        assert torch.equal(ad.a, torch.full((2, 3), float(i + 1), dtype=torch.bfloat16))
        assert torch.equal(ad.b, torch.ones(4, 2, dtype=torch.bfloat16))


def test_load_adapter_validates_keys_and_shapes_before_copying(tmp_path):
    from safetensors.torch import save_file

    def write(path, sd):
        os.makedirs(path, exist_ok=True)
        save_file(sd, os.path.join(path, "adapter_model.safetensors"))
        with open(os.path.join(path, "adapter_config.json"), "w") as f:
            json.dump({"peft_type": "LORA", "r": 2, "lora_alpha": 4.0}, f)
        return path

    def base_sd():
        sd = {}
        for i in range(2):
            sd[f"layers.{i}.attn.wq_a.lora_A.weight"] = torch.ones(2, 3, dtype=torch.bfloat16)
            sd[f"layers.{i}.attn.wq_a.lora_B.weight"] = torch.ones(4, 2, dtype=torch.bfloat16)
        return sd

    model = _fake_layers(n_layers=2, rank=2, alpha=4.0)

    sd = base_sd()
    del sd["layers.1.attn.wq_a.lora_B.weight"]
    with pytest.raises(ValueError, match="keys do not match"):
        load_adapter(model, write(str(tmp_path / "missing"), sd))

    sd = base_sd()
    sd["layers.9.attn.wq_a.lora_B.weight"] = torch.zeros(4, 2, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="keys do not match"):
        load_adapter(model, write(str(tmp_path / "extra"), sd))

    # Wrong shape on the second layer: nothing may be copied, not even layer 0.
    sd = base_sd()
    sd["layers.1.attn.wq_a.lora_B.weight"] = torch.ones(4, 3, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="shapes do not match"):
        load_adapter(model, write(str(tmp_path / "shape"), sd))
    for layer in model.layers:
        assert float(layer.attn.w.lora["wq_a"].a.abs().sum()) == 0.0
        assert float(layer.attn.w.lora["wq_a"].b.abs().sum()) == 0.0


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
        row(2, [0]),  # only token 0 masked: no predictor can target it
        row(2, [1]),  # supervised next-token target -> kept
        row(5, []),  # prompt-only: the mask is all False -> dropped
        row(8, [7]),  # exactly max_len -> kept
        row(9, [8]),  # over max_len -> dropped
    ]
    assert [int(s["ids"].numel()) for s in keep_samples(samples, 8)] == [2, 8]


def test_load_rows_requires_data_or_synthetic():
    from types import SimpleNamespace

    with pytest.raises(SystemExit, match="--data"):
        load_rows(SimpleNamespace(synthetic=0, data=None, seed=1))
    assert load_rows(SimpleNamespace(synthetic=3, data=None, seed=7)) == make_synthetic_rows(3, 7)


def test_check_batch_plan_rejects_configurations_that_do_not_train():
    assert check_batch_plan(64, 16, 8) == 4
    assert check_batch_plan(17, 16, 8) == 1  # the remainder row is simply never sampled
    for n in (8, 0):  # fewer usable samples than one global batch
        with pytest.raises(SystemExit):
            check_batch_plan(n, 16, 8)
    for gb in (17, 4, 0, -8):  # not a positive multiple of world_size
        with pytest.raises(SystemExit):
            check_batch_plan(64, gb, 8)
