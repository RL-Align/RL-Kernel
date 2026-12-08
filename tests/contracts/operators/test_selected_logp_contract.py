# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests: Kimi-K3.1 selected-token logp contract and golden (RFC #924 item 26)."""

from __future__ import annotations

import copy
import dataclasses

import pytest
import torch

from rl_engine.contracts.operators.selected_logp import (
    LogpSource,
    SelectedLogpContractError,
    check_strict_comparison,
    k31_pinned_config,
    kimi_k31_selected_logp_contract,
    miles_train_logp_source,
    selected_logp_record,
)
from rl_engine.reference.logprob import k31_selected_logp as golden

# Fields of moonshotai/Kimi-K3.1-Pro@80aff651 config.json that item 26 reads.
K31_CONFIG = k31_pinned_config()


def _cfg(**text_overrides):
    cfg = copy.deepcopy(K31_CONFIG)
    cfg["text_config"].update(text_overrides)
    return cfg


def test_contract_from_pinned_config():
    c = kimi_k31_selected_logp_contract(K31_CONFIG)
    assert (c.vocab_size, c.hidden_size) == (163840, 7168)
    assert c.lm_head_key == "language_model.lm_head.weight"
    assert (c.split_width, c.tiles_per_split) == (2560, 40)
    assert c.supported_tp_sizes == (1, 2, 4, 8, 16, 32, 64)
    assert c.splits_per_rank(8) == 8
    assert c.shard_bounds(8, 3) == (61440, 81920)
    assert (c.ignore_index, c.pad_token_id) == (-100, 163839)
    d = c.to_dict()
    assert d["profile"] == "k31-selected-logp-v1" and d["logits_dtype"] == "fp32"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c.update(tie_word_embeddings=True),
        lambda c: c["text_config"].update(tie_word_embeddings=True),
        lambda c: c["text_config"].update(logit_scale=2.0),
        lambda c: c["text_config"].update(logit_scale=True),
        lambda c: c.update(final_logit_softcapping=30.0),
        lambda c: c["text_config"].update(dtype="float16"),
        lambda c: c["text_config"].update(vocab_size=163872),
        lambda c: c["text_config"].update(hidden_size=7170),
        lambda c: c["text_config"].update(hidden_size=True),
        lambda c: c["text_config"].pop("vocab_size"),
        lambda c: c.update(ignore_index=5),
        lambda c: c["text_config"].update(pad_token_id=163840),
    ],
)
def test_contract_fails_closed(mutate):
    cfg = copy.deepcopy(K31_CONFIG)
    mutate(cfg)
    with pytest.raises(SelectedLogpContractError):
        kimi_k31_selected_logp_contract(cfg)


def test_logit_scale_one_is_accepted():
    kimi_k31_selected_logp_contract(_cfg(logit_scale=1.0))


@pytest.mark.parametrize("tp", [3, 5, 128])
def test_unsupported_tp_rejected(tp):
    c = kimi_k31_selected_logp_contract(K31_CONFIG)
    with pytest.raises(SelectedLogpContractError):
        c.splits_per_rank(tp)
    with pytest.raises(SelectedLogpContractError):
        c.shard_bounds(tp, 0)


def test_shard_rank_out_of_range():
    c = kimi_k31_selected_logp_contract(K31_CONFIG)
    for rank in (-1, 4, True):
        with pytest.raises(SelectedLogpContractError):
            c.shard_bounds(4, rank)


# ---------------------------------------------------------------- provenance


def _records(train_source=LogpSource.INDEPENDENT_RECOMPUTE, **train_kw):
    ids = torch.tensor([5, 7, 163839])
    logp = torch.tensor([-1.0, -2.0, -0.5])
    rollout = selected_logp_record(
        logp, ids, role="rollout", source="independent_recompute", policy_version=3
    )
    train_ids = train_kw.pop("ids", ids)
    train = selected_logp_record(
        logp, train_ids, role="train", source=train_source, policy_version=3, **train_kw
    )
    return train, rollout


def test_independent_recompute_passes():
    check_strict_comparison(*_records())


def test_reused_rollout_logp_is_refused():
    train, rollout = _records(LogpSource.ROLLOUT_REUSED)
    with pytest.raises(SelectedLogpContractError, match="reused"):
        check_strict_comparison(train, rollout)


@pytest.mark.parametrize(
    "change",
    [
        {"profile": "cuda-det-gemm-linear-logp-sm90-contract-v2"},
        {"policy_version": 4},
        {"token_ids_sha256": "0" * 64},
        {"num_tokens": 4},
    ],
)
def test_comparison_fails_closed(change):
    train, rollout = _records()
    train = dataclasses.replace(train, **change)  # built outside the raises block on purpose
    assert all(getattr(train, k) == v for k, v in change.items())
    with pytest.raises(SelectedLogpContractError):
        check_strict_comparison(train, rollout)


def test_roles_are_checked():
    train, rollout = _records()
    with pytest.raises(SelectedLogpContractError):
        check_strict_comparison(rollout, train)
    with pytest.raises(SelectedLogpContractError, match="computed by the rollout"):
        dataclasses.replace(rollout, source=LogpSource.ROLLOUT_REUSED)
    with pytest.raises(SelectedLogpContractError):
        dataclasses.replace(rollout, role="reference")


def test_record_shape_mismatch():
    with pytest.raises(SelectedLogpContractError):
        selected_logp_record(
            torch.zeros(3),
            torch.zeros(4, dtype=torch.long),
            role="train",
            source="independent_recompute",
            policy_version=0,
        )


def test_miles_source():
    assert miles_train_logp_source({"use_rollout_logprobs": True}) is LogpSource.ROLLOUT_REUSED
    assert (
        miles_train_logp_source({"use_rollout_logprobs": False}) is LogpSource.INDEPENDENT_RECOMPUTE
    )
    for bad in ({}, {"use_rollout_logprobs": 1}, {"use_rollout_logprobs": None}):
        with pytest.raises(SelectedLogpContractError):
            miles_train_logp_source(bad)


# ---------------------------------------------------------------- golden (CPU)

V_SMALL = 64 * 64 * 2  # 64 splits of two 64-column tiles


def _inputs(n=9, v=V_SMALL, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, v, generator=g) * 3
    t = torch.randint(0, v, (n,), generator=g)
    return z, t


@pytest.mark.parametrize("temperature", [None, 0.7])
def test_golden_is_tp_invariant(temperature):
    z, t = _inputs()
    temp = None if temperature is None else torch.tensor(temperature)
    ref = golden.selected_logp(z, t, temperature=temp, tp_size=1)
    for tp in (2, 4, 8, 64):
        got = golden.selected_logp(z, t, temperature=temp, tp_size=tp)
        assert torch.equal(got[0], ref[0]) and torch.equal(got[1], ref[1])


@pytest.mark.parametrize("temperature", [None, 0.7])
def test_golden_accuracy(temperature):
    z, t = _inputs()
    zs = z.double() if temperature is None else z.double() * (1.0 / temperature)
    logp, lse = golden.selected_logp(
        z, t, temperature=None if temperature is None else torch.tensor(temperature)
    )
    ref_lse = torch.logsumexp(zs, -1)
    ref = zs.gather(1, t[:, None]).squeeze(1) - ref_lse
    assert (logp.double() - ref).abs().max() < 1e-5
    assert (lse.double() - ref_lse).abs().max() < 1e-5
    assert (logp <= 0).all()


def test_golden_backward_matches_autograd():
    z, t = _inputs()
    g = torch.randn(z.shape[0], dtype=torch.float32)
    logp, lse = golden.selected_logp(z, t)
    dz = golden.backward_dz(z, t, lse, g)
    z64 = z.double().requires_grad_(True)
    ref = torch.log_softmax(z64, -1).gather(1, t[:, None]).squeeze(1)
    (ref * g.double()).sum().backward()
    assert dz.dtype == torch.bfloat16
    assert (dz.double() - z64.grad).abs().max() <= 2.0**-8 * g.abs().max()


def test_golden_backward_shards_concatenate():
    z, t = _inputs()
    g = torch.randn(z.shape[0], dtype=torch.float32)
    _, lse = golden.selected_logp(z, t)
    full = golden.backward_dz(z, t, lse, g)
    w = z.shape[1] // 4
    parts = [
        golden.backward_dz(z[:, r * w : (r + 1) * w], t, lse, g, vocab_start=r * w)
        for r in range(4)
    ]
    assert torch.equal(torch.cat(parts, 1), full)


def test_golden_rejects_partial_tiles():
    z, t = _inputs(v=V_SMALL + 64)
    with pytest.raises(ValueError):
        golden.split_partials(z, t, n_split=64)
