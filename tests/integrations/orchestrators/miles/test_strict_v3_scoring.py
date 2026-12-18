# SPDX-License-Identifier: Apache-2.0
"""INK-56 ARITH=v3: Miles scoring through the fused LM head, both layouts (CPU, Miles stubbed)."""

import importlib
import sys
import types
import weakref
from dataclasses import dataclass

import pytest
import torch

MODULE = "rl_engine.integrations.orchestrators.miles.titan_models.inkling2.strict"


def _entropy(logits, group):
    logp = torch.log_softmax(logits.float(), dim=-1)
    return -(logp.exp() * logp).sum(-1)


@pytest.fixture
def strict(monkeypatch):
    class Fp32OutLinear(torch.nn.Module):
        @dataclass(kw_only=True, slots=True)
        class Config:
            in_features: int = 0
            out_features: int = 0

    class Inkling2Model(torch.nn.Module):
        @dataclass(kw_only=True, slots=True)
        class Config:
            pass

    names = {
        "miles": {},
        "miles.backends": {},
        "miles.backends.torchtitan_utils": {},
        "miles.backends.torchtitan_utils.models": {},
        "miles.backends.torchtitan_utils.models.inkling2": {
            "build_model_config": None,
            "dist_muon_layouts": None,
        },
        "miles.backends.torchtitan_utils.models.inkling2.model": {
            "Fp32OutLinear": Fp32OutLinear,
            "Inkling2Model": Inkling2Model,
        },
        "miles.backends.training_utils": {},
        "miles.backends.training_utils.loss": {},
        "miles.backends.training_utils.loss.hub": {},
        "miles.backends.training_utils.loss.hub.math_utils": {
            "compute_entropy_from_logits": _entropy
        },
    }
    for name, attrs in names.items():
        mod = types.ModuleType(name)
        mod.__path__ = []  # type: ignore[attr-defined]
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
    package = MODULE.rsplit(".", 1)[0]
    monkeypatch.delitem(sys.modules, package, raising=False)
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    module = importlib.import_module(MODULE)
    yield module
    module._FUSED_HEAD.clear()
    sys.modules.pop(MODULE, None)
    sys.modules.pop(package, None)


class FakeHead(torch.nn.Module):
    """Row-independent stand-in: logprob = -|row . w_t| - 1; logits = rows @ W.T."""

    def __init__(self, vocab=11, dim=4):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.randn(vocab, dim, generator=torch.Generator().manual_seed(0))
        )
        self.calls = []

    def forward(self, x, targets=None, return_entropy=False):
        self.calls.append((x.shape[0], targets is not None, torch.is_grad_enabled()))
        if targets is None:
            return x.float() @ self.weight.t()
        logp = -(x.float() * self.weight[targets]).sum(-1).abs() - 1
        if return_entropy:
            return logp, (x.float() ** 2).sum(-1).detach()
        return logp


def _setup(strict, dim=4, vocab=11):
    head = FakeHead(vocab, dim)
    strict._FUSED_HEAD.update(head=weakref.ref(head), cap=30.0, dim=dim)
    T = 7
    hidden = torch.randn(1, T, dim, generator=torch.Generator().manual_seed(1), requires_grad=True)
    layout = types.SimpleNamespace(
        row_index=torch.tensor([2, 3, 5, 6]),
        _targets=torch.tensor([0, 0, 4, 9, 0, 1, 3]),
    )
    return head, hidden, layout


def test_scores_only_response_rows_and_scatters(strict):
    head, hidden, layout = _setup(strict)
    logp, entropy = strict._fused_score(
        layout, hidden, with_entropy=False, entropy_requires_grad=False
    )
    assert entropy is None and logp.shape == (7,)
    rows = hidden[0, layout.row_index]
    want = -(rows * head.weight[layout._targets[layout.row_index]]).sum(-1).abs() - 1
    assert torch.equal(logp[layout.row_index], want)
    assert torch.equal(logp[[0, 1, 4]], torch.zeros(3))
    assert head.calls == [(4, True, True)]  # one call, response rows only
    logp.sum().backward()
    assert torch.equal(hidden.grad[0, [0, 1, 4]], torch.zeros(3, 4))
    assert bool(hidden.grad[0, layout.row_index].abs().sum() > 0)


def test_fails_closed(strict):
    head, hidden, layout = _setup(strict)
    with pytest.raises(RuntimeError, match="entropy gradient"):
        strict._fused_score(layout, hidden, with_entropy=True, entropy_requires_grad=True)
    with pytest.raises(RuntimeError, match="hidden rows"):
        strict._fused_score(
            layout,
            torch.zeros(1, 7, 11),
            with_entropy=False,
            entropy_requires_grad=False,
        )
    empty = types.SimpleNamespace(
        row_index=torch.zeros(0, dtype=torch.long), _targets=layout._targets
    )
    with pytest.raises(RuntimeError, match="without response rows"):
        strict._fused_score(empty, hidden, with_entropy=False, entropy_requires_grad=False)
    del head
    with pytest.raises(RuntimeError, match="is gone"):
        strict._fused_head()


def test_head_targets_need_v3(strict):
    cfg = strict.StrictFp32OutLinear.Config(in_features=4, out_features=12, valid_vocab_size=11)
    with pytest.raises(RuntimeError, match="ARITH=v3"):
        strict.StrictFp32OutLinear.forward(
            types.SimpleNamespace(valid_vocab_size=cfg.valid_vocab_size),
            torch.zeros(2, 4),
            targets=torch.zeros(2, dtype=torch.long),
        )


def test_fused_entropy_comes_from_the_scoring_pass(strict):
    head, hidden, layout = _setup(strict)
    plain, _ = strict._fused_score(layout, hidden, with_entropy=False, entropy_requires_grad=False)
    head.calls.clear()
    logp, entropy = strict._fused_score(
        layout, hidden, with_entropy=True, entropy_requires_grad=False
    )
    assert head.calls == [(4, True, True)]  # no extra logits pass
    assert torch.equal(logp, plain) and logp.requires_grad and not entropy.requires_grad
    rows = hidden[0, layout.row_index].detach()
    assert torch.equal(entropy[layout.row_index], (rows**2).sum(-1))
    assert torch.equal(entropy[[0, 1, 4]], torch.zeros(3))


def _packed_processors(strict, hidden, tp=1):
    """Stub logit_processors: Miles' chunk iterator over two samples' response rows."""
    spans = [(1, 3, torch.tensor([4, 9])), (4, 7, torch.tensor([1, 3, 0]))]

    def _iter_response_chunks(logits, **kwargs):
        assert kwargs["include_response_indices"] is False
        for start, end, tokens in spans:
            yield logits[0, start:end], tokens, ()

    return (
        types.SimpleNamespace(
            _iter_response_chunks=_iter_response_chunks,
            get_parallel_state=lambda: types.SimpleNamespace(tp=types.SimpleNamespace(size=tp)),
        ),
        spans,
    )


ARGS = types.SimpleNamespace(
    true_on_policy_mode=False,
    rollout_temperature=1.0,
    use_sampling_support_replay=False,
    loss_type="policy_loss",
)
LAYOUT = dict(unconcat_tokens=[], total_lengths=[], response_lengths=[], max_seq_lens=None)


def test_packed_slices_score_a_microbatch_in_one_head_call(strict):
    head, hidden, _ = _setup(strict)
    processors, spans = _packed_processors(strict, hidden)
    res = strict._fused_packed(
        processors,
        hidden,
        args=ARGS,
        with_entropy=True,
        entropy_requires_grad=False,
        rollout_sampling_mask=None,
        **LAYOUT,
    )
    assert head.calls == [(5, True, True)]  # all samples' rows, one call
    assert [x.shape[0] for x in res["log_probs"]] == [2, 3]
    for logp, entropy, (start, end, tokens) in zip(res["log_probs"], res["entropy"], spans):
        rows = hidden[0, start:end]
        assert torch.equal(logp, -(rows * head.weight[tokens]).sum(-1).abs() - 1)
        assert torch.equal(entropy, (rows.detach() ** 2).sum(-1)) and not entropy.requires_grad
    torch.cat(res["log_probs"]).sum().backward()
    assert torch.equal(hidden.grad[0, [0, 3]], torch.zeros(2, 4))


def test_packed_slices_refuse_unsupported_options(strict):
    head, hidden, _ = _setup(strict)
    kwargs = dict(with_entropy=False, entropy_requires_grad=False, **LAYOUT)
    processors, _ = _packed_processors(strict, hidden)
    with pytest.raises(RuntimeError, match="unsupported scoring option"):
        strict._fused_packed(processors, hidden, args=ARGS, rollout_sampling_mask=[1], **kwargs)
    hot = types.SimpleNamespace(**{**vars(ARGS), "rollout_temperature": 0.7})
    with pytest.raises(RuntimeError, match="temperature"):
        strict._fused_packed(processors, hidden, args=hot, rollout_sampling_mask=None, **kwargs)
    tp2, _ = _packed_processors(strict, hidden, tp=2)
    with pytest.raises(RuntimeError, match="no TP"):
        strict._fused_packed(tp2, hidden, args=ARGS, rollout_sampling_mask=None, **kwargs)
    assert head.calls == []


def test_entropy_grad_request_under_no_grad_is_a_metric(strict):
    """Miles' old-logprob pass (no_grad) leaves entropy_requires_grad at its default True."""
    head, hidden, _ = _setup(strict)
    processors, _ = _packed_processors(strict, hidden)
    with torch.no_grad():
        res = strict._fused_packed(
            processors,
            hidden,
            args=ARGS,
            with_entropy=True,
            entropy_requires_grad=True,
            rollout_sampling_mask=None,
            **LAYOUT,
        )
    assert head.calls == [(5, True, False)] and len(res["entropy"]) == 2
