# SPDX-License-Identifier: Apache-2.0
"""Sampling logits + lse in one pass, then the sampled logprob: the bits of the fused tc head."""

import pytest
import torch

from rl_engine.models.inkling2 import lm_head_logprob as head

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not head.split_head_supported(torch.device("cuda")),
    reason="needs SM100 and the Triton release whose sum order the kernel repeats",
)
V, R, H = head.PADDED_VOCAB_SIZE, head.VALID_VOCAB_SIZE, 2304


@pytest.fixture(scope="module")
def weight():
    gen = torch.Generator(device="cuda").manual_seed(1)
    return (torch.randn(V, H, device="cuda", generator=gen) * 0.03).bfloat16()


def _rows(tokens, scale, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    hidden = (torch.randn(tokens, H, device="cuda", generator=gen) * scale).bfloat16()
    return hidden, torch.randint(0, R, (tokens,), device="cuda", generator=gen)


# scale 0.3: near-uniform rows, 3: moderate, 20: logits at the softcap
@pytest.mark.parametrize("scale", [0.3, 3.0, 20.0])
@pytest.mark.parametrize("tokens", [1, 17, 64, 200, 600])
def test_split_head_gives_the_fused_head_bits(weight, tokens, scale):
    hidden, targets = _rows(tokens, scale, seed=tokens)
    targets[0] = R - 1
    if tokens > 2:
        targets[1] = 0
        targets[2] = -100
        targets[3] = targets[4]
    logp, lse = head.lm_head_logprob_tc(hidden, weight, targets, return_lse=True)
    logits, got_lse = head.lm_head_logits_lse_tc(hidden, weight)
    assert torch.equal(got_lse, lse)
    got = head.lm_head_logprob_from_lse_tc(hidden, weight, targets, got_lse)
    assert torch.equal(got, logp)
    from rl_engine.models.inkling2.dense_linear import fast_linear

    raw = fast_linear(hidden, weight[:R], torch.float32)
    assert logits.shape == (tokens, V)
    assert torch.equal(logits[:, :R], head.LOGIT_SOFTCAP * torch.tanh(raw / head.LOGIT_SOFTCAP))
    assert torch.isneginf(logits[:, R:]).all()


def test_split_head_over_many_rows(weight):
    """A sum in another order differs in about one row in a hundred: check thousands."""
    for seed in range(8):
        hidden, targets = _rows(512, 3.0, seed=100 + seed)
        logp, lse = head.lm_head_logprob_tc(hidden, weight, targets, return_lse=True)
        _, got_lse = head.lm_head_logits_lse_tc(hidden, weight)
        assert torch.equal(got_lse, lse)
        assert torch.equal(head.lm_head_logprob_from_lse_tc(hidden, weight, targets, got_lse), logp)


def test_split_head_in_a_cuda_graph(weight):
    hidden, _ = _rows(64, 3.0, seed=7)
    new, targets = _rows(64, 3.0, seed=8)
    want, lse = head.lm_head_logprob_tc(new, weight, targets, return_lse=True)
    head.lm_head_logits_lse_tc(hidden, weight)  # compile outside the capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, got_lse = head.lm_head_logits_lse_tc(hidden, weight)
    hidden.copy_(new)
    graph.replay()
    assert torch.equal(got_lse, lse)
    # fewer live rows than the captured batch
    got = head.lm_head_logprob_from_lse_tc(hidden[:9], weight, targets[:9], got_lse[:9])
    assert torch.equal(got, want[:9])
