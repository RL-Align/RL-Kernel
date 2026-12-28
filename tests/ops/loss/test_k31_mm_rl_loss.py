# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""GPU acceptance for the K3.1 multimodal RL masked clipped-PG loss kernel (RFC #924 item 60).

Every bitwise claim is checked with ``torch.equal`` against the torch golden in
``rl_engine.ops.loss.k31_mm_rl_loss`` (identical fixed FP32 operation order); the gradient is also
cross-checked against ``torch.autograd`` of the textbook PPO expression.
"""

import pytest
import torch

pytestmark = [pytest.mark.ws1, pytest.mark.cuda_only]

if not torch.cuda.is_available() or torch.version.hip is not None:
    pytest.skip("the K3.1 multimodal RL loss kernel needs a CUDA device", allow_module_level=True)

from rl_engine.ops.loss import k31_mm_rl_loss as L  # noqa: E402

DEV = "cuda"


def _case(lens, seed=0, p_active=0.3, spread=0.3):
    g = torch.Generator().manual_seed(seed)
    t = sum(lens)
    cu = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32)
    old = torch.randn(t, generator=g) * 0.5 - 2.0
    logp = old + torch.randn(t, generator=g) * spread
    labels = torch.where(
        torch.rand(t, generator=g) < p_active,
        torch.randint(0, 1000, (t,), generator=g),
        torch.full((t,), -100),
    ).to(torch.int32)
    adv = torch.randn(len(lens), generator=g)
    return [x.to(DEV) for x in (logp, old, labels, cu, adv)]


def _eq(a, b):
    return a.shape == b.shape and torch.equal(a.view(torch.int32), b.view(torch.int32))


@pytest.mark.parametrize(
    "lens,seed,spread",
    [
        ((7,), 0, 0.3),
        ((300, 13, 1, 800), 1, 0.3),
        ((2048, 5, 64, 33, 1, 17, 250, 700), 2, 0.6),  # wide ratios: the clip binds
        ((100, 100), 3, 2.0),
        ((1, 1, 1), 4, 0.1),
    ],
)
def test_kernel_bitwise_equals_golden(lens, seed, spread):
    logp, old, lab, cu, adv = _case(lens, seed, spread=spread)
    k = L.k31_mm_rl_grpo_loss(logp, old, lab, cu, adv)
    r = L.k31_mm_rl_grpo_loss_reference(logp, old, lab, cu, adv)
    assert _eq(k.loss, r.loss) and _eq(k.dlogp, r.dlogp) and _eq(k.stats, r.stats)


@pytest.mark.parametrize(
    "lens",
    [
        (1023, 1024, 1025),  # chunk boundaries
        (262145, 3),  # 257 chunks: the second-level fold wraps over 256 threads
        (1_100_000,),  # a single long sequence of 1M+ rows
        (1, 2, 1, 5000, 1),  # tiny and mid sequences mixed
    ],
)
def test_chunk_tree_fold_bitwise_equals_golden_on_long_and_boundary_sequences(lens):
    logp, old, lab, cu, adv = _case(lens, 11, p_active=0.5)
    k = L.k31_mm_rl_grpo_loss(logp, old, lab, cu, adv)
    r = L.k31_mm_rl_grpo_loss_reference(logp, old, lab, cu, adv)
    assert _eq(k.loss, r.loss) and _eq(k.dlogp, r.dlogp) and _eq(k.stats, r.stats)


def test_sequence_partial_depends_only_on_its_rows():
    """Masked neighbours of any length / position, a changed batch size: the loss bytes of the
    unmasked sequence do not move (its partial depends on its own rows and chunk layout only)."""
    base = _case((4000,), 12, p_active=0.4)
    ref = L.k31_mm_rl_grpo_loss(*base)
    logp, old, lab, cu, adv = base
    for pre, post in ((0, 5), (3000, 0), (17, 2049), (1024, 1024)):
        g = torch.Generator().manual_seed(pre + post)
        n = pre + post
        pad_l = torch.randn(n, generator=g).to(DEV)
        lg = torch.cat([pad_l[:pre], logp, pad_l[pre:]])
        od = torch.cat([pad_l[:pre] * 0.5, old, pad_l[pre:] * 0.5])
        lb = torch.cat([torch.full((pre,), -100), lab.cpu(), torch.full((post,), -100)])
        lb = lb.to(torch.int32).to(DEV)
        cu2 = torch.tensor([0, pre, pre + 4000, n + 4000], dtype=torch.int32, device=DEV)
        ad = torch.cat([torch.tensor([0.7], device=DEV), adv, torch.tensor([-0.3], device=DEV)])
        out = L.k31_mm_rl_grpo_loss(lg, od, lb, cu2, ad)
        assert _eq(out.loss, ref.loss)
        assert _eq(out.dlogp[pre : pre + 4000], ref.dlogp)


def test_run_to_run_and_other_stream_state():
    args = _case((70000, 9, 3000), 13)
    first = L.k31_mm_rl_grpo_loss(*args)
    torch.cuda.synchronize()
    junk = torch.empty(1 << 26, device=DEV)  # different allocator / occupancy state
    junk.normal_()
    for _ in range(3):
        again = L.k31_mm_rl_grpo_loss(*args)
        assert _eq(again.loss, first.loss) and _eq(again.dlogp, first.dlogp)
        assert _eq(again.stats, first.stats)


def test_clip_branch_binds_and_gradient_matches_autograd():
    logp, old, lab, cu, adv = _case((400, 400, 12), 5, p_active=0.6, spread=0.8)
    k = L.k31_mm_rl_grpo_loss(logp, old, lab, cu, adv)
    assert k.stats[1] > 0, "the fixture must exercise a binding clip"
    lp = logp.clone().requires_grad_(True)
    seq = torch.repeat_interleave(torch.arange(3, device=DEV), cu[1:].long() - cu[:-1].long())
    act = lab >= 0
    ratio = torch.exp(lp - old)
    a = adv[seq]
    term = -torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)
    loss = (term * act).sum() / act.sum()
    loss.backward()
    assert torch.allclose(lp.grad, k.dlogp, rtol=1e-5, atol=1e-8)
    assert abs(float(loss) - float(k.loss)) < 1e-5


def test_mask_excludes_prompt_and_soft_rows():
    logp, old, lab, cu, adv = _case((50, 50), 6)
    lab[:25] = -100  # prompt / soft rows
    k = L.k31_mm_rl_grpo_loss(logp, old, lab, cu, adv)
    assert bool((k.dlogp[:25] == 0).all()) and bool((k.dlogp[lab < 0] == 0).all())
    # changing a masked row's logp must not change anything
    logp2 = logp.clone()
    logp2[3] += 5.0
    k2 = L.k31_mm_rl_grpo_loss(logp2, old, lab, cu, adv)
    assert _eq(k.loss, k2.loss) and _eq(k.dlogp, k2.dlogp)


def test_invariance_to_sequence_padding_and_run_to_run():
    logp, old, lab, cu, adv = _case((120, 40, 77), 7)
    a = L.k31_mm_rl_grpo_loss(logp, old, lab, cu, adv)
    b = L.k31_mm_rl_grpo_loss(logp, old, lab, cu, adv)
    assert _eq(a.loss, b.loss) and _eq(a.dlogp, b.dlogp)
    # an extra EMPTY-mask sequence in front or behind adds exact +0.0 terms: same loss bytes
    pad = torch.full((30,), -100, dtype=torch.int32, device=DEV)
    zeros = torch.zeros(30, device=DEV)
    cu2 = torch.cat([cu, cu[-1:] + 30])
    c = L.k31_mm_rl_grpo_loss(
        torch.cat([logp, zeros]), torch.cat([old, zeros]), torch.cat([lab, pad]), cu2,
        torch.cat([adv, adv[:1]]),
    )  # fmt: skip
    assert _eq(a.loss, c.loss)


def test_empty_and_degenerate_inputs():
    logp, old, lab, cu, adv = _case((10, 10), 8)
    lab[:] = -100
    k = L.k31_mm_rl_grpo_loss(logp, old, lab, cu, adv)
    assert bool(torch.isnan(k.loss).all()) or float(k.stats[0]) == 0.0
    with pytest.raises(ValueError):
        L.k31_mm_rl_grpo_loss(logp.double(), old, lab, cu, adv)
    with pytest.raises(ValueError):
        L.k31_mm_rl_grpo_loss(logp, old, lab.long(), cu, adv)
    with pytest.raises(ValueError):
        L.k31_mm_rl_grpo_loss(logp, old, lab, cu[:-1], adv)


def test_group_advantages_contract():
    r = torch.tensor([0.0, 1.0, 0.5, 0.5, 2.0, 2.0, 2.0, 2.0], device=DEV)
    a = L.group_advantages(r, 4)
    assert abs(float(a[:4].sum())) < 1e-6
    assert torch.allclose(a[:4].pow(2).mean(), torch.tensor(1.0, device=DEV), atol=1e-5)
    assert bool((a[4:] == 0).all())  # zero-variance group: std floored, advantage exactly 0
    with pytest.raises(ValueError):
        L.group_advantages(r, 3)


def test_fails_closed_without_symbol(monkeypatch):
    from rl_engine.backends import extension

    class _NoOps:
        pass

    monkeypatch.setattr(extension, "_C", _NoOps())
    logp, old, lab, cu, adv = _case((10,), 9)
    with pytest.raises(RuntimeError, match="rebuild"):
        L.k31_mm_rl_grpo_loss(logp, old, lab, cu, adv)


@pytest.mark.parametrize("bounds", [[-1, 2, 4], [0, 2, 5], [0, 2, 3], [0, 5, 4]])
def test_invalid_chunk_boundaries(bounds):
    args = _case([2, 2])
    args[3] = torch.tensor(bounds, device=DEV, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="cu must"):
        L.k31_mm_rl_grpo_loss(*args)
