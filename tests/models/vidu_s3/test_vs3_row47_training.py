# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 47: the training comparison on tiny random fixtures (CPU, golden kernels)."""

from __future__ import annotations

import pytest
import torch

from benchmarks.vidu_s3 import row47_quant_training as T
from rl_engine.models.vidu_s3 import streaming as S
from rl_engine.models.vidu_s3.kv_cache import BlockCausalKVCache, layout_for
from rl_engine.models.vidu_s3.lora import LoRASpec, init_adapter
from rl_engine.models.vidu_s3.replay_provider import ReplayProvider

VARIANTS = ("avatar-mini", "editing-mini", "avatar-pro", "editing-pro")
CHUNKS = 3


def lora(x, w, a, b, s):
    low = (x.float() @ a.float().t()) @ b.float().t()
    return (x.float() @ w.float().t() + s * low).to(x.dtype)


def make_inputs(cfg, seed=5):
    if cfg.is_avatar:
        return S.random_inputs(cfg, chunks=CHUNKS, seed=seed, with_references=False)
    return S.random_editing_inputs(cfg, chunks=CHUNKS + 1, seed=seed)


def write_rollout(root, fx, name, seed, ranks=2):
    """What the rollout part leaves behind, made by our own streaming rollout."""
    inputs = make_inputs(fx.cfg)
    inputs.seed = seed
    ro = S.rollout(fx, inputs)
    h, w = inputs.grid
    where = root / "private" / f"{name}-s{seed}"
    where.mkdir(parents=True)

    def image(x):  # [tokens, C] to [1, C, F, h, w]
        return x.reshape(-1, h, w, x.shape[-1]).permute(3, 0, 1, 2)[None]

    latents = {f"{arm}.free": [image(x) for x in ro.latents] for arm in ("bf16", "strict", "quant")}
    torch.save(latents, where / "latents.pt")
    for r in range(ranks):
        split = [t.committed_latent.chunk(ranks)[r] for t in ro.trace]
        whole = [t.committed_latent for t in ro.trace]
        torch.save({"bf16": split, "strict": whole, "quant": split}, where / f"commits-rank{r}.pt")
    if fx.cfg.is_avatar:
        cond = {"head": inputs.head, "audio": list(inputs.audio), "prompts": list(inputs.prompts)}
    else:
        cond = {"source": list(inputs.source), "references": list(inputs.references.latents)}
        cond |= {"reference_grids": list(inputs.references.grids), "caption": inputs.caption}
    torch.save(cond | {"grid": inputs.grid}, where / "conditions.pt")
    return ro


def make_provider(fx, seed=3, b_zero=True):
    spec = LoRASpec(rank=4, alpha=8.0, kinds=("qkv", "proj", "mlp_fc1", "mlp_fc2"))
    ad = init_adapter(fx.cfg, fx.layer_ids, spec, seed=seed, b_zero=b_zero)
    return ReplayProvider(fx, None, component=fx.cfg.variant, adapter=ad, linear_fn=lora)


@pytest.mark.parametrize("variant", VARIANTS)
def test_commit_rule_matches_the_cache(variant):
    cfg = S.tiny_config(variant)
    cache = BlockCausalKVCache(cfg.numerics, 1, layout_for(variant))
    n = cfg.numerics
    for chunk in range(6):
        mine = T.commit_step(chunk, not cfg.is_avatar, n.sink_frames, n.chunk_frames)
        assert mine == cache.commit_step(chunk)


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_session_read_back_replays_the_rollout(tmp_path, variant):
    fx = S.random_fixture(S.tiny_config(variant), seed=1)
    ro = write_rollout(tmp_path, fx, "a", 5)
    for arm in ("bf16", "strict"):  # rank slices, and whole latents on every rank
        session = T.load_session(tmp_path, fx.cfg, "a", 5, arm, "cpu")
        for mine, want in zip(session.trace, ro.trace, strict=True):
            assert mine.commit_step == want.commit_step
            assert torch.equal(mine.committed_latent, want.committed_latent)
        assert T.engine_distance(make_provider(fx), session, 2) == 0.0
        assert T.engine_distance(make_provider(fx), T.shifted(session), 2) > 0.0


@pytest.mark.parametrize("variant", VARIANTS)
def test_gradients_depend_on_the_chunks_only_through_the_session(tmp_path, variant):
    fx = S.random_fixture(S.tiny_config(variant), seed=1)
    write_rollout(tmp_path, fx, "a", 5)
    write_rollout(tmp_path, fx, "a", 6)
    one, same, other = (
        T.load_session(tmp_path, fx.cfg, "a", 5, arm, "cpu") for arm in ("bf16", "quant", "seed")
    )
    student, teacher = make_provider(fx), make_provider(fx, 77, b_zero=False)
    chunks = (1, 3)
    for loss in T.LOSSES:

        def grads(session, loss=loss):
            targets = T.teacher_targets(teacher, session, "a", chunks)
            return T.chunk_gradients(student, session, "a", chunks, loss, targets)

        (v1, g1), (v2, g2), (_, g3) = grads(one), grads(same), grads(other)
        assert v1 == v2 and T._same(g1, g2)
        assert set(g1) == set(chunks) and all(v > 0 for v in v1.values())
        x, r = T._nonzero(g3[3], g1[3])
        assert r and all(n.endswith(".B") for n in r)  # A gets none while B is zero
        assert T.cosine_and_ratio(x, r)["cosine"] < 0.9999
        assert all(p.grad is None for p in student.parameters())


def test_the_other_seed_cycles_through_the_seeds_of_its_case(tmp_path):
    for d in ("a-s42", "a-s43", "a-s44", "a-384-s42", "b-s42"):
        (tmp_path / "private" / d).mkdir(parents=True)
    assert [T.other_seed(tmp_path, "a", s) for s in (42, 43, 44)] == [43, 44, 42]
    for name, seed in (("b", 42), ("a", 45)):
        with pytest.raises(ValueError, match="no rollout"):
            T.other_seed(tmp_path, name, seed)


def test_rank_slices_are_checked():
    whole = torch.arange(12.0).reshape(6, 2)
    assert torch.equal(T.merge_ranks(list(whole.chunk(3)), 6), whole)
    assert torch.equal(T.merge_ranks([whole, whole.clone()], 6), whole)
    with pytest.raises(ValueError, match="different whole"):
        T.merge_ranks([whole, whole + 1], 6)
    with pytest.raises(ValueError, match="expected 6"):
        T.merge_ranks(list(whole.chunk(3))[:2], 6)


def test_training_noise_is_shared_by_name_and_differs_by_place():
    a = T.training_noise("a/42", 1, 2, (4, 3))
    assert torch.equal(a, T.training_noise("a/42", 1, 2, (4, 3)))
    for other in (("a/43", 1, 2), ("a/42", 2, 2), ("a/42", 1, 1)):
        assert not torch.equal(a, T.training_noise(*other, (4, 3)))


def test_cosine_and_ratio():
    ref = {"x": torch.tensor([3.0, 0.0]), "y": torch.tensor([4.0])}
    twice = {k: 2 * v for k, v in ref.items()}
    got = T.cosine_and_ratio(twice, ref)
    assert got == pytest.approx({"cosine": 1.0, "norm_ratio": 2.0, "rel_l2": 1.0})
    turned = {"x": torch.tensor([0.0, 3.0]), "y": torch.tensor([0.0])}
    assert T.cosine_and_ratio(turned, ref)["cosine"] == 0.0
    with pytest.raises(ValueError, match="tensor sets differ"):
        T.cosine_and_ratio({"x": ref["x"]}, ref)


def test_update_product_equals_the_explicit_weights():
    g = torch.Generator().manual_seed(0)

    def adapter():
        return {
            f"{k}.{n}": torch.randn(s, generator=g)
            for k in ("p", "q")
            for n, s in (("A", (2, 5)), ("B", (4, 2)))
        }

    x, y = adapter(), adapter()

    def full(a):
        return {k: a[f"{k}.B"] @ a[f"{k}.A"] for k in ("p", "q")}

    want = T.cosine_and_ratio(full(x), full(y))
    assert T.update_product(x, y) == pytest.approx(want, rel=1e-5)


def test_mean_gradient():
    a, b = {"x": torch.ones(2)}, {"x": torch.full((2,), 3.0)}
    assert torch.equal(T.mean_gradient({1: a, 2: b})["x"], torch.full((2,), 2.0))
    assert torch.equal(a["x"], torch.ones(2))


def test_pooled_gradients_average_before_they_compare():
    e = [{"x": torch.tensor([1.0, 0.0])}, {"x": torch.tensor([0.0, 1.0])}]
    sums = {("flow", "a", 1): [e[0], e[1], 1], ("flow", "b", 1): [e[1], e[0], 1]}
    by_case = T.pooled(sums, lambda loss, name, seed: f"{loss}/{name}")
    assert [by_case[k]["cosine"] for k in ("flow/a", "flow/b")] == [0.0, 0.0]
    whole = T.pooled(sums, lambda loss, name, seed: loss)["flow"]
    assert whole["cosine"] == pytest.approx(1.0) and whole["norm_ratio"] == pytest.approx(1.0)
