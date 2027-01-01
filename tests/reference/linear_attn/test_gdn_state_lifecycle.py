# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from dataclasses import replace

import pytest
import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.contracts.operators.gdn_state import CacheIdentity
from rl_engine.reference.linear_attn import CausalConv1dUpdateOp, gated_delta_rule_sequence
from rl_engine.reference.linear_attn.cache_boundary import GDNCacheBoundary
from rl_engine.reference.linear_attn.state_lifecycle import GDNStateLifecycle


def make_pool(dtype=torch.float32, identity=None):
    # Unequal K/V catches transposed recurrent state hidden by Qwen4's K=V=128.
    return GDNStateLifecycle(
        GDNContract(1, 2, 3, 2, scale=3**-0.5),
        identity or CacheIdentity(0, "weights-v1", "text/positions-default/tp1"),
        slots=3,
        state_dtype=dtype,
    )


def run(pool, lease, tokens):
    """Use existing CPU conv + GDN arithmetic; only routing is under test."""
    outputs = []
    for token in tokens:
        snapshot = pool.read(lease)
        channels = snapshot.convolution.shape[0]
        x = (torch.arange(channels).float() * 0.013 + token * 0.007).bfloat16()[None]
        weight = torch.full((channels, 4), 0.125, dtype=torch.bfloat16)
        # Legacy single-step conv skips slot zero: translate explicitly to slot 1.
        conv_bank = torch.stack((torch.zeros_like(snapshot.convolution), snapshot.convolution))
        mixed, new_conv = CausalConv1dUpdateOp()(x, conv_bank, weight, torch.tensor([1]))
        out, recurrent = gated_delta_rule_sequence(
            mixed,
            torch.full((1, 2), 0.2, dtype=torch.bfloat16),
            torch.full((1, 2), -0.1, dtype=torch.bfloat16),
            torch.zeros(2),
            torch.zeros(2),
            snapshot.recurrent[None],
            torch.tensor([0]),
            torch.tensor([0, 1]),
            contract=pool.contract,
        )
        pool.advance(
            lease,
            start=len(snapshot.tokens),
            tokens=(token,),
            recurrent=recurrent[0],
            convolution=new_conv[1],
        )
        outputs.append(out)
    return torch.cat(outputs) if outputs else torch.empty(0, 2, 2, dtype=torch.bfloat16)


def assert_bytes(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("layout", ["SD", "DS"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_physical_prefix_forks_resume_identically_and_preserve_other_slots(layout, dtype):
    pool = make_pool(dtype)
    original = pool.acquire("original", 0)
    run(pool, original, (1, 2, 3))
    prefix = pool.read(original)
    expected = run(pool, original, (4, 5))
    final = pool.read(original)

    # Engine-owned physical storage, including a null block and an unrelated slot.
    recurrent = torch.full((5, 2, 2, 3), -7, dtype=dtype)
    shape = (5, 3, 10) if layout == "SD" else (5, 10, 3)
    convolution = torch.full(shape, -9, dtype=torch.bfloat16)
    boundary = GDNCacheBoundary(recurrent, convolution, contract=pool.contract, conv_layout=layout)
    before_r, before_c = recurrent.clone(), convolution.clone()
    # Fork the same prefix to two nonmonotonic physical slots with dummy rows.
    indices = torch.tensor([3, 0, 1, 0])
    boundary.write(
        indices,
        prefix.recurrent[None].expand(2, -1, -1, -1),
        prefix.convolution[None].expand(2, -1, -1),
    )
    rows, restored_r, restored_c = boundary.read(indices)
    assert rows.tolist() == [0, 2]
    for i in range(2):
        fork = make_pool(dtype)
        lease = fork.acquire("fork", 0)
        fork.restore(
            lease,
            replace(prefix, recurrent=restored_r[i], convolution=restored_c[i]),
            prefix=prefix.tokens,
        )
        assert_bytes(run(fork, lease, (4, 5)), expected)
        completed = fork.read(lease)
        assert_bytes(completed.recurrent, final.recurrent)
        assert_bytes(completed.convolution, final.convolution)
        boundary.write(
            indices[2 * i : 2 * i + 1],
            completed.recurrent[None],
            completed.convolution[None],
        )
        # Advancing the first fork cannot change the second prefix.
        if i == 0:
            _, untouched_r, untouched_c = boundary.read(torch.tensor([1]))
            assert_bytes(untouched_r[0], prefix.recurrent)
            assert_bytes(untouched_c[0], prefix.convolution)
    assert_bytes(recurrent[[0, 2, 4]], before_r[[0, 2, 4]])
    assert_bytes(convolution[[0, 2, 4]], before_c[[0, 2, 4]])
    _, result_r, result_c = boundary.read(indices)
    for i in range(2):
        assert_bytes(result_r[i], final.recurrent)
        assert_bytes(result_c[i], final.convolution)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefill_decode_and_prefix_restore_match_uninterrupted_run(dtype):
    pool = make_pool(dtype)
    original = pool.acquire("original", 0)
    run(pool, original, (1, 2, 3, 4))
    prefix = pool.read(original)
    suffix_out = run(pool, original, (5, 6))
    completed = pool.read(original)
    restored = pool.acquire("restored", 2)
    pool.restore(restored, prefix, prefix=(1, 2, 3, 4))
    replay = run(pool, restored, (5, 6))
    assert_bytes(suffix_out, replay)
    assert_bytes(completed.recurrent, pool.read(restored).recurrent)
    assert_bytes(completed.convolution, pool.read(restored).convolution)
    independent = make_pool(dtype)
    fresh = independent.acquire("fresh", 1)
    all_out = run(independent, fresh, (1, 2, 3, 4, 5, 6))
    assert_bytes(suffix_out, all_out[-2:])
    assert_bytes(completed.recurrent, independent.read(fresh).recurrent)
    assert_bytes(completed.convolution, independent.read(fresh).convolution)


def test_interleaved_requests_do_not_leak_state():
    pool = make_pool()
    a, b = pool.acquire("a", 0), pool.acquire("b", 1)
    a0 = run(pool, a, (1, 2))
    run(pool, b, (101, 102, 103))
    a1 = run(pool, a, (3, 4))
    other = make_pool()
    isolated = other.acquire("a", 2)
    expected = run(other, isolated, (1, 2, 3, 4))
    assert_bytes(torch.cat((a0, a1)), expected)
    assert_bytes(pool.read(a).recurrent, other.read(isolated).recurrent)
    assert_bytes(pool.read(a).convolution, other.read(isolated).convolution)


def test_release_reuse_zeros_both_states_and_rejects_stale_lease():
    pool = make_pool()
    old = pool.acquire("same-id", 0)
    run(pool, old, (3, 4))
    pool.release(old)
    new = pool.acquire("same-id", 0)
    for method in (pool.read, pool.release):
        with pytest.raises(ValueError, match="stale"):
            method(old)
    empty = pool.read(new)
    assert not empty.recurrent.any() and not empty.convolution.any() and empty.tokens == ()
    expected = make_pool()
    assert_bytes(run(pool, new, (8,)), run(expected, expected.acquire("fresh", 1), (8,)))


def test_prefix_forks_have_independent_storage_and_survive_source_release():
    pool = make_pool()
    src = pool.acquire("src", 0)
    run(pool, src, (1, 2, 3))
    prefix = pool.read(src)
    saved_r, saved_c = prefix.recurrent.clone(), prefix.convolution.clone()
    pool.release(src)
    a, b = pool.acquire("a", 1), pool.acquire("b", 2)
    pool.restore(a, prefix, prefix=prefix.tokens)
    pool.restore(b, prefix, prefix=prefix.tokens)
    run(pool, a, (99,))
    assert_bytes(pool.read(b).recurrent, saved_r)
    assert_bytes(pool.read(b).convolution, saved_c)
    assert_bytes(prefix.recurrent, saved_r)
    assert_bytes(prefix.convolution, saved_c)
    prefix.recurrent.zero_()
    prefix.convolution.zero_()
    assert_bytes(pool.read(b).recurrent, saved_r)
    assert_bytes(pool.read(b).convolution, saved_c)


@pytest.mark.parametrize(
    "field,value", [("layer_id", 1), ("weight_version", "v2"), ("context", "adapter-2")]
)
def test_wrong_identity_rejected_without_mutation(field, value):
    pool = make_pool()
    src = pool.acquire("src", 0)
    run(pool, src, (1,))
    snapshot = pool.read(src)
    other = make_pool(identity=replace(snapshot.identity, **{field: value}))
    dst = other.acquire("dst", 0)
    with pytest.raises(ValueError, match="identity"):
        other.restore(dst, snapshot, prefix=(1,))
    assert not other.read(dst).recurrent.any()
    assert not other.read(dst).convolution.any()


@pytest.mark.parametrize("mutation", ["prefix", "dtype", "axes", "conv_dtype", "contract"])
def test_incompatible_snapshot_rejected(mutation):
    pool = make_pool()
    src = pool.acquire("src", 0)
    run(pool, src, (1, 2))
    snapshot = pool.read(src)
    prefix = snapshot.tokens
    if mutation == "prefix":
        prefix = (1, 3)
    elif mutation == "dtype":
        snapshot = replace(snapshot, recurrent=snapshot.recurrent.bfloat16())
    elif mutation == "axes":
        snapshot = replace(snapshot, recurrent=snapshot.recurrent.transpose(-1, -2))
    elif mutation == "conv_dtype":
        snapshot = replace(snapshot, convolution=snapshot.convolution.float())
    else:
        snapshot = replace(snapshot, contract=replace(snapshot.contract, scale=1.0))
    dst = pool.acquire("dst", 1)
    with pytest.raises(ValueError):
        pool.restore(dst, snapshot, prefix=prefix)
    assert pool.read(dst).tokens == ()


def test_ownership_double_commit_and_empty_call():
    pool = make_pool()
    a = pool.acquire("a", 0)
    with pytest.raises(ValueError, match="active"):
        pool.acquire("b", 0)
    with pytest.raises(ValueError, match="active"):
        pool.acquire("a", 1)
    before = pool.read(a)
    run(pool, a, ())
    assert_bytes(before.recurrent, pool.read(a).recurrent)
    run(pool, a, (1,))
    after = pool.read(a)
    with pytest.raises(ValueError, match="prefix length"):
        pool.advance(
            a, start=0, tokens=(1,), recurrent=after.recurrent, convolution=after.convolution
        )
    with pytest.raises(ValueError, match="fresh"):
        pool.restore(a, after, prefix=after.tokens)


def test_missing_conv_history_changes_continuation_negative_control():
    pool = make_pool()
    src = pool.acquire("src", 0)
    run(pool, src, (31, 41, 59))
    prefix = pool.read(src)
    expected = run(pool, src, (26, 53))
    broken = replace(prefix, convolution=torch.zeros_like(prefix.convolution))
    dst = pool.acquire("broken", 1)
    pool.restore(dst, broken, prefix=prefix.tokens)
    actual = run(pool, dst, (26, 53))
    assert not torch.equal(actual, expected)


def test_lease_from_another_pool_is_not_accepted():
    a, b = make_pool(), make_pool()
    lease = a.acquire("same-request", 0)
    b.acquire("same-request", 0)
    with pytest.raises(ValueError, match="stale"):
        b.read(lease)


def test_inference_oracle_rejects_release_before_clearing_state():
    with torch.inference_mode():
        pool = make_pool()
        lease = pool.acquire("request", 1)
        before = pool.read(lease)
        pool.advance(
            lease,
            start=0,
            tokens=(1,),
            recurrent=before.recurrent + 1,
            convolution=before.convolution + 1,
        )
    with pytest.raises(RuntimeError, match="inference_mode"):
        pool.release(lease)
    saved = pool.read(lease)
    assert saved.tokens == (1,)
    assert torch.all(saved.recurrent == 1)
    assert torch.all(saved.convolution == 1)


def test_train_profile_requires_fp32_recurrent_storage():
    pool = make_pool()
    contract = replace(pool.contract, profile="train_fp32_v1")
    with pytest.raises(ValueError, match="FP32 recurrent state"):
        GDNStateLifecycle(contract, pool.identity, slots=3, state_dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="FP32 recurrent state"):
        GDNCacheBoundary(
            torch.zeros(3, 2, 2, 3, dtype=torch.bfloat16),
            torch.zeros(3, 10, 3, dtype=torch.bfloat16),
            contract=contract,
            conv_layout="DS",
        )


@pytest.mark.parametrize("reverse", [False, True])
def test_restore_rejects_different_profile_before_mutation(reverse):
    default = make_pool()
    training = GDNStateLifecycle(
        replace(default.contract, profile="train_fp32_v1"), default.identity, slots=3
    )
    src, dst = (training, default) if reverse else (default, training)
    a, b = src.acquire("a", 1), dst.acquire("b", 2)
    run(src, a, (8,))
    with pytest.raises(ValueError, match="contract"):
        dst.restore(b, src.read(a), prefix=(8,))
    saved = dst.read(b)
    assert saved.tokens == () and not saved.recurrent.any() and not saved.convolution.any()
