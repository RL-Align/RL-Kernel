# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU tests for the KDA contract and FP64 reference (RFC #924 items 11-13)."""

import pytest
import torch

from rl_engine.contracts.operators.kda import KDA_PROFILE, KDAContract, kimi_k31_kda_contract
from rl_engine.reference.linear_attn.kda import kda_gate_reference, kda_sequence_reference

pytestmark = pytest.mark.unit

# linear_attn_config of moonshotai/Kimi-K3.1-Pro @ 80aff651e9b2d2f5b9f70f92a0a7a77054418e16
K31_TEXT_CONFIG = {
    "linear_attn_config": {
        "gate_lower_bound": -5.0,
        "head_dim": 128,
        "num_heads": 96,
        "short_conv_kernel_size": 4,
        "use_full_rank_gate": True,
    }
}


def _inputs(contract, lengths, dtype=torch.float64, seed=0):
    gen = torch.Generator().manual_seed(seed)
    T = sum(lengths)
    H, HV, K, V = contract.num_heads, contract.num_v_heads, contract.head_k_dim, contract.head_v_dim

    def rnd(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float64).to(dtype)

    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int64)
    return dict(
        q=rnd(T, H, K),
        k=rnd(T, H, K),
        v=rnd(T, HV, V),
        g=rnd(T, HV, K),
        beta=rnd(T, HV),
        A_log=torch.randn(HV, generator=gen).float(),
        dt_bias=torch.randn(HV * K, generator=gen).float(),
        cu_seqlens=cu,
    )


def test_kimi_k31_contract_from_pinned_config():
    contract = kimi_k31_kda_contract(K31_TEXT_CONFIG)
    assert (contract.num_heads, contract.num_v_heads) == (96, 96)
    assert (contract.head_k_dim, contract.head_v_dim) == (128, 128)
    assert contract.gate_mode == "lower_bound_sigmoid"
    assert contract.lower_bound == -5.0
    assert contract.resolved_scale == 128**-0.5
    assert contract.provenance()["profile"] == KDA_PROFILE


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(num_heads=3, num_v_heads=4), "divisible"),
        (dict(gate_mode="tanh"), "gate_mode"),
        (dict(lower_bound=None), "finite lower_bound"),
        (dict(lower_bound=1.0), "negative"),
        (dict(gate_mode="softplus", lower_bound=-5.0), "no lower_bound"),
        (dict(profile="fla_chunk"), "unqualified"),
        (dict(head_k_dim=0), "positive integer"),
    ],
)
def test_contract_rejects_invalid_configuration(kwargs, message):
    base = dict(num_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8)
    base.update(kwargs)
    with pytest.raises(ValueError, match=message):
        KDAContract(**base)


def test_validate_fails_closed_on_bf16_state_and_bad_packing():
    contract = KDAContract(num_heads=1, num_v_heads=2, head_k_dim=4, head_v_dim=4)
    x = _inputs(contract, [3, 2])
    with pytest.raises(ValueError, match="initial_state must be FP32"):
        contract.validate(**x, initial_state=torch.zeros(2, 2, 4, 4, dtype=torch.bfloat16))
    bad = dict(x, cu_seqlens=torch.tensor([0, 4, 3]))
    with pytest.raises(ValueError, match="nondecreasing"):
        contract.validate(**bad)
    with pytest.raises(ValueError, match="A_log must be FP32"):
        contract.validate(**dict(x, A_log=x["A_log"].double()))


def test_gate_matches_closed_form_and_respects_lower_bound():
    contract = KDAContract(num_heads=1, num_v_heads=2, head_k_dim=3, head_v_dim=3)
    g = torch.randn(5, 2, 3, dtype=torch.float64) * 10
    A_log = torch.tensor([0.3, -1.0])
    dt_bias = torch.randn(6)
    gk = kda_gate_reference(g, A_log, dt_bias, contract)
    x = g + dt_bias.double().view(2, 3)
    expected = -5.0 * torch.sigmoid(torch.exp(A_log.double()).view(2, 1) * x)
    torch.testing.assert_close(gk, expected, rtol=0, atol=0)
    assert bool((gk < 0).all()) and bool((gk > -5.0).all())
    soft = KDAContract(num_heads=1, num_v_heads=2, head_k_dim=3, head_v_dim=3,
                       gate_mode="softplus", lower_bound=None)  # fmt: skip
    expected = -torch.exp(A_log.double()).view(2, 1) * torch.nn.functional.softplus(x)
    torch.testing.assert_close(kda_gate_reference(g, A_log, dt_bias, soft), expected)


def test_reference_matches_closed_form_single_token():
    """One token from zero state: S = beta v k^T, o = (k . qs) beta v."""
    contract = KDAContract(num_heads=1, num_v_heads=1, head_k_dim=4, head_v_dim=3)
    x = _inputs(contract, [1])
    o, state = kda_sequence_reference(**x, contract=contract)
    q = x["q"][0, 0] / torch.sqrt((x["q"][0, 0] ** 2).sum() + 1e-6) * contract.resolved_scale
    k = x["k"][0, 0] / torch.sqrt((x["k"][0, 0] ** 2).sum() + 1e-6)
    b = torch.sigmoid(x["beta"][0, 0])
    torch.testing.assert_close(state[0, 0], b * x["v"][0, 0][:, None] * k[None, :])
    torch.testing.assert_close(o[0, 0], (k @ q) * b * x["v"][0, 0])


def test_reference_state_does_not_leak_across_packed_sequences():
    contract = KDAContract(num_heads=2, num_v_heads=4, head_k_dim=8, head_v_dim=8)
    x = _inputs(contract, [5, 0, 7])
    o, state = kda_sequence_reference(**x, contract=contract)
    sl = slice(5, 12)
    alone = {
        key: (val[sl] if key not in ("A_log", "dt_bias", "cu_seqlens") else val)
        for key, val in x.items()
    }
    alone["cu_seqlens"] = torch.tensor([0, 7])
    o2, state2 = kda_sequence_reference(**alone, contract=contract)
    # The reference vectorises over tokens, so only FP64-level agreement is claimed.
    torch.testing.assert_close(o[sl], o2, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(state[2], state2[0], rtol=1e-12, atol=1e-14)
    assert torch.count_nonzero(state[1]) == 0


def test_reference_continuation_equals_full_sequence():
    contract = KDAContract(num_heads=1, num_v_heads=2, head_k_dim=8, head_v_dim=4)
    x = _inputs(contract, [9])
    o, state = kda_sequence_reference(**x, contract=contract)

    def part(sl):
        return {
            key: (val[sl] if key not in ("A_log", "dt_bias", "cu_seqlens") else val)
            for key, val in x.items()
        }

    a = part(slice(0, 4))
    a["cu_seqlens"] = torch.tensor([0, 4])
    o1, s1 = kda_sequence_reference(**a, contract=contract)
    b = part(slice(4, 9))
    b["cu_seqlens"] = torch.tensor([0, 5])
    o2, s2 = kda_sequence_reference(**b, contract=contract, initial_state=s1.float())
    # The FP32 hand-off rounds the FP64 state once; compare with a tolerance.
    torch.testing.assert_close(torch.cat([o1, o2]), o, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(s2, state, rtol=1e-6, atol=1e-6)
