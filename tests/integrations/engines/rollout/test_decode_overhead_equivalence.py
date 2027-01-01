# SPDX-License-Identifier: Apache-2.0
"""Bitwise equivalence of the host-overhead-free MoE combine with its reference."""

import pytest
import torch

routed_combine = pytest.importorskip("rl_engine.integrations.engines.rollout.vllm.routed_combine")

gpu = pytest.mark.skipif(
    not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm GPU"
)


def _routing(tokens, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.stack([torch.randperm(256, generator=g)[:6] for _ in range(tokens)])
    return ids.to(torch.int32)


@pytest.mark.parametrize("tokens", [1, 7, 128, 2048])
def test_fast_rows_match_prepare_fixed_output_combine_cpu(tokens):
    from rl_engine.contracts.operators.fixed_output_combine import prepare_fixed_output_combine
    from rl_engine.contracts.operators.moe import MoEOutputCombineInputs, MoEOutputCombinePlan

    ids = _routing(tokens, tokens)
    toks, experts, valid = routed_combine.routing_row_metadata(ids)
    assert bool(valid.all())
    hidden = 64
    y = torch.randn(tokens * 6, hidden).to(torch.bfloat16)
    order = (toks * 256 + experts).argsort(stable=True)
    slots = torch.empty_like(toks)
    slots[order] = torch.arange(toks.numel(), dtype=torch.int64) % 6
    plan = MoEOutputCombinePlan(6, hidden, expert_weight_applied=True)
    inputs = MoEOutputCombineInputs(
        y, toks, experts, slots, mapping_run_id="ref", num_tokens=tokens
    )
    ref = prepare_fixed_output_combine(plan, inputs, expected_mapping_run_id="ref", num_experts=256)

    routed_combine._FAST["count"].clear()
    first = routed_combine._fast_prepared(y, toks, experts, tokens, "run-1")  # full validation
    fast = routed_combine._fast_prepared(y, toks, experts, tokens, "run-2")  # trusted path
    assert fast.provenance.get("fast_path") is True
    for prepared in (first, fast):
        rows = prepared.canonical_rows()
        assert rows.dtype == torch.int64 and rows.shape == (tokens, 6)
        assert torch.equal(rows, ref.canonical_rows())
        assert torch.equal(prepared._tokens, ref._tokens)
    assert fast.num_tokens == tokens and fast.mapping_run_id == "run-2"
    # Execution-side metadata checks accept the trusted object.
    fast.validate_execution(y, None, "run-2")


def test_fast_rows_sampling_cadence_cpu():
    tokens, hidden = 7, 64
    ids = _routing(tokens, 3)
    toks, experts, _ = routed_combine.routing_row_metadata(ids)
    y = torch.randn(tokens * 6, hidden).to(torch.bfloat16)
    routed_combine._FAST["count"].clear()
    kinds = [
        routed_combine._fast_prepared(y, toks, experts, tokens, f"r{i}").provenance.get("fast_path")
        for i in range(2 * routed_combine._VALIDATE_EVERY + 1)
    ]
    full = [i for i, k in enumerate(kinds) if k is None]
    assert full == [0, 256, 512]


@gpu
@pytest.mark.parametrize("tokens", [1, 7, 128, 2048])
def test_fast_combine_output_matches_reference_gpu(tokens):
    from rl_engine.integrations.engines.train.megatron.native_combine import combine_rows
    from rl_engine.ops.moe.output_combine import output_combine

    ids = _routing(tokens, 10 + tokens).cuda()
    toks, experts, valid = routed_combine.routing_row_metadata(ids)
    y = torch.randn(tokens * 6, 256, device="cuda").to(torch.bfloat16)
    ref = combine_rows(y, toks, experts, tokens, "ref-run")
    routed_combine._FAST["count"].clear()
    routed_combine._fast_prepared(y, toks, experts, tokens, "warm")  # consume validated call
    out = torch.empty_like(ref)
    routed_combine.fixed_combine_rows(y, toks, experts, valid, tokens, "fast-run", out, True)
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
    prepared = routed_combine._fast_prepared(y, toks, experts, tokens, "fast-run-2")
    direct = output_combine(prepared, y, mapping_run_id="fast-run-2")
    assert torch.equal(direct.view(torch.int16), ref.view(torch.int16))
