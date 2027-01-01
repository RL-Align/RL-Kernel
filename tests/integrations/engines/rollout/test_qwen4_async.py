# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from types import SimpleNamespace

import pytest

from rl_engine.contracts.numerical import ContractResolveError
from rl_engine.integrations.engines.rollout.qwen4_async import ResponseTrace


def test_resumed_verl_response_keeps_tool_tokens_and_padding_inactive():
    trace = ResponseTrace("sample-1")
    trace.record_verl_output(SimpleNamespace(token_ids=[11, 12], extra_fields={"global_steps": 0}))
    trace.record_verl_output(SimpleNamespace(token_ids=[], extra_fields={}))
    trace.record_verl_output(SimpleNamespace(token_ids=[13], extra_fields={"global_steps": 3}))

    sample = trace.to_sample([11, 12, 90, 91, 13, 0], [1, 1, 0, 0, 1, 0])
    assert sample == {
        "sample_id": "sample-1",
        "token_policy_versions": [0, 0, None, None, 3, None],
        "active_mask": [True, True, False, False, True, False],
    }
    assert all(type(active) is bool for active in sample["active_mask"])


@pytest.mark.parametrize("split", [1, 2])
def test_same_version_extrema_preserve_distinct_chunk_boundaries(split):
    tokens = [11, 12, 13]
    trace = ResponseTrace("sample-1")
    trace.record_chunk(tokens[:split], policy_version=4)
    trace.record_chunk(tokens[split:], policy_version=7)
    sample = trace.to_sample(tokens, [True] * 3)
    assert sample["token_policy_versions"] == [4] * split + [7] * (3 - split)


def test_chunk_snapshots_reused_token_buffer_and_ignores_empty_retry():
    trace = ResponseTrace("sample-1")
    buffer = [11]
    trace.record_chunk(buffer, policy_version=1)
    buffer.clear()
    trace.record_chunk(buffer, policy_version=None)
    buffer.append(12)
    trace.record_chunk(buffer, policy_version=2)
    assert trace.to_sample([11, 12], [1, 1])["token_policy_versions"] == [1, 2]


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"global_steps": 5, "min_global_steps": 4},
        {"global_steps": 5, "max_global_steps": 5},
        {"min_global_steps": 4, "max_global_steps": 5},
    ],
)
def test_verl_requires_unmerged_policy_version(fields):
    trace = ResponseTrace("sample-1")
    with pytest.raises(ContractResolveError):
        trace.record_verl_output(SimpleNamespace(token_ids=[11], extra_fields=fields))


@pytest.mark.parametrize("version", [None, True, -1, 1.0, "1"])
def test_nonempty_chunk_requires_nonnegative_integer_policy_version(version):
    with pytest.raises(ContractResolveError):
        ResponseTrace("sample-1").record_chunk([11], policy_version=version)


@pytest.mark.parametrize("token", [True, -1, 1.0, "1", None])
def test_chunk_rejects_invalid_token_id(token):
    with pytest.raises(ContractResolveError):
        ResponseTrace("sample-1").record_chunk([token], policy_version=1)


@pytest.mark.parametrize(
    ("ids", "mask"),
    [
        ([1], [1]),
        ([1, 2, 3], [1, 1, 1]),
        ([2, 1], [1, 1]),
        ([1, 2], [1]),
        ([1, 2], [1, 1, 0]),
        ([1, 2], [1, 2]),
        ([1, 2], [1, 1.0]),
        ([True, 2], [1, 1]),
        ([1, 2.0], [1, 1]),
    ],
)
def test_response_must_match_captured_tokens_and_binary_mask(ids, mask):
    trace = ResponseTrace("sample-1")
    trace.record_chunk([1, 2], policy_version=4)
    with pytest.raises(ContractResolveError):
        trace.to_sample(ids, mask)


def test_empty_trace_cannot_become_an_all_padding_sample():
    with pytest.raises(ContractResolveError):
        ResponseTrace("sample-1").to_sample([0, 0], [False, False])


def test_resume_offsets_exclude_tool_turns_and_empty_attempts():
    trace = ResponseTrace("session")
    trace.record_chunk([11], policy_version=2)
    # A new tool turn can use newer weights without resuming an interrupted request.
    trace.record_chunk([12, 13], policy_version=3)
    trace.record_chunk([], policy_version=None)
    assert trace.resume_offsets == []
    trace.record_chunk([14], policy_version=3)
    trace.record_resume(1)
    trace.record_chunk([15, 16], policy_version=4)
    trace.record_resume(2)
    assert trace.resume_offsets == [3, 4]
    with pytest.raises(ContractResolveError, match="increase"):
        trace.record_resume(2)


@pytest.mark.parametrize("count", [True, -1, 0, 2, 3])
def test_resume_requires_tokens_on_both_sides(count):
    trace = ResponseTrace("session")
    trace.record_chunk([11, 12], policy_version=1)
    with pytest.raises(ContractResolveError, match="prefix"):
        trace.record_resume(count)
