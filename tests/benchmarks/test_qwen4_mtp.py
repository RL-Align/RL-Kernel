# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

from benchmarks.e2e.qwen4_mtp import compare, completion, engine_options


def arm(mtp, ids, scores, seconds):
    options = engine_options(mtp=mtp, tp=2, memory=0.8, offload=0, max_len=512)
    logprobs = [{i: SimpleNamespace(logprob=x)} for i, x in zip(ids, scores, strict=True)]
    metrics = SimpleNamespace(num_spec_tokens=3, histogram=[0, 1, 1, 0], num_draft_tokens=6)
    output = SimpleNamespace(token_ids=ids, logprobs=logprobs, spec_decode_metrics=metrics)
    request = SimpleNamespace(finished=True, outputs=[output])
    row = completion(request, len(ids), mtp)
    return dict(
        options=options,
        samples=[dict(outputs=[row], seconds=seconds)],
        tokens=len(ids),
        prompts=[[0]],
    )


def test_separate_profile_and_acceptance():
    a = arm(False, [1, 2, 3, 4], [-1, -2, -3, -4], 2)
    b = arm(True, [1, 2, 3, 4], [-1, -2, -3, -4], 1)
    assert "speculative_config" not in a["options"]
    assert "per_request_spec_decode_metrics" not in a["options"]
    assert b["options"]["speculative_config"] == {"method": "mtp", "num_speculative_tokens": 3}
    result = compare(a, b)
    assert result["acceptance"] == 0.5
    assert result["speedup"] == 2
    assert result["common_prefix_tokens"] == 4
    assert result["fp32_logprob_mismatches"] == 0


def test_compare_only_identical_histories_and_keep_signed_zero():
    a = arm(False, [1, 2, 3, 4], [0.0, -2, -3, -4], 1)
    b = arm(True, [1, 2, 5, 4], [-0.0, -2, -8, -9], 1)
    result = compare(a, b)
    assert result["divergent_sequences"] == 1
    assert result["common_prefix_tokens"] == 2
    assert result["fp32_logprob_mismatches"] == 1
    b["options"]["tensor_parallel_size"] = 4
    with pytest.raises(ValueError, match="matched"):
        compare(a, b)


def test_device_tables_and_graphs_are_paired_options():
    args = dict(tp=2, memory=0.76, offload=0, max_len=512, gpu_ple=True)
    a = arm(False, [1, 2, 3, 4], [-1, -2, -3, -4], 1)
    b = arm(True, [1, 2, 3, 4], [-1, -2, -3, -4], 1)
    a["options"] = engine_options(mtp=False, **args)
    b["options"] = engine_options(mtp=True, cuda_graphs=True, **args)
    assert b["options"]["engram_config"] == {"cpu_offload": False, "disk_offload": False}
    assert not b["options"]["enforce_eager"]
    with pytest.raises(ValueError, match="matched"):
        compare(a, b)
    a["options"] = engine_options(mtp=False, cuda_graphs=True, **args)
    assert compare(a, b)["speedup"] == 1


def test_absent_mtp_activity_is_not_a_measurement():
    request = SimpleNamespace(
        finished=True,
        outputs=[
            SimpleNamespace(
                token_ids=[2],
                logprobs=[{2: SimpleNamespace(logprob=-1.0)}],
                spec_decode_metrics=None,
            )
        ],
    )
    with pytest.raises(RuntimeError, match="MTP"):
        completion(request, 1, True)


def test_reject_truncated_or_nonfinite_run_files():
    a = arm(False, [1, 2, 3, 4], [-1, -2, -3, -4], 2)
    b = arm(True, [1, 2, 3, 4], [-1, -2, -3, -4], 1)
    b["samples"][0]["outputs"][0]["logp"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        compare(a, b)
    b["samples"][0]["seconds"] = float("nan")
    with pytest.raises(ValueError, match="time"):
        compare(a, b)
