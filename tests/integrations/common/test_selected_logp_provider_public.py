# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Public selected-logprob provider routes and legacy compatibility."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import rl_engine.integrations.common.selected_logp_provider as common_provider
import rl_engine.integrations.orchestrators.vime.providers.logp as vime_provider

_VIME_PACKAGE = "rl_engine.integrations.orchestrators.vime"
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _request(*, cp_rank: int = 0, with_entropy: bool = False, keep_mask=None):
    logits = torch.tensor(
        [[0.25, -0.5, 1.0, 0.1, -0.3, 0.6, -0.7, 0.4] for _ in range(3)],
        dtype=torch.float32,
        requires_grad=True,
    )
    return SimpleNamespace(
        logits=logits,
        target_ids=torch.tensor([2, 5, 0]),
        tensor_parallel_group=None,
        context_parallel=SimpleNamespace(world_size=2, rank=cp_rank, layout="zigzag"),
        with_entropy=with_entropy,
        with_entropy_grad=with_entropy,
        log_prob_keep_mask=keep_mask,
        metadata={
            "real_vocab_size": 7,
            "padded_vocab_size": 8,
            "tp_rank": 0,
            "tp_world_size": 1,
            "num_vocab_tiles": 4,
        },
    )


def test_vime_provider_preserves_shared_provider_types():
    assert vime_provider.SelectedLogprobProviderUnavailable is (
        common_provider.SelectedLogprobProviderUnavailable
    )
    assert vime_provider.ProviderResult is common_provider.ProviderResult
    assert vime_provider.__all__ == common_provider.__all__


def test_legacy_integrations_vime_path_keeps_the_vime_provider():
    import rl_engine.integrations.vime.logp as legacy_provider

    assert legacy_provider.provider is vime_provider.provider
    assert legacy_provider.SelectedLogprobProviderUnavailable is (
        vime_provider.SelectedLogprobProviderUnavailable
    )
    assert legacy_provider.ProviderResult is common_provider.ProviderResult


@pytest.mark.parametrize(
    "module",
    [
        "rl_engine.integrations.engines.train.megatron.runtime",
        "rl_engine.integrations.common.selected_logp_provider",
    ],
)
def test_common_provider_does_not_import_the_vime_package(module):
    code = (
        "import sys\n"
        f"import {module}\n"
        f"print('VIME_IMPORTED=' + str({_VIME_PACKAGE!r} in sys.modules))\n"
    )

    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{_REPO_ROOT}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(_REPO_ROOT)
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        cwd=_REPO_ROOT,
    )

    assert result.returncode == 0, result.stderr[-2000:]
    markers = [line for line in result.stdout.splitlines() if line.startswith("VIME_IMPORTED=")]
    assert markers == ["VIME_IMPORTED=False"]


def test_common_provider_uses_caller_owned_execution_role():
    default_result = common_provider.provider(_request())
    assert default_result.provenance["execution"]["role"] == "common_selected_logp"

    caller_result = common_provider.provider(_request(), execution_role="custom_selected_logprob")
    assert caller_result.provenance["execution"]["role"] == "custom_selected_logprob"


def test_vime_shim_preserves_the_vime_execution_role():
    result = vime_provider.provider(_request())

    assert isinstance(result, common_provider.ProviderResult)
    assert result.provenance["execution"]["role"] == "vime_training_selected_logprob"


def test_vime_shim_raises_the_shared_unavailable_type():
    request = _request(keep_mask=torch.ones((3, 8), dtype=torch.bool))

    with pytest.raises(
        common_provider.SelectedLogprobProviderUnavailable, match="top-p replay"
    ) as info:
        vime_provider.provider(request)
    assert isinstance(info.value, vime_provider.SelectedLogprobProviderUnavailable)


def test_common_provider_computes_vocab_parallel_selected_logprobs():
    request = _request(cp_rank=1)

    result = common_provider.provider(request)
    reference = torch.log_softmax(request.logits[:, :7], dim=-1)[
        torch.arange(request.logits.size(0)), request.target_ids
    ]

    assert result.selected_logprobs.shape == (3, 1)
    torch.testing.assert_close(result.selected_logprobs.squeeze(-1), reference)
    assert result.backend_id == "pytorch-vocab-parallel-logp-ws2"
    assert result.provenance["cp_row_ownership"] == {
        "cp_rank": 1,
        "cp_world_size": 2,
        "layout": "zigzag",
        "local_token_rows": 3,
        "cp_is_merge_axis": False,
    }


def test_vime_shim_preserves_entropy_semantics_and_autograd():
    request = _request(with_entropy=True)

    result = vime_provider.provider(request)
    reference_logits = request.logits.detach().clone().requires_grad_(True)
    log_probs = torch.log_softmax(reference_logits[:, :7], dim=-1)
    reference_logp = log_probs[torch.arange(reference_logits.size(0)), request.target_ids]
    reference_entropy = -(log_probs.exp() * log_probs).sum(dim=-1)

    torch.testing.assert_close(result.selected_logprobs.squeeze(-1), reference_logp)
    torch.testing.assert_close(result.entropy, reference_entropy)
    (result.selected_logprobs.sum() + result.entropy.sum()).backward()
    (reference_logp.sum() + reference_entropy.sum()).backward()
    torch.testing.assert_close(request.logits.grad[:, :7], reference_logits.grad[:, :7])
    assert bool((request.logits.grad[:, 7] == 0).all())


def test_common_provider_rejects_local_vocab_metadata_that_cannot_describe_tp_ownership():
    request = _request()
    request.metadata["padded_vocab_size"] = 16

    with pytest.raises(
        common_provider.SelectedLogprobProviderUnavailable, match="cover padded_vocab_size"
    ):
        common_provider.provider(request)
