# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU coverage for the Vime ``linear_logp`` adapter."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common.state import clear_active_integration, set_active_integration
from rl_engine.integrations.engines.train.megatron import operators as framework_operators
from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
from rl_engine.integrations.engines.train.megatron.operators import MegatronLogpOperator
from rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider import (
    LinearLogpProviderUnavailable,
    LinearLogpResult,
    provider,
)
from rl_engine.runtime.plan import IntegrationPlan


@pytest.fixture(autouse=True)
def _select_rlkernel_logp_route(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/R")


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
        token_layout=SimpleNamespace(world_size=2, rank=cp_rank, layout="zigzag"),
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


def _structural_request(*, with_entropy: bool = False):
    logits = torch.randn(3, 8, requires_grad=True)
    return SimpleNamespace(
        logits=logits,
        target_ids=torch.tensor([2, 5, 0]),
        tensor_parallel_group=None,
        token_layout=SimpleNamespace(world_size=1, rank=0, layout="single"),
        with_entropy=with_entropy,
        with_entropy_grad=with_entropy,
        log_prob_keep_mask=None,
        temperature=1.0,
        context=SimpleNamespace(
            hidden=torch.randn(3, 4, requires_grad=True),
            projection=SimpleNamespace(weight=torch.randn(8, 4), bias=torch.randn(8)),
            vocab_partition=SimpleNamespace(
                local_start=0, local_size=8, real_size=7, padded_size=8
            ),
        ),
        metadata={
            "real_vocab_size": 7,
            "padded_vocab_size": 8,
            "tp_rank": 0,
            "tp_world_size": 1,
            "num_vocab_tiles": 4,
        },
    )


def test_provider_runs_locally_with_cp2_row_metadata():
    request = _request(cp_rank=1)
    result = provider(request)
    reference = torch.log_softmax(request.logits[:, :7], dim=-1)[
        torch.arange(request.logits.size(0)), request.target_ids
    ]

    assert result.logp.shape == (3, 1)
    torch.testing.assert_close(result.logp.squeeze(-1), reference)
    assert result.backend_id == "pytorch-vocab-parallel-logp-ws2"
    assert result.provenance["token_row_ownership"] == {
        "rank": 1,
        "world_size": 2,
        "layout": "zigzag",
        "local_token_rows": 3,
        "is_merge_axis": False,
    }


@pytest.mark.parametrize("with_entropy_grad", [False, True])
def test_sparse_provider_only_supports_monitoring_entropy(monkeypatch, with_entropy_grad):
    monkeypatch.setattr(torch.version, "hip", "test")
    request = _structural_request(with_entropy=True)
    request.with_entropy_grad = with_entropy_grad
    request.temperature = 0.7
    support = torch.tensor([[0, 2], [1, 5], [0, 6]])
    request.metadata["top_p_sparse_token_ids"] = support

    class Sparse:
        backend_id = "sparse-test"
        provenance = {"actual_backend": "sparse-test"}

        def from_local_logits(self, *args, **kwargs):
            raise AssertionError("sparse request unexpectedly used dense scorer")

        def from_local_logits_sparse_nucleus(self, logits, targets, ids, **kwargs):
            assert logits is request.logits
            assert ids is support
            assert kwargs["temperature"] == 0.7
            assert kwargs["return_entropy"]
            return torch.ones(3), torch.full((3,), 2.0)

    from rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider import (
        _provider_impl,
    )

    if with_entropy_grad:
        with pytest.raises(LinearLogpProviderUnavailable, match="sparse.*entropy gradients"):
            _provider_impl(request, linear_logp=Sparse())
        return

    result = _provider_impl(request, linear_logp=Sparse())
    assert torch.equal(result.logp, torch.ones(3, 1))
    assert torch.equal(result.entropy, torch.full((3,), 2.0))
    assert result.provenance["execution"]["top_p_replay"] is True
    assert result.provenance["execution"]["entropy"]["with_entropy_grad"] is False


def test_provider_entropy_preserves_vime_semantics_and_autograd():
    request = _request(with_entropy=True)
    result = provider(request)
    reference_logits = request.logits.detach().clone().requires_grad_(True)
    log_probs = torch.log_softmax(reference_logits[:, :7], dim=-1)
    reference_logp = log_probs[torch.arange(reference_logits.size(0)), request.target_ids]
    reference_entropy = -(log_probs.exp() * log_probs).sum(dim=-1)

    torch.testing.assert_close(result.logp.squeeze(-1), reference_logp)
    torch.testing.assert_close(result.entropy, reference_entropy)
    (result.logp.sum() + result.entropy.sum()).backward()
    (reference_logp.sum() + reference_entropy.sum()).backward()
    torch.testing.assert_close(request.logits.grad[:, :7], reference_logits.grad[:, :7])
    assert bool((request.logits.grad[:, 7] == 0).all())


def test_provider_structural_path_returns_linear_logp_result(monkeypatch):
    monkeypatch.setenv("VIME_RL_KERNEL_STRICT", "1")

    class FakeLinearLogp:
        backend_id = "fake-linear-logp"
        provenance = {"actual_backend": "fake-linear-logp"}

        def __call__(self, hidden, weight, target_ids, bias, **_kwargs):
            logits = hidden @ weight.transpose(0, 1)
            if bias is not None:
                logits = logits + bias
            return torch.log_softmax(logits[:, :7], dim=-1)[
                torch.arange(target_ids.size(0)), target_ids
            ]

        def from_local_logits(self, local_logits, target_ids, **_kwargs):
            return torch.log_softmax(local_logits[:, :7], dim=-1)[
                torch.arange(target_ids.size(0)), target_ids
            ]

    import rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider as provider_module  # noqa: E501

    monkeypatch.setattr(provider_module, "_default_strict_linear_logp", lambda: FakeLinearLogp())
    request = _structural_request()
    result = provider(request)

    assert isinstance(result, LinearLogpResult)
    assert result.logp.shape == (3, 1)
    assert result.provenance["execution"]["role"] == "vime_training_linear_logp"


@pytest.mark.parametrize(
    ("pre_scaled", "expected_temperature"),
    ((True, None), (False, 0.7)),
    ids=("legacy-vime-pre-scaled", "current-vime-unscaled"),
)
def test_provider_applies_temperature_once_for_both_vime_contracts(
    monkeypatch, pre_scaled, expected_temperature
):
    monkeypatch.setenv("VIME_RL_KERNEL_STRICT", "1")
    observed = {}

    class FakeLinearLogp:
        backend_id = "fake-linear-logp"
        provenance = {"actual_backend": "fake-linear-logp"}

        def from_local_logits(self, local_logits, target_ids, **kwargs):
            temperature = kwargs["temperature"]
            observed["temperature"] = temperature
            effective_logits = local_logits.float()
            if temperature is not None:
                effective_logits = effective_logits / temperature
            return torch.log_softmax(effective_logits[:, :7], dim=-1)[
                torch.arange(target_ids.size(0)), target_ids
            ]

    import rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider as provider_module  # noqa: E501

    monkeypatch.setattr(provider_module.torch.version, "hip", "6.0")
    monkeypatch.setattr(provider_module, "_default_strict_linear_logp", lambda: FakeLinearLogp())
    request = _structural_request()
    request.temperature = 0.7
    unscaled_logits = request.logits.detach().clone()
    if pre_scaled:
        # Vime c80200e (used by the PR #400 run) divides before provider
        # dispatch and publishes this marker.  Vime PRs #423/#424 dispatch
        # unscaled logits and omit the marker.
        request.logits = request.logits / request.temperature
        request.metadata["logits_are_temperature_scaled"] = True

    result = provider(request)
    expected = torch.log_softmax(unscaled_logits[:, :7] / request.temperature, dim=-1)[
        torch.arange(request.target_ids.size(0)), request.target_ids
    ]

    assert result.logp.shape == (3, 1)
    assert observed["temperature"] == expected_temperature
    torch.testing.assert_close(result.logp.squeeze(-1), expected)


def test_pre_scaled_marker_does_not_change_hidden_recomputation_temperature(
    monkeypatch,
):
    """The compatibility marker applies only when the supplied logits are reused."""

    monkeypatch.setenv("VIME_RL_KERNEL_STRICT", "1")
    observed = {}

    class FakeLinearLogp:
        backend_id = "fake-linear-logp"
        provenance = {"actual_backend": "fake-linear-logp"}

        def __call__(self, hidden, weight, target_ids, bias, **kwargs):
            observed["temperature"] = kwargs["temperature"]
            logits = hidden @ weight.transpose(0, 1)
            if bias is not None:
                logits = logits + bias
            logits = logits / kwargs["temperature"]
            return torch.log_softmax(logits[:, :7], dim=-1)[
                torch.arange(target_ids.size(0)), target_ids
            ]

    import rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider as provider_module  # noqa: E501

    monkeypatch.setattr(provider_module.torch.version, "hip", None)
    monkeypatch.setattr(provider_module, "_default_strict_linear_logp", lambda: FakeLinearLogp())
    request = _structural_request()
    request.temperature = 0.7
    request.metadata["logits_are_temperature_scaled"] = True

    result = provider(request)

    assert result.logp.shape == (3, 1)
    assert observed["temperature"] == 0.7


def test_megatron_adapter_forwards_structured_context(monkeypatch):
    request = _structural_request()
    observed = {}

    def provider(actual_request, *, linear_logp):
        observed["context"] = actual_request.context
        observed["wrapper"] = linear_logp
        return LinearLogpResult(
            logp=actual_request.logits[:, :1],
            entropy=None,
            backend_id="fake-linear-logp",
            contract_id="fake-linear-logp.v1",
            provenance={},
        )

    wrapper = SimpleNamespace(backend_id="fake-linear-logp", provenance={})
    monkeypatch.setattr(framework_operators, "_require_nvidia_cuda", lambda *_args: None)
    result = MegatronLogpOperator(provider, linear_logp=wrapper)(request)

    assert observed["context"] is request.context
    assert observed["wrapper"] is wrapper
    assert result.logp.shape == (3, 1)


def test_provider_replays_top_p_mask_on_reused_local_logits(monkeypatch):
    monkeypatch.setenv("VIME_RL_KERNEL_STRICT", "1")

    class FakeLinearLogp:
        backend_id = "fake-linear-logp"
        provenance = {"actual_backend": "fake-linear-logp"}

        def from_local_logits(self, local_logits, target_ids, **_kwargs):
            return torch.log_softmax(local_logits[:, :7], dim=-1)[
                torch.arange(target_ids.size(0)), target_ids
            ]

    import rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider as provider_module  # noqa: E501

    monkeypatch.setattr(provider_module, "_default_strict_linear_logp", lambda: FakeLinearLogp())
    request = _structural_request()
    request.context.reuse_local_logits = True
    request.context.local_logits = request.logits
    request.log_prob_keep_mask = torch.tensor(
        [
            [True, False, True, False, False, False, False, False],
            [False, True, False, False, False, True, False, False],
            [True, True, False, False, False, False, False, False],
        ]
    )

    result = provider(request)
    masked = request.logits.masked_fill(~request.log_prob_keep_mask, float("-inf"))
    expected = torch.log_softmax(masked[:, :7], dim=-1)[
        torch.arange(request.target_ids.size(0)), request.target_ids
    ]

    torch.testing.assert_close(result.logp.squeeze(-1), expected)


def test_provider_reuses_cuda_request_logits_for_top_p_mask(monkeypatch):
    monkeypatch.setenv("VIME_RL_KERNEL_STRICT", "1")

    class FakeLinearLogp:
        backend_id = "fake-linear-logp"
        provenance = {"actual_backend": "fake-linear-logp"}

        def from_local_logits(self, local_logits, target_ids, **_kwargs):
            return torch.log_softmax(local_logits[:, :7], dim=-1)[
                torch.arange(target_ids.size(0)), target_ids
            ]

    import rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider as provider_module  # noqa: E501

    monkeypatch.setattr(provider_module, "_default_strict_linear_logp", lambda: FakeLinearLogp())
    request = _structural_request()
    request.context.reuse_local_logits = False
    request.log_prob_keep_mask = torch.tensor(
        [
            [True, False, True, False, False, False, False, False],
            [False, True, False, False, False, True, False, False],
            [True, True, False, False, False, False, False, False],
        ]
    )

    result = provider(request)
    masked = request.logits.masked_fill(~request.log_prob_keep_mask, float("-inf"))
    expected = torch.log_softmax(masked[:, :7], dim=-1)[
        torch.arange(request.target_ids.size(0)), request.target_ids
    ]

    torch.testing.assert_close(result.logp.squeeze(-1), expected)
    assert result.provenance["execution"]["top_p_replay"] is True


def test_provider_rejects_local_vocab_metadata_that_cannot_describe_tp_ownership():
    request = _request()
    request.metadata["padded_vocab_size"] = 16

    with pytest.raises(LinearLogpProviderUnavailable, match="cover padded_vocab_size"):
        provider(request)


def test_production_route_rejects_rlkernel_provider_configuration(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "P/P")
    integration = MegatronIntegration(
        IntegrationPlan.from_case_ids(logp="P/P"),
        rl_kernel_operators={},
    )
    clear_active_integration("megatron")
    set_active_integration("megatron", integration)
    try:
        with pytest.raises(RuntimeError, match="omit --linear-logp-provider"):
            provider(_request())
    finally:
        clear_active_integration("megatron")

    assert "logp" not in integration.readback()["operators"]


@pytest.mark.parametrize("npu_available", [False, True])
def test_installed_megatron_route_receives_shared_inputs(monkeypatch, npu_available):
    from rl_engine.integrations.common.training_logp import (
        TrainingLogpInputs,
        compute_training_logp,
    )
    from rl_engine.integrations.engines.train.megatron import runtime

    monkeypatch.setenv("VIME_RL_KERNEL_STRICT", "1")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(framework_operators, "_require_nvidia_cuda", lambda *_args: None)
    observed = []

    class Scorer:
        backend_id = "test.cpu"
        provenance = {"actual_backend": backend_id}

        def __call__(self, hidden, weight, targets, bias, **kwargs):
            values = torch.nn.functional.linear(hidden, weight, bias)[:, :7]
            return values.log_softmax(-1)[torch.arange(len(targets)), targets]

    scorer = Scorer()

    def score(inputs, *, linear_logp=None):
        assert isinstance(inputs, TrainingLogpInputs)
        observed.append(inputs)
        return compute_training_logp(inputs, linear_logp=linear_logp)

    monkeypatch.setattr(runtime, "compute_training_logp", score)
    monkeypatch.setattr(runtime, "LinearLogpWrapper", lambda: scorer)
    monkeypatch.setattr(runtime, "_patch_layer_alignment_diagnostics", lambda: None)
    patches = []
    monkeypatch.setattr(runtime, "_npu_available", lambda: npu_available)
    monkeypatch.setattr(runtime, "_patch_npu_logp", lambda: patches.append("npu"))
    monkeypatch.setattr(runtime, "_patch_strict_logp_output_layer", lambda: patches.append("gpu"))
    clear_active_integration("megatron")
    try:
        integration = runtime.install_megatron_integration(
            IntegrationPlan.from_case_ids(logp="R/R"), attention_classes=(), ffn_classes=()
        )
        assert patches == ["npu" if npu_available else "gpu"]
        expected_hook = (
            "megatron.core.models.gpt.gpt_model.GPTModel.output_layer,"
            "megatron.core.tensor_parallel.vocab_parallel_cross_entropy"
            if npu_available
            else "rl_engine.integrations.common.training_logp.compute_training_logp,"
            "megatron.core.transformer.linear_cross_entropy.LinearCrossEntropyModule.forward"
        )
        assert integration.readback()["installed_hooks"]["logp"] == expected_hook
        request = _structural_request()
        result = provider(request)
        assert observed[0].hidden is request.context.hidden
        assert observed[0].weight is request.context.projection.weight
        assert observed[0].target_ids is request.target_ids
        result.logp.sum().backward()
        assert request.context.hidden.grad is not None
        assert result.provenance["execution"]["role"] == "vime_training_linear_logp"
    finally:
        clear_active_integration("megatron")


def test_legacy_provider_exports_shared_result_and_exception():
    from rl_engine.integrations.common import training_logp
    from rl_engine.integrations.vime import linear_logp_provider as legacy

    assert legacy.LinearLogpResult is training_logp.LinearLogpResult
    assert legacy.LinearLogpProviderUnavailable is training_logp.LinearLogpProviderUnavailable
    assert legacy.provider is provider


@pytest.mark.parametrize("reuse_logits", [False, True])
def test_strict_provider_rejects_missing_vocab_start_on_nonzero_tp_rank(monkeypatch, reuse_logits):
    from rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider import (
        _provider_impl,
    )

    monkeypatch.setenv("VIME_RL_KERNEL_STRICT", "1")
    request = _structural_request()
    request.metadata.update(tp_rank=1, tp_world_size=2, padded_vocab_size=16, real_vocab_size=15)
    request.tensor_parallel_group = SimpleNamespace(rank=lambda: 1, size=lambda: 2)
    request.context.vocab_partition.local_start = None
    request.context.vocab_partition.padded_size = 16
    request.context.vocab_partition.real_size = 15
    request.context.reuse_local_logits = reuse_logits
    request.context.local_logits = request.logits

    class MustNotScore:
        def __call__(self, *args, **kwargs):
            raise AssertionError("invalid partition reached the scorer")

        def from_local_logits(self, *args, **kwargs):
            raise AssertionError("invalid partition reached the scorer")

    with pytest.raises(RuntimeError, match="vocabulary shard start"):
        _provider_impl(request, linear_logp=MustNotScore())


def test_vime_preserves_tile_environment_override(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_LOGPROB_NUM_VOCAB_TILES", "2")
    request = _request()
    del request.metadata["num_vocab_tiles"]
    assert provider(request).provenance["num_vocab_tiles"] == 2
    request.metadata["num_vocab_tiles"] = 4
    assert provider(request).provenance["num_vocab_tiles"] == 4
