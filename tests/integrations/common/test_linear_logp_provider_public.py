# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Public logprob provider routes and orchestrator configuration."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from inspect import signature
from math import log
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import rl_engine.integrations.common.linear_logp_provider as common_provider
import rl_engine.integrations.orchestrators.vime.providers.linear_logp_provider as vime_provider
from rl_engine.contracts.operators.logprob import LogprobContract
from rl_engine.integrations.common.linear_logp import LinearLogpWrapper

_VIME_PACKAGE = "rl_engine.integrations.orchestrators.vime"
_COMMON_PATH = "rl_engine.integrations.common.linear_logp_provider"
_REPO_ROOT = Path(__file__).resolve().parents[3]


def test_vime_provider_preserves_shared_provider_types():
    assert vime_provider.LinearLogpResult is common_provider.LinearLogpResult
    assert vime_provider.LinearLogpProviderUnavailable is (
        common_provider.LinearLogpProviderUnavailable
    )


def test_legacy_integrations_vime_path_keeps_the_vime_provider():
    import rl_engine.integrations.vime.linear_logp_provider as legacy_provider

    assert legacy_provider.provider is vime_provider.provider


def test_megatron_runtime_does_not_import_the_vime_package():
    code = (
        "import sys\n"
        "import rl_engine.integrations.engines.train.megatron.runtime\n"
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


def _ensure_megatron_logp_modules(monkeypatch):
    """Provide the Megatron LM-head class the logp patch needs on CPU CI."""

    if importlib.util.find_spec("megatron") is not None:
        return

    megatron = types.ModuleType("megatron")
    megatron.__path__ = []
    core = types.ModuleType("megatron.core")
    core.__path__ = []
    transformer = types.ModuleType("megatron.core.transformer")
    transformer.__path__ = []
    linear_cross_entropy = types.ModuleType("megatron.core.transformer.linear_cross_entropy")

    class LinearCrossEntropyModule:
        def forward(self, *args, **kwargs): ...

    linear_cross_entropy.LinearCrossEntropyModule = LinearCrossEntropyModule
    megatron.core = core
    core.transformer = transformer
    transformer.linear_cross_entropy = linear_cross_entropy
    for module in (megatron, core, transformer, linear_cross_entropy):
        monkeypatch.setitem(sys.modules, module.__name__, module)


def test_megatron_logp_hook_names_the_common_provider(monkeypatch):
    from rl_engine.integrations.common.state import clear_active_integration
    from rl_engine.integrations.orchestrators.miles.config import MilesConfig
    from rl_engine.integrations.orchestrators.miles.install import install_from_config
    from rl_engine.runtime.plan import IntegrationPlan

    _ensure_megatron_logp_modules(monkeypatch)
    clear_active_integration("megatron")
    try:
        plan = IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp="R/P")
        integration = install_from_config(
            MilesConfig(enabled=True, plan=plan, readback_dir=None),
            attention_classes=[],
            ffn_classes=[],
        )

        hook = integration.readback()["installed_hooks"]["logp"]
        assert f"{_COMMON_PATH}.provider" in hook
        assert "orchestrators.vime" not in hook
    finally:
        clear_active_integration("megatron")


def _install_logp_route(monkeypatch, case_id):
    """Install a native Megatron plan whose logp route is ``case_id``."""

    from rl_engine.integrations.orchestrators.miles.config import MilesConfig
    from rl_engine.integrations.orchestrators.miles.install import install_from_config
    from rl_engine.runtime.plan import IntegrationPlan

    _ensure_megatron_logp_modules(monkeypatch)
    return install_from_config(
        MilesConfig(
            enabled=True,
            plan=IntegrationPlan.from_case_ids(attention="P/P", ffn="P/P", logp=case_id),
            readback_dir=None,
        ),
        attention_classes=[],
        ffn_classes=[],
    )


def test_install_logp_route_never_patches_discovered_megatron_classes(monkeypatch):
    from rl_engine.integrations.common.state import clear_active_integration
    from rl_engine.integrations.engines.train.megatron import runtime as megatron_runtime

    class DiscoveredAttention:
        def forward(self, hidden):
            return hidden

    class DiscoveredFFN:
        def forward(self, hidden):
            return hidden

    # _install_logp_route must keep passing empty class lists so real Megatron
    # discovery never leaks class patches into logp-only installs.
    monkeypatch.setattr(
        megatron_runtime, "_discover_attention_classes", lambda: (DiscoveredAttention,)
    )
    monkeypatch.setattr(megatron_runtime, "_discover_ffn_classes", lambda: (DiscoveredFFN,))
    clear_active_integration("megatron")
    try:
        integration = _install_logp_route(monkeypatch, "R/P")
        hooks = integration.readback()["installed_hooks"]
    finally:
        clear_active_integration("megatron")

    assert set(hooks) == {"logp"}
    for cls in (DiscoveredAttention, DiscoveredFFN):
        assert not hasattr(cls, megatron_runtime._PATCH_MARKER)
        assert "forward" in vars(cls)


class _StructuralLinearLogp:
    backend_id = "rlkernel.test.linear_logp"
    provenance = {"actual_backend": "rlkernel.test.linear_logp"}

    def __call__(self, hidden, weight, target_ids, bias, **kwargs):
        del hidden, weight, bias, kwargs
        return torch.zeros(target_ids.shape[0])


def _structural_request(**overrides):
    values = {
        "context": types.SimpleNamespace(
            hidden=torch.zeros(2, 4),
            projection=types.SimpleNamespace(weight=torch.zeros(6, 4)),
            vocab_partition=types.SimpleNamespace(local_start=0, padded_size=6, real_size=5),
        ),
        "target_ids": torch.zeros(2, dtype=torch.long),
        "token_layout": types.SimpleNamespace(world_size=1, rank=0, layout="single"),
        "metadata": None,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


_LINEAR_LOGP_ENV_MODES = [None, "auto", "strict", "audit", "off", "bogus"]
_LINEAR_LOGP_FLAG_VALUES = [None, "0", "1"]
_LINEAR_LOGP_ENTRY_POINTS = ["common", "vime", "megatron"]
_LINEAR_LOGP_ENTRY_ROLES = {
    "common": "common_linear_logp",
    "vime": "vime_training_linear_logp",
    "megatron": "common_linear_logp",
}
_LINEAR_LOGP_STRICT_ERRORS = {
    "common": "missing structural context",
    "vime": "missing structural context",
    "megatron": "missing hidden/LM-head structural inputs",
}


def _expected_linear_logp_strict(mode, linear_flag, vime_flag):
    """Independent restatement of the committed-env precedence rule."""

    if mode == "bogus":
        return None  # every entry point must raise instead of deciding
    if mode in {"strict", "audit"}:
        return True
    if mode == "off":
        return False
    truthy = {"1", "true", "yes", "on"}
    if linear_flag is not None and linear_flag.strip():
        return linear_flag.strip().lower() in truthy
    if vime_flag is not None and vime_flag.strip():
        return vime_flag.strip().lower() in truthy
    return False


def _linear_logp_dense_request():
    return _structural_request(
        context=None,
        logits=torch.zeros(2, 6),
        metadata={"real_vocab_size": 5, "padded_vocab_size": 6, "num_vocab_tiles": 1},
    )


def _linear_logp_entry_point_strictness(entry_point, request):
    try:
        result = _run_linear_logp_entry_point(entry_point, request)
    except RuntimeError as error:
        assert _LINEAR_LOGP_STRICT_ERRORS[entry_point] in str(error)
        assert not isinstance(error, common_provider.LinearLogpProviderUnavailable)
        return "strict", None
    return "auto", result.provenance["execution"]["role"]


@pytest.mark.parametrize("entry_point", _LINEAR_LOGP_ENTRY_POINTS)
@pytest.mark.parametrize("vime_flag", _LINEAR_LOGP_FLAG_VALUES)
@pytest.mark.parametrize("linear_flag", _LINEAR_LOGP_FLAG_VALUES)
@pytest.mark.parametrize("mode", _LINEAR_LOGP_ENV_MODES)
def test_linear_logp_strictness_matrix_agrees_across_entry_points(
    monkeypatch, mode, linear_flag, vime_flag, entry_point
):
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    for name, value in (
        ("RL_KERNEL_MODE", mode),
        ("RL_KERNEL_LINEAR_LOGP_STRICT", linear_flag),
        ("VIME_RL_KERNEL_STRICT", vime_flag),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    if entry_point == "megatron":
        from rl_engine.integrations.engines.train.megatron import operators

        monkeypatch.setattr(operators, "_require_nvidia_cuda", lambda *_args: None)

    expected = _expected_linear_logp_strict(mode, linear_flag, vime_flag)
    if expected is None:
        with pytest.raises(RuntimeError, match="RL_KERNEL_MODE must be one of"):
            common_provider.linear_logp_strict_enabled()
        with pytest.raises(RuntimeError, match="RL_KERNEL_MODE must be one of"):
            _run_linear_logp_entry_point(entry_point, _linear_logp_dense_request())
        return

    # Direct resolver read and every provider entry point must agree.
    assert common_provider.linear_logp_strict_enabled() is expected
    verdict, role = _linear_logp_entry_point_strictness(entry_point, _linear_logp_dense_request())
    assert verdict == ("strict" if expected else "auto")
    if not expected:
        assert role == _LINEAR_LOGP_ENTRY_ROLES[entry_point]


@pytest.mark.parametrize("truthy", ["1", "true", "YES", "on"])
def test_linear_logp_strict_flag_accepts_policy_truthy_spellings(monkeypatch, truthy):
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.delenv("RL_KERNEL_MODE", raising=False)
    monkeypatch.delenv("VIME_RL_KERNEL_STRICT", raising=False)
    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", truthy)

    assert common_provider.linear_logp_strict_enabled() is True


@pytest.mark.parametrize("falsy", ["0", "false", "no", "off", "sometimes"])
def test_linear_logp_strict_flag_rejects_other_spellings_without_raising(monkeypatch, falsy):
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.delenv("RL_KERNEL_MODE", raising=False)
    monkeypatch.delenv("VIME_RL_KERNEL_STRICT", raising=False)
    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", falsy)

    # Matches the rl_engine.runtime.policy flag convention: unknown spellings
    # disable strictness instead of raising.
    assert common_provider.linear_logp_strict_enabled() is False


def test_deprecated_vime_flag_applies_only_without_the_linear_flag(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.delenv("RL_KERNEL_MODE", raising=False)
    monkeypatch.setenv("VIME_RL_KERNEL_STRICT", "1")

    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", "0")
    assert common_provider.linear_logp_strict_enabled() is False
    monkeypatch.delenv("RL_KERNEL_LINEAR_LOGP_STRICT")
    assert common_provider.linear_logp_strict_enabled() is True


def _assert_structural_identity(result, *, tp=1, cp=1, vocab):
    contract = result.provenance["contract"]
    fingerprint = LogprobContract.cross_rank_fingerprint_from_dict(contract)
    assert result.contract_id == f"linear_logp:tp={tp}:cp={cp}:vocab={vocab}:sha256={fingerprint}"


@pytest.mark.parametrize("metadata_mode", ["none", "absent", "null_tp"])
def test_structural_logp_accepts_a_request_without_metadata(metadata_mode):
    request = _structural_request()
    if metadata_mode == "absent":
        del request.metadata
    elif metadata_mode == "null_tp":
        request.metadata = {"tp_world_size": None, "tp_rank": None}

    result = common_provider._provider_impl(request, linear_logp=_StructuralLinearLogp())

    assert result.logp.shape == (2, 1)
    assert result.backend_id == "rlkernel.test.linear_logp"
    _assert_structural_identity(result, vocab=6)
    assert result.provenance["request"] == {
        "hidden_shape": [2, 4],
        "hidden_dtype": "float32",
        "target_shape": [2],
        "tp_world_size": 1,
        "tp_rank": 0,
        "cp_world_size": 1,
        "cp_rank": 0,
        "real_vocab_size": 5,
        "padded_vocab_size": 6,
    }


def test_structural_logp_without_a_tp_group_stays_local_in_a_distributed_worker(monkeypatch):
    def unexpected_world_call(*_args, **_kwargs):
        pytest.fail("TP=1 structural path must not query WORLD rank or world size")

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", unexpected_world_call)
    monkeypatch.setattr(torch.distributed, "get_world_size", unexpected_world_call)
    request = _structural_request()

    result = common_provider._provider_impl(request, linear_logp=_StructuralLinearLogp())

    _assert_structural_identity(result, vocab=6)


def test_reused_local_logits_without_tp_group_forbids_world_calls(monkeypatch):
    from rl_engine.backends.cuda.logprob import linear_logp as cuda_linear_logp

    def local_stats(logits, targets, vocab_start):
        assert vocab_start == 0
        values = logits.float()
        return values.gather(1, targets[:, None]).squeeze(1), values.logsumexp(dim=-1)

    request = _structural_request(
        logits=torch.tensor([[0.5, -0.5], [1.0, 0.0]], dtype=torch.bfloat16),
        metadata={"num_vocab_tiles": 1},
    )
    request.context.reuse_local_logits = True
    request.context.local_logits = request.logits
    request.context.projection.weight = torch.zeros(2, 4)
    request.context.vocab_partition = types.SimpleNamespace(
        local_start=0, padded_size=2, real_size=2
    )
    extension = types.SimpleNamespace(linear_logp_local_bf16_forward=local_stats)

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    with (
        patch.dict(os.environ, RL_KERNEL_LINEAR_LOGP_STRICT="1", RL_KERNEL_LOGP_CASE="R/P"),
        patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
        patch.object(torch.version, "hip", None),
        patch.object(cuda_linear_logp, "_C", extension),
        patch.object(cuda_linear_logp, "_EXT_AVAILABLE", True),
        _forbid_world_calls(),
    ):
        result = common_provider.provider(request)

    _assert_structural_identity(result, vocab=2)
    assert result.provenance["execution"]["lm_head_result_reused"] is True


def _score_reused_logits(request, group, hip_version=None):
    from rl_engine.backends.cuda.logprob import linear_logp as cuda_linear_logp

    get_rank, get_world_size = dist.get_rank, dist.get_world_size
    device_calls = []

    def rank(group=None):
        assert group is not None and group is request.tensor_parallel_group
        return get_rank(group)

    def world_size(group=None):
        assert group is not None and group is request.tensor_parallel_group
        return get_world_size(group)

    def unexpected_collective(*args, **kwargs):
        pytest.fail("TP=1 reused logits must not issue any collectives")

    def local_stats(logits, targets, vocab_start):
        assert logits.shape == (2, 2)
        assert vocab_start == 0
        device_calls.append(vocab_start)
        values = logits.float()
        return values.gather(1, targets[:, None]).squeeze(1), values.logsumexp(dim=-1)

    def rocm_stats(logits, targets, *, contract, **kwargs):
        assert torch.version.hip == "6.0"
        assert contract.sharding.tp_world_size == 1
        target_logits, lse = local_stats(logits, targets, 0)
        return target_logits - lse, lse

    extension = types.SimpleNamespace(linear_logp_local_bf16_forward=local_stats)
    rocm_op = types.SimpleNamespace(apply=rocm_stats, backend_id="rlkernel.test.rocm")
    with (
        patch.dict(os.environ, RL_KERNEL_LINEAR_LOGP_STRICT="1", RL_KERNEL_LOGP_CASE="R/P"),
        patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
        patch.object(cuda_linear_logp, "_C", extension),
        patch.object(cuda_linear_logp, "_EXT_AVAILABLE", True),
        patch.object(LinearLogpWrapper, "_resolve_rocm", lambda self: rocm_op),
        patch.object(dist, "get_rank", rank),
        patch.object(dist, "get_world_size", world_size),
        patch.object(dist, "all_gather", unexpected_collective),
        patch.object(dist, "all_gather_into_tensor", unexpected_collective),
        patch.object(dist, "all_reduce", unexpected_collective),
        _forbid_world_calls(),
    ):
        result = common_provider.provider(request)
    assert device_calls == [0]
    assert result.provenance["runtime_platform"] == ("cuda" if hip_version is None else "rocm")
    _assert_structural_identity(result, vocab=2)
    assert result.provenance["tp_group_present"] is (group is not None)
    assert result.provenance["execution"]["entropy"]["strict_lse_reused"]
    return result


@contextmanager
def _forbid_world_calls():
    world = dist.group.WORLD

    def guard(function):
        parameters = signature(function)

        def checked(*args, **kwargs):
            group = parameters.bind(*args, **kwargs).arguments.get("group")
            if group is None or group is world:
                pytest.fail(f"Unexpected WORLD call to dist.{function.__name__}")
            return function(*args, **kwargs)

        return checked

    names = (
        "get_world_size",
        "get_rank",
        "all_reduce",
        "all_reduce_coalesced",
        "all_gather",
        "all_gather_into_tensor",
        "all_gather_coalesced",
        "all_gather_object",
        "all_to_all",
        "all_to_all_single",
        "broadcast",
        "broadcast_object_list",
        "reduce",
        "reduce_scatter",
        "reduce_scatter_tensor",
        "gather",
        "gather_object",
        "scatter",
        "scatter_object_list",
        "barrier",
        "monitored_barrier",
        "_all_gather_base",
        "_reduce_scatter_base",
    )
    with ExitStack() as patches:
        for module in (dist, dist.distributed_c10d):
            for name in names:
                function = getattr(module, name, None)
                if function is not None:
                    patches.enter_context(patch.object(module, name, guard(function)))
        yield


def _check_dp_rank_entropy(rank, port, hip_version):
    timeout = timedelta(seconds=30)
    store = dist.TCPStore("127.0.0.1", port, is_master=False, timeout=timeout)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=timeout)
    monkeypatch = pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(torch.version, "hip", hip_version)
        singleton_groups = [dist.new_group([member]) for member in range(2)]
        for group in (None, singleton_groups[rank]):
            logits = torch.full((2, 2), float(rank), dtype=torch.bfloat16, requires_grad=True)
            request = _structural_request(
                logits=logits,
                tensor_parallel_group=group,
                with_entropy=True,
                metadata={"tp_world_size": 1, "tp_rank": 0, "num_vocab_tiles": 1},
            )
            request.context.local_logits = logits
            request.context.reuse_local_logits = True
            request.context.projection.weight = torch.zeros(2, 4)
            request.context.vocab_partition = types.SimpleNamespace(
                local_start=0, padded_size=2, real_size=2
            )
            metric = _score_reused_logits(request, group, hip_version)
            torch.testing.assert_close(metric.entropy, torch.full((2,), log(2)))
            torch.testing.assert_close(metric.logp, torch.full((2, 1), -log(2)))
            torch.testing.assert_close(logits, torch.full_like(logits, float(rank)))

            request.context.reuse_local_logits = False
            request.with_entropy_grad = True
            with (
                patch.dict(os.environ, RL_KERNEL_LINEAR_LOGP_STRICT="1", RL_KERNEL_LOGP_CASE="R/P"),
                patch.object(
                    common_provider, "_DEFAULT_STRICT_LINEAR_LOGP", _StructuralLinearLogp()
                ),
                _forbid_world_calls(),
            ):
                if hip_version is None:
                    structural = common_provider.provider(request)
                    _assert_structural_identity(structural, vocab=2)
                    assert not structural.provenance["execution"]["lm_head_result_reused"]
                    torch.testing.assert_close(structural.entropy, torch.full((2,), log(2)))
                    non_reuse = f"{structural.entropy[0]:.8f}"
                else:
                    with pytest.raises(
                        RuntimeError,
                        match="strict reusable LM-head logits require a from_local_logits provider",
                    ):
                        common_provider.provider(request)
                    non_reuse = "requires from_local_logits"

            request.context = None
            request.metadata.update(real_vocab_size=2, padded_vocab_size=2)
            with (
                patch.dict(os.environ, RL_KERNEL_LINEAR_LOGP_STRICT="0", RL_KERNEL_LOGP_CASE="R/P"),
                _forbid_world_calls(),
            ):
                dense = common_provider.provider(request)
            torch.testing.assert_close(dense.entropy, torch.full((2,), log(2)))
            torch.testing.assert_close(dense.logp, torch.full((2, 1), -log(2)))
            assert torch.version.hip == hip_version
            print(
                f"HIP {hip_version}, DP rank {rank}, "
                f"TP group {'implicit' if group is None else 'singleton'}: "
                f"reuse_lse={metric.entropy[0]:.8f}, dense={dense.entropy[0]:.8f}, "
                f"non_reuse={non_reuse}, WORLD calls=0",
                flush=True,
            )
    finally:
        monkeypatch.undo()
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
@pytest.mark.parametrize("hip_version", [None, "6.0"], ids=["mocked-cuda", "mocked-hip"])
def test_tp1_entropy_does_not_reduce_across_two_gloo_dp_ranks(hip_version):
    store = dist.TCPStore("127.0.0.1", 0, is_master=True, wait_for_workers=False)
    mp.spawn(_check_dp_rank_entropy, args=(store.port, hip_version), nprocs=2)


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="requires Gloo")
def test_reused_lse_world_guard_catches_c10d_world_size(monkeypatch):
    original = common_provider.provider

    def query_world_size(request):
        dist.distributed_c10d.get_world_size()
        return original(request)

    monkeypatch.setattr(common_provider, "provider", query_world_size)
    with pytest.raises(
        pytest.fail.Exception, match=r"Unexpected WORLD call to dist.get_world_size"
    ):
        _score_reused_logits(_structural_request(), None)


@pytest.mark.parametrize(
    "group",
    [object(), types.SimpleNamespace(rank=0, size=1)],
    ids=["missing-methods", "non-callable-methods"],
)
def test_logp_rejects_malformed_tp_group_interfaces_when_distributed_is_uninitialized(
    group, monkeypatch
):
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    request = _structural_request(
        tensor_parallel_group=group,
        logits=torch.zeros(2, 6),
        metadata={"real_vocab_size": 6, "padded_vocab_size": 6, "num_vocab_tiles": 1},
    )
    with pytest.raises(TypeError, match=r"callable rank\(\) and size\(\) methods"):
        common_provider._provider_impl(request, linear_logp=_StructuralLinearLogp())

    request.context = None
    with pytest.raises(TypeError, match=r"callable rank\(\) and size\(\) methods"):
        common_provider._contract_for_request(request)


def test_structural_provider_contract_identity_binds_real_vocab_size():
    request = _structural_request()
    first = common_provider._provider_impl(request, linear_logp=_StructuralLinearLogp())
    request.context.vocab_partition.real_size -= 1
    second = common_provider._provider_impl(request, linear_logp=_StructuralLinearLogp())

    assert first.contract_id != second.contract_id


def test_structural_logp_reports_tp_coordinates_from_the_group():
    group = types.SimpleNamespace(rank=lambda: 2, size=lambda: 4)
    request = _structural_request(tensor_parallel_group=group)
    request.context.vocab_partition = types.SimpleNamespace(
        local_start=12, local_size=6, padded_size=24, real_size=23
    )

    result = common_provider._provider_impl(request, linear_logp=_StructuralLinearLogp())

    _assert_structural_identity(result, tp=4, vocab=24)
    assert result.provenance["request"]["tp_world_size"] == 4
    assert result.provenance["request"]["tp_rank"] == 2


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tp_world_size", "1"),
        ("tp_world_size", 1.0),
        ("tp_world_size", True),
        ("tp_world_size", 0),
        ("tp_rank", "wrong"),
        ("tp_rank", False),
        ("tp_rank", -1),
        ("tp_rank", 1),
    ],
)
def test_logp_rejects_malformed_tp_coordinates_in_both_paths(field, value):
    metadata = {field: value}
    structural = _structural_request(metadata=metadata)
    dense = types.SimpleNamespace(
        logits=torch.zeros(2, 6),
        target_ids=structural.target_ids,
        token_layout=structural.token_layout,
        metadata=metadata,
    )

    with pytest.raises(ValueError, match=field):
        common_provider._provider_impl(structural, linear_logp=_StructuralLinearLogp())
    with pytest.raises(ValueError, match=field):
        common_provider._contract_for_request(dense)


def test_structural_logp_rejects_tp_metadata_disagreeing_with_the_group():
    group = types.SimpleNamespace(rank=lambda: 2, size=lambda: 4)
    request = _structural_request(tensor_parallel_group=group, metadata={"tp_rank": 1})

    with pytest.raises(common_provider.LinearLogpProviderUnavailable, match="TP group rank=2"):
        common_provider._provider_impl(request, linear_logp=_StructuralLinearLogp())


def test_structural_logp_rejects_non_mapping_metadata():
    request = _structural_request(metadata="not-a-mapping")

    with pytest.raises(common_provider.LinearLogpProviderUnavailable, match="mapping"):
        common_provider._provider_impl(request, linear_logp=_StructuralLinearLogp())


@pytest.mark.parametrize("layout_mode", ["none", "absent", "missing_fields"])
def test_structural_logp_requires_a_token_layout(layout_mode):
    request = _structural_request(token_layout=None)
    if layout_mode == "absent":
        del request.token_layout
    elif layout_mode == "missing_fields":
        request.token_layout = types.SimpleNamespace()

    with pytest.raises(common_provider.LinearLogpProviderUnavailable, match="token_layout"):
        common_provider._provider_impl(request, linear_logp=_StructuralLinearLogp())


@pytest.mark.parametrize("layout_mode", ["none", "absent"])
def test_dense_logp_contract_requires_a_token_layout(layout_mode):
    request = types.SimpleNamespace(
        logits=torch.zeros(2, 6),
        target_ids=torch.zeros(2, dtype=torch.long),
        token_layout=None,
        metadata=None,
    )
    if layout_mode == "absent":
        del request.token_layout

    with pytest.raises(common_provider.LinearLogpProviderUnavailable, match="token_layout"):
        common_provider._contract_for_request(request)


def test_provider_routes_through_the_active_plan_not_the_environment(monkeypatch):
    from rl_engine.integrations.common.state import clear_active_integration

    clear_active_integration("megatron")
    try:
        integration = _install_logp_route(monkeypatch, "R/P")
        monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "P/P")
        requests = []
        integration.install_operator("logp", lambda request: requests.append(request) or "logp")

        assert common_provider.provider("request") == "logp"
        assert requests == ["request"]
        assert integration.readback()["operators"]["logp"]["call_count"] == 1
    finally:
        clear_active_integration("megatron")


def test_provider_refuses_the_active_production_plan_over_the_environment(monkeypatch):
    from rl_engine.integrations.common.state import clear_active_integration

    clear_active_integration("megatron")
    try:
        _install_logp_route(monkeypatch, "P/P")
        monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/R")

        with pytest.raises(RuntimeError, match="must not be configured for a production"):
            common_provider.provider("request")
    finally:
        clear_active_integration("megatron")


def test_provider_without_an_active_integration_reads_the_environment(monkeypatch):
    from rl_engine.integrations.common.state import clear_active_integration, get_active_integration

    clear_active_integration("megatron")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "P/P")

    assert get_active_integration("megatron") is None
    with pytest.raises(RuntimeError, match="must not be configured for a production"):
        common_provider.provider("request")


@pytest.mark.parametrize(
    "module_path",
    ["rl_engine.integrations.common.linear_logp_provider"],
)
def test_common_provider_exposes_the_public_entry_points(module_path):
    module = __import__(module_path, fromlist=["provider"])

    for name in (
        "provider",
        "_provider_impl",
        "LinearLogpResult",
        "LinearLogpProviderUnavailable",
    ):
        assert hasattr(module, name), name


def test_common_provider_does_not_interpret_vime_temperature_metadata(monkeypatch):
    temperatures = []

    class ReuseLinearLogp(_StructuralLinearLogp):
        def from_local_logits(self, local_logits, target_ids, **kwargs):
            temperatures.append(kwargs["temperature"])
            return local_logits[:, 0]

    monkeypatch.setenv("RL_KERNEL_MODE", "strict")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.setattr(common_provider, "_DEFAULT_STRICT_LINEAR_LOGP", ReuseLinearLogp())
    request = _structural_request(temperature=0.7, metadata={"logits_are_temperature_scaled": True})
    request.context.reuse_local_logits = True
    request.context.local_logits = torch.zeros(2, 6)

    common_provider.provider(request)
    vime_provider.provider(request)

    assert temperatures == [0.7, None]
    assert request.temperature == 0.7
    assert request.metadata == {"logits_are_temperature_scaled": True}


def test_merge_tp_local_logp_local_only_supports_multiple_vocab_summaries(monkeypatch):
    from rl_engine.reference.logprob.linear_logp import _merge_tp_local_logp

    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    logits = torch.tensor(
        [
            [0.2, -0.4, 1.1, 0.0, -0.7, 0.5],
            [-0.3, 0.8, -0.1, 0.6, 0.2, -0.5],
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor([4, 1], dtype=torch.long)
    shard_bounds = ((0, 2), (2, 4), (4, 6))
    local_lses = []
    local_targets = []
    for start, end in shard_bounds:
        tile = logits[:, start:end]
        local_lses.append(torch.logsumexp(tile, dim=-1))
        owns = (targets >= start) & (targets < end)
        safe_idx = (targets - start).clamp(0, tile.size(1) - 1)
        picked = tile.gather(1, safe_idx.unsqueeze(1)).squeeze(1)
        local_targets.append(torch.where(owns, picked, torch.zeros_like(picked)))

    with _forbid_world_calls():
        logp, global_lse = _merge_tp_local_logp(
            torch.stack(local_lses, dim=0),
            torch.stack(local_targets, dim=0),
            tp_group=None,
            local_only=True,
        )

    expected_lse = torch.logsumexp(logits, dim=-1)
    expected_logp = logits.gather(1, targets.unsqueeze(1)).squeeze(1) - expected_lse
    torch.testing.assert_close(global_lse, expected_lse)
    torch.testing.assert_close(logp, expected_logp)


@pytest.mark.parametrize(
    ("tp_rank", "tp_world_size", "partition_fields", "match"),
    [
        (
            1,
            2,
            {"local_start": 0, "local_size": 6, "padded_size": 12, "real_size": 10},
            "rank-contiguous",
        ),
        (
            0,
            1,
            {"local_start": 0, "local_size": 5, "padded_size": 6, "real_size": 5},
            "rank-contiguous",
        ),
        (
            0,
            2,
            {"local_start": 0, "local_size": 6, "padded_size": 13, "real_size": 10},
            "cover padded_vocab_size",
        ),
        (
            0,
            2,
            {"local_start": 0, "local_size": 6, "padded_size": 10, "real_size": 10},
            "cover padded_vocab_size",
        ),
        (
            0,
            1,
            {"local_start": 0, "local_size": 6, "padded_size": 6, "real_size": 7},
            "real_vocab_size must not exceed padded_vocab_size",
        ),
        (
            0,
            1,
            {"local_start": True, "local_size": 6, "padded_size": 6, "real_size": 5},
            "local_start must be an integer",
        ),
    ],
)
def test_structural_logp_rejects_invalid_vocab_partition(
    tp_rank, tp_world_size, partition_fields, match
):
    group = types.SimpleNamespace(rank=lambda: tp_rank, size=lambda: tp_world_size)
    request = _structural_request(tensor_parallel_group=group)
    request.context.vocab_partition = types.SimpleNamespace(**partition_fields)

    with pytest.raises(common_provider.LinearLogpProviderUnavailable, match=match):
        common_provider._provider_impl(request, linear_logp=_StructuralLinearLogp())


def test_provider_strict_mode_reads_committed_env_during_install_transaction(monkeypatch):
    from rl_engine.integrations.common import state

    monkeypatch.setenv("RL_KERNEL_MODE", "auto")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", "0")
    monkeypatch.setenv("VIME_RL_KERNEL_STRICT", "0")
    dense_request = _structural_request(
        context=None,
        logits=torch.zeros(2, 6),
        metadata={"real_vocab_size": 5, "padded_vocab_size": 6, "num_vocab_tiles": 1},
    )

    publish = state.MegatronInstallTransaction.publish_environment
    observed = {}

    def publish_then_abort(tx):
        publish(tx)
        assert os.environ["RL_KERNEL_MODE"] == "strict"
        observed["helper_strict"] = common_provider.linear_logp_strict_enabled()
        observed["common_role"] = common_provider.provider(dense_request).provenance["execution"][
            "role"
        ]
        observed["vime_role"] = vime_provider.provider(dense_request).provenance["execution"][
            "role"
        ]
        raise RuntimeError("abort install")

    def execute_during_publish(request):
        with pytest.raises(RuntimeError, match="abort install"):
            with state.megatron_installation() as tx:
                tx.pending_env.update(
                    RL_KERNEL_MODE="strict",
                    RL_KERNEL_LINEAR_LOGP_STRICT="1",
                    VIME_RL_KERNEL_STRICT="1",
                )
        return original_impl(request)

    monkeypatch.setattr(state.MegatronInstallTransaction, "publish_environment", publish_then_abort)
    original_impl = common_provider._provider_impl
    with monkeypatch.context() as patch_ctx:
        patch_ctx.setattr(
            common_provider,
            "_provider_impl",
            lambda req, **kw: (
                original_impl(req, **kw)
                if state._STAGED is not None
                else execute_during_publish(req)
            ),
        )
        result = common_provider.provider(dense_request)

    assert result.provenance["execution"]["role"] == "common_linear_logp"
    assert observed == {
        "helper_strict": False,
        "common_role": "common_linear_logp",
        "vime_role": "vime_training_linear_logp",
    }
    assert os.environ["RL_KERNEL_MODE"] == "auto"
    assert state._STAGED is None


def test_structural_entropy_uses_reused_and_masked_local_logits(monkeypatch):
    class _ReusableStructuralLinearLogp(_StructuralLinearLogp):
        def from_local_logits(self, local_logits, target_ids, **_kwargs):
            return torch.log_softmax(local_logits[:, :5].float(), dim=-1)[
                torch.arange(target_ids.size(0)), target_ids
            ]

    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", "1")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.setattr(
        common_provider, "_DEFAULT_STRICT_LINEAR_LOGP", _ReusableStructuralLinearLogp()
    )

    unmasked_logits = torch.tensor(
        [[2.0, -1.0, 0.5, 0.0, 0.2, -0.3], [-0.5, 1.5, 0.1, -0.2, 0.4, 3.0]],
        dtype=torch.float32,
        requires_grad=True,
    )
    reused_request = _structural_request(
        logits=None,
        with_entropy=True,
        with_entropy_grad=True,
        temperature=0.7,
        metadata={"num_vocab_tiles": 2},
    )
    reused_request.context.reuse_local_logits = True
    reused_request.context.local_logits = unmasked_logits

    reused_result = common_provider.provider(reused_request)
    probs = torch.log_softmax((unmasked_logits[:, :5].float() / 0.7), dim=-1)
    expected_entropy = -(probs.exp() * probs).sum(dim=-1)
    torch.testing.assert_close(reused_result.entropy, expected_entropy)

    keep_mask = torch.tensor(
        [
            [True, False, True, False, False, False],
            [False, True, False, False, True, False],
        ]
    )
    masked_request = _structural_request(
        logits=unmasked_logits,
        target_ids=torch.tensor([0, 1]),
        with_entropy=True,
        with_entropy_grad=True,
        log_prob_keep_mask=keep_mask,
        temperature=0.7,
        metadata={"num_vocab_tiles": 2},
    )
    masked_result = common_provider.provider(masked_request)
    masked = unmasked_logits.masked_fill(~keep_mask, float("-inf"))
    masked_probs = torch.log_softmax((masked[:, :5].float() / 0.7), dim=-1)
    masked_log_gap = torch.where(
        torch.isfinite(masked[:, :5]),
        masked_probs,
        torch.zeros_like(masked_probs),
    )
    expected_masked_entropy = -(masked_probs.exp() * masked_log_gap).sum(dim=-1)
    torch.testing.assert_close(masked_result.entropy, expected_masked_entropy)


def test_metric_entropy_from_strict_lse_matches_across_tile_widths():
    logits = torch.randn(3, 13, dtype=torch.bfloat16)
    lse = torch.logsumexp(logits[:, :10].float(), dim=-1)
    log_probs = torch.log_softmax(logits[:, :10].float(), dim=-1)
    expected = -(log_probs.exp() * log_probs).sum(dim=-1)

    for tile_width in (None, 1, 3, 10):
        actual = common_provider._metric_entropy_from_strict_lse(
            logits,
            lse,
            vocab_start_index=0,
            real_vocab_size=10,
            tp_group=None,
            tile_width=tile_width,
        )
        torch.testing.assert_close(actual, expected)

    empty_rank = common_provider._metric_entropy_from_strict_lse(
        logits,
        lse,
        vocab_start_index=10,
        real_vocab_size=10,
        tp_group=None,
        tile_width=3,
    )
    torch.testing.assert_close(empty_rank, torch.zeros(3, dtype=torch.float32))


def test_provider_with_active_integration_propagates_unavailable_in_auto_mode(monkeypatch):
    from rl_engine.integrations.common.state import clear_active_integration, set_active_integration
    from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
    from rl_engine.integrations.engines.train.megatron.operators import MegatronLogpOperator
    from rl_engine.runtime.plan import IntegrationPlan

    monkeypatch.setenv("RL_KERNEL_MODE", "auto")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", "0")
    integration = MegatronIntegration(
        IntegrationPlan.from_case_ids(logp="R/P"),
        rl_kernel_operators={
            "logp": MegatronLogpOperator(
                common_provider._provider_impl,
                linear_logp=_StructuralLinearLogp(),
            )
        },
    )
    monkeypatch.setattr(
        "rl_engine.integrations.engines.train.megatron.operators._require_nvidia_cuda",
        lambda *_args: None,
    )
    bad_dense_request = _structural_request(
        context=None,
        logits=torch.zeros(2, 6),
        metadata={},
    )

    clear_active_integration("megatron")
    set_active_integration("megatron", integration)
    try:
        with pytest.raises(common_provider.LinearLogpProviderUnavailable, match="real_vocab_size"):
            common_provider.provider(bad_dense_request)
    finally:
        clear_active_integration("megatron")


def _run_linear_logp_entry_point(entry_point, request):
    if entry_point == "common":
        return common_provider.provider(request)
    if entry_point == "vime":
        return vime_provider.provider(request)
    from rl_engine.integrations.engines.train.megatron.operators import MegatronLogpOperator

    operator = MegatronLogpOperator(
        common_provider._provider_impl,
        linear_logp=_StructuralLinearLogp(),
    )
    return operator(request)


@pytest.mark.parametrize("entry_point", ["common", "vime", "megatron"])
def test_strict_entropy_without_logits_fails_closed_on_every_entry_point(monkeypatch, entry_point):
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.delenv("RL_KERNEL_MODE", raising=False)
    monkeypatch.delenv("RL_KERNEL_LINEAR_LOGP_STRICT", raising=False)
    monkeypatch.delenv("VIME_RL_KERNEL_STRICT", raising=False)
    if entry_point == "vime":
        monkeypatch.setenv("VIME_RL_KERNEL_STRICT", "1")
    else:
        monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", "1")
    monkeypatch.setattr(common_provider, "_DEFAULT_STRICT_LINEAR_LOGP", _StructuralLinearLogp())
    from rl_engine.integrations.engines.train.megatron import operators

    monkeypatch.setattr(operators, "_require_nvidia_cuda", lambda *_args: None)
    request = _structural_request(
        logits=None,
        with_entropy=True,
        with_entropy_grad=True,
        metadata={"num_vocab_tiles": 1},
    )

    # The request carries neither reusable local_logits nor supplied request.logits:
    # strict mode must refuse to run the untracked eager LM-head GEMM for entropy.
    with pytest.raises(RuntimeError, match="strict entropy requires materialized") as info:
        _run_linear_logp_entry_point(entry_point, request)
    assert not isinstance(info.value, common_provider.LinearLogpProviderUnavailable)


def test_strict_entropy_accepts_supplied_request_logits(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", "1")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.setattr(common_provider, "_DEFAULT_STRICT_LINEAR_LOGP", _StructuralLinearLogp())
    request = _structural_request(
        logits=torch.randn(2, 6, requires_grad=True),
        with_entropy=True,
        with_entropy_grad=True,
        metadata={"num_vocab_tiles": 1},
    )

    result = common_provider.provider(request)

    entropy_provenance = result.provenance["execution"]["entropy"]
    assert entropy_provenance["entropy_logits_source"] == "request_logits"
    assert entropy_provenance["strict_entropy_logits"] is True
    # The strict gradient path stays attached to the caller's supplied logits.
    result.entropy.sum().backward()
    assert request.logits.grad is not None


def test_non_strict_hidden_entropy_labels_eager_provenance(monkeypatch):
    request = _structural_request(
        logits=None,
        with_entropy=True,
        with_entropy_grad=False,
        metadata={"num_vocab_tiles": 1},
    )

    result = common_provider._provider_impl(
        request, linear_logp=_StructuralLinearLogp(), strict=False
    )

    entropy_provenance = result.provenance["execution"]["entropy"]
    assert entropy_provenance["entropy_logits_source"] == "eager_f.linear"
    assert entropy_provenance["strict_entropy_logits"] is False
    assert entropy_provenance["logits_materialized"] is True


def test_non_strict_tp2_hidden_entropy_grad_requests_caller_fallback():
    group = types.SimpleNamespace(rank=lambda: 0, size=lambda: 2)
    request = _structural_request(
        logits=None,
        with_entropy=True,
        with_entropy_grad=True,
        tensor_parallel_group=group,
        metadata={"num_vocab_tiles": 1},
    )
    request.context.vocab_partition = types.SimpleNamespace(
        local_start=0, local_size=6, padded_size=12, real_size=10
    )

    # Eager F.linear backward misses the TP all-reduce, so the structural provider
    # must hand the request back to the caller's native provider in auto mode.
    with pytest.raises(common_provider.LinearLogpProviderUnavailable, match="TP all-reduce"):
        common_provider._provider_impl(request, linear_logp=_StructuralLinearLogp(), strict=False)


@pytest.mark.parametrize("temperature", [0.0, -0.5], ids=["zero", "negative"])
def test_strict_entropy_rejects_non_positive_scalar_temperature(monkeypatch, temperature):
    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", "1")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.setattr(common_provider, "_DEFAULT_STRICT_LINEAR_LOGP", _StructuralLinearLogp())
    request = _structural_request(
        logits=torch.randn(2, 6, requires_grad=True),
        with_entropy=True,
        with_entropy_grad=True,
        temperature=temperature,
        metadata={"num_vocab_tiles": 1},
    )

    with pytest.raises(RuntimeError, match="temperature > 0"):
        common_provider.provider(request)


def test_strict_entropy_rejects_a_non_positive_tensor_temperature(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", "1")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.setattr(common_provider, "_DEFAULT_STRICT_LINEAR_LOGP", _StructuralLinearLogp())
    request = _structural_request(
        logits=torch.randn(2, 6, requires_grad=True),
        with_entropy=True,
        with_entropy_grad=True,
        temperature=torch.tensor([0.5, 0.0]),
        metadata={"num_vocab_tiles": 1},
    )

    with pytest.raises(RuntimeError, match="temperature > 0"):
        common_provider.provider(request)


def test_non_strict_entropy_rejects_non_positive_temperature_with_value_error(monkeypatch):
    request = _structural_request(
        logits=torch.randn(2, 6),
        with_entropy=True,
        with_entropy_grad=False,
        temperature=0.0,
        metadata={"num_vocab_tiles": 1},
    )

    with pytest.raises(ValueError, match="temperature > 0"):
        common_provider._provider_impl(request, linear_logp=_StructuralLinearLogp(), strict=False)


def test_strict_entropy_broadcasts_a_1d_tensor_temperature(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", "1")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.setattr(common_provider, "_DEFAULT_STRICT_LINEAR_LOGP", _StructuralLinearLogp())
    logits = torch.randn(2, 6)
    request = _structural_request(
        logits=logits,
        with_entropy=True,
        with_entropy_grad=False,
        temperature=torch.tensor([0.5, 2.0]),
        metadata={"num_vocab_tiles": 1},
    )

    result = common_provider.provider(request)

    scale = torch.tensor([0.5, 2.0]).reshape(-1, 1)
    probs = torch.log_softmax((logits.float() / scale)[:, :5], dim=-1)
    expected = -(probs.exp() * probs).sum(dim=-1)
    torch.testing.assert_close(result.entropy, expected)


@pytest.mark.parametrize(
    "logits",
    [
        torch.randn(3, 6, requires_grad=True),
        torch.randn(2, 6, dtype=torch.float64, requires_grad=True),
    ],
    ids=["wrong-shape", "wrong-dtype"],
)
def test_supplied_entropy_logits_contract_violations_fail_closed(monkeypatch, logits):
    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", "1")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.setattr(common_provider, "_DEFAULT_STRICT_LINEAR_LOGP", _StructuralLinearLogp())
    request = _structural_request(
        logits=logits,
        with_entropy=True,
        with_entropy_grad=True,
        metadata={"num_vocab_tiles": 1},
    )

    with pytest.raises(RuntimeError, match="supplied request.logits") as info:
        common_provider.provider(request)
    assert not isinstance(info.value, common_provider.LinearLogpProviderUnavailable)


def test_strict_detached_supplied_entropy_logits_fail_closed(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", "1")
    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.setattr(common_provider, "_DEFAULT_STRICT_LINEAR_LOGP", _StructuralLinearLogp())
    request = _structural_request(
        logits=torch.randn(2, 6),
        with_entropy=True,
        with_entropy_grad=True,
        metadata={"num_vocab_tiles": 1},
    )

    with pytest.raises(RuntimeError, match="requires_grad=True") as info:
        common_provider.provider(request)
    assert not isinstance(info.value, common_provider.LinearLogpProviderUnavailable)


def test_non_strict_detached_supplied_entropy_logits_stay_unavailable(monkeypatch):
    request = _structural_request(
        logits=torch.randn(2, 6),
        with_entropy=True,
        with_entropy_grad=True,
        metadata={"num_vocab_tiles": 1},
    )

    with pytest.raises(common_provider.LinearLogpProviderUnavailable, match="requires_grad"):
        common_provider._provider_impl(request, linear_logp=_StructuralLinearLogp(), strict=False)


def test_empty_rl_kernel_mode_raises_on_the_resolver_and_policy(monkeypatch):
    from rl_engine.runtime import policy as runtime_policy

    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.delenv("RL_KERNEL_LINEAR_LOGP_STRICT", raising=False)
    monkeypatch.delenv("VIME_RL_KERNEL_STRICT", raising=False)
    monkeypatch.setenv("RL_KERNEL_MODE", "")

    with pytest.raises(RuntimeError, match="RL_KERNEL_MODE must be one of"):
        common_provider.linear_logp_strict_enabled()
    with pytest.raises(RuntimeError, match="RL_KERNEL_MODE must be one of"):
        runtime_policy.strict_contract_enabled()


def test_unrecognized_linear_logp_strict_flag_disables_strictness_consistently(monkeypatch):
    from rl_engine.runtime import policy as runtime_policy

    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.delenv("RL_KERNEL_MODE", raising=False)
    monkeypatch.delenv("VIME_RL_KERNEL_STRICT", raising=False)
    monkeypatch.setenv("RL_KERNEL_LINEAR_LOGP_STRICT", "bogus")

    assert common_provider.linear_logp_strict_enabled() is False
    assert runtime_policy.strict_contract_enabled() is False


@pytest.mark.parametrize("mode", ["strict", "audit", "auto", "off", None])
@pytest.mark.parametrize(
    ("linear_flag", "vime_flag"),
    [(None, None), ("1", None), ("0", "1"), (None, "0")],
)
def test_policy_strict_contract_delegates_to_the_linear_logp_resolver(
    monkeypatch, mode, linear_flag, vime_flag
):
    from rl_engine.runtime import policy as runtime_policy

    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    for name, value in (
        ("RL_KERNEL_MODE", mode),
        ("RL_KERNEL_LINEAR_LOGP_STRICT", linear_flag),
        ("VIME_RL_KERNEL_STRICT", vime_flag),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    assert runtime_policy.strict_contract_enabled() is common_provider.linear_logp_strict_enabled()


def test_megatron_operator_provenance_reflects_materialized_entropy(monkeypatch):
    from rl_engine.integrations.engines.train.megatron import operators
    from rl_engine.integrations.engines.train.megatron.operators import MegatronLogpOperator

    monkeypatch.setenv("RL_KERNEL_LOGP_CASE", "R/P")
    monkeypatch.delenv("RL_KERNEL_MODE", raising=False)
    monkeypatch.delenv("RL_KERNEL_LINEAR_LOGP_STRICT", raising=False)
    monkeypatch.delenv("VIME_RL_KERNEL_STRICT", raising=False)
    monkeypatch.setattr(operators, "_require_nvidia_cuda", lambda *_args: None)
    operator = MegatronLogpOperator(
        common_provider._provider_impl,
        linear_logp=_StructuralLinearLogp(),
    )
    request = _structural_request(
        logits=torch.randn(2, 6),
        with_entropy=True,
        with_entropy_grad=False,
        metadata={"num_vocab_tiles": 1},
    )

    result = operator(request)

    assert result.provenance["execution"]["logits_materialized"] is True
    assert operator.provenance["logits_materialized"] is True
    assert operator.provenance["provider"]["execution"]["logits_materialized"] is True


def test_metric_entropy_tile_width_env_fallback_and_explicit_metadata(monkeypatch):
    monkeypatch.delenv("RL_KERNEL_LOGPROB_NUM_VOCAB_TILES", raising=False)

    assert common_provider._metric_entropy_tile_width({}, 12) is None
    assert common_provider._metric_entropy_tile_width({"num_vocab_tiles": 6}, 12) == 2
    # Explicit metadata None must not shadow the environment variable.
    assert common_provider._metric_entropy_tile_width({"num_vocab_tiles": None}, 12) is None
    monkeypatch.setenv("RL_KERNEL_LOGPROB_NUM_VOCAB_TILES", "4")
    assert common_provider._metric_entropy_tile_width({"num_vocab_tiles": None}, 12) == 3
