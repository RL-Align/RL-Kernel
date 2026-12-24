# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import json
import os

import pytest

from rl_engine.integrations.common.runtime import FrameworkOperatorIntegration
from rl_engine.integrations.orchestrators.miles.readback import audit_readbacks
from rl_engine.runtime.plan import IntegrationPlan


@pytest.mark.parametrize(
    ("case_id", "platform", "mode", "fallback_used", "diagnostic"),
    [
        ("R/P", "cuda", "compiled_hip_graph", False, "requires runtime_platform 'rocm'"),
        ("R/P", "cuda", "eager", 0, "provenance.fallback_used must be false"),
        ("P/P", "cpu", "compiled_cuda_graph", False, "requires runtime_platform 'cuda'"),
    ],
    ids=["cuda-hip", "typed-fallback", "cpu-cuda"],
)
def test_audit_reads_the_latest_execution(
    tmp_path, case_id, platform, mode, fallback_used, diagnostic
):
    def selected():
        return None

    selected.backend_id = "rlkernel.logp.test"
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(logp=case_id),
        rl_kernel_operators={"logp": selected},
        readback_dir=str(tmp_path),
    )
    provenance = {"runtime_platform": platform, "fallback_used": False}
    try:
        integration.record_installed_hook("logp", "Logp.forward")
        integration.record_execution("logp", selected, execution_provenance=provenance)
        [readback] = tmp_path.glob("*.json")
        before = json.loads(readback.read_bytes())["operators"]["logp"]
        assert before["call_count"] == 1
        assert audit_readbacks(tmp_path, expected_workers=1, require_execution=True).healthy

        integration.record_execution(
            "logp",
            selected,
            execution_mode=mode,
            execution_provenance={**provenance, "fallback_used": fallback_used},
        )
        record = json.loads(readback.read_bytes())["operators"]["logp"]
        report = audit_readbacks(tmp_path, expected_workers=1, require_execution=True)
        assert (record["call_count"], record["execution_mode"], report.healthy) == (2, mode, False)
        assert type(record["provenance"]["fallback_used"]) is type(fallback_used)
        assert record["provenance"]["fallback_used"] == fallback_used
        assert any(diagnostic in problem for problem in report.workers[0].problems)
    finally:
        integration.release_readback()


@pytest.mark.parametrize("problem", ["mixed-keys", "object"])
def test_audit_fails_closed_on_second_execution(tmp_path, problem):
    def selected():
        return None

    selected.backend_id = "rlkernel.logp.test"
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(logp="R/P"),
        rl_kernel_operators={"logp": selected},
        readback_dir=str(tmp_path),
    )
    provenance = {"runtime_platform": "cuda", "fallback_used": False}
    try:
        integration.record_installed_hook("logp", "Logp.forward")
        integration.record_execution(
            "logp",
            selected,
            execution_provenance={**provenance, "result": {"lane": "tp", "0": "rank"}},
        )
        [path] = tmp_path.glob("*.json")
        assert audit_readbacks(tmp_path, expected_workers=1, require_execution=True).healthy
        error = None
        try:
            integration.record_execution(
                "logp",
                selected,
                execution_mode="compiled_hip_graph" if problem == "mixed-keys" else "eager",
                execution_provenance={
                    **provenance,
                    "result": (
                        {"lane": "tp", 0: "rank"} if problem == "mixed-keys" else {"bad": object()}
                    ),
                },
            )
        except TypeError as exc:
            error = exc
        report = audit_readbacks(tmp_path, expected_workers=1, require_execution=True)
        payload = json.loads(path.read_bytes())
        assert not report.healthy, (error, payload)
        if problem == "mixed-keys":
            assert error is None
            latest = payload["operators"]["logp"]
            assert (latest["call_count"], latest["execution_mode"]) == (2, "compiled_hip_graph")
            diagnostic = "requires runtime_platform 'rocm'"
        else:
            assert isinstance(error, TypeError)
            diagnostic = "failed to persist readback"
        assert any(diagnostic in problem for problem in report.workers[0].problems)
    finally:
        integration.release_readback()


def test_audit_rejects_stale_execution_in_read_only_directory(tmp_path):
    def selected():
        return None

    selected.backend_id = "rlkernel.logp.test"
    integration = FrameworkOperatorIntegration(
        framework="megatron",
        target="training",
        plan=IntegrationPlan.from_case_ids(logp="R/P"),
        rl_kernel_operators={"logp": selected},
        readback_dir=str(tmp_path),
    )
    provenance = {"runtime_platform": "cuda", "fallback_used": False}
    try:
        integration.record_installed_hook("logp", "Logp.forward")
        integration.record_execution("logp", selected, execution_provenance=provenance)
        [path] = tmp_path.glob("*.json")
        peer = tmp_path / "megatron-training-99999999.json"
        healthy_payload = json.loads(path.read_bytes())
        assert healthy_payload["operators"]["logp"]["call_count"] == 1
        healthy_payload.pop("worker")
        peer.write_text(json.dumps(healthy_payload), encoding="utf-8")
        assert audit_readbacks(tmp_path, expected_workers=2, require_execution=True).healthy

        path.chmod(0o644)
        tmp_path.chmod(0o555)
        if os.access(tmp_path, os.W_OK):
            pytest.skip("requires enforced directory permissions")
        with pytest.raises(PermissionError) as failure:
            integration.record_execution(
                "logp",
                selected,
                execution_mode="compiled_hip_graph",
                execution_provenance=provenance,
            )

        report = audit_readbacks(tmp_path, expected_workers=2, require_execution=True)
        workers = {worker.path: worker for worker in report.workers}
        assert not report.healthy, (failure.value, path.read_text())
        assert workers[path].problems == ("readback persistence error: failed to persist readback",)
        assert not workers[path].cases
        assert not workers[peer].problems
        assert "workers disagree on the integration plan" not in report.problems
    finally:
        tmp_path.chmod(0o700)
        integration.release_readback()
