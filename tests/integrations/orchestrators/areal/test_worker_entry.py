# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Coverage for the stock-AReaL worker entry.

These tests run without AReaL: the RPC server is replaced by a recorder, which
is exactly the boundary this module owns -- it must strip its own flag, install
what the file says, and hand AReaL an argument vector it would have accepted
from the stock command.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from importlib import import_module
from importlib.util import find_spec
from types import ModuleType
from unittest.mock import Mock

import pytest

from rl_engine.integrations.common.state import clear_active_integration, get_active_integration
from rl_engine.integrations.orchestrators.areal import worker_entry
from rl_engine.integrations.orchestrators.areal.config import MODE_FIELD, READBACK_FIELD
from rl_engine.integrations.orchestrators.areal.install import PROVIDER_STRICT_ENV

WATCHED = (
    "RL_KERNEL_MODE",
    PROVIDER_STRICT_ENV,
    "RL_KERNEL_AREAL_MODE",
    "RL_KERNEL_ATTENTION_CASE",
    "RL_KERNEL_FFN_CASE",
    "RL_KERNEL_LOGP_CASE",
    "RL_KERNEL_READBACK_DIR",
)


@pytest.fixture(autouse=True)
def clean_state() -> Iterator[None]:
    import os

    saved = {name: os.environ.pop(name, None) for name in WATCHED}
    clear_active_integration("megatron")
    yield
    clear_active_integration("megatron")
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _write_config(tmp_path, payload: dict):
    path = tmp_path / "rlk-areal-config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_split_config_argument_accepts_the_long_form() -> None:
    path, remaining = worker_entry.split_config_argument(
        ["--experimental", "--rlk-config", "/tmp/x.json", "--role", "actor"]
    )

    assert path == "/tmp/x.json"
    assert remaining == ["--experimental", "--role", "actor"]


def test_split_config_argument_accepts_the_equals_form() -> None:
    path, remaining = worker_entry.split_config_argument(
        ["--rlk-config=/tmp/x.json", "--role", "actor"]
    )

    assert path == "/tmp/x.json"
    assert remaining == ["--role", "actor"]


def test_split_config_argument_without_the_flag_passes_everything_through() -> None:
    argv = ["--role", "actor", "--worker-index", "0"]

    assert worker_entry.split_config_argument(argv) == (None, argv)


def test_split_config_argument_rejects_a_missing_path() -> None:
    with pytest.raises(SystemExit, match="requires a path"):
        worker_entry.split_config_argument(["--rlk-config"])


def test_split_config_argument_rejects_repeats() -> None:
    with pytest.raises(SystemExit, match="more than once"):
        worker_entry.split_config_argument(["--rlk-config", "a.json", "--rlk-config", "b.json"])


def test_main_installs_before_serving_and_preserves_areal_arguments(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    strategy_module = "megatron.core.dist_checkpointing.strategies.torch"
    try:
        megatron_core = find_spec("megatron.core")
    except ModuleNotFoundError as exc:
        if exc.name not in {"megatron", "megatron.core"}:
            raise
        megatron_core = None
    if megatron_core is None:
        for package in (
            "megatron",
            "megatron.core",
            "megatron.core.dist_checkpointing",
            "megatron.core.dist_checkpointing.strategies",
        ):
            stub = ModuleType(package)
            stub.__path__ = []
            monkeypatch.setitem(sys.modules, package, stub)
        strategy = ModuleType(strategy_module)
        strategy.__dict__["_replace_sharded_keys_with_state_dict_keys"] = Mock()
        monkeypatch.setitem(sys.modules, strategy_module, strategy)
    else:
        strategy = import_module(strategy_module)

    config = _write_config(tmp_path, {MODE_FIELD: "observe", READBACK_FIELD: str(tmp_path)})
    served_argv: list[str] = []
    served: dict[str, str | None] = {}

    def runner() -> None:
        import os

        integration = get_active_integration("megatron")
        assert integration is not None
        cases = integration.readback()["plan"]["cases"]
        assert {name: case["case_id"] for name, case in cases.items()} == {
            "attention": "P/P",
            "ffn": "P/P",
            "logp": "P/P",
        }
        assert (
            getattr(
                strategy._replace_sharded_keys_with_state_dict_keys,
                "__rl_kernel_dcp_object_compatibility__",
                False,
            )
            is True
        )
        served_argv.extend(sys.argv)
        served["mode"] = os.getenv("RL_KERNEL_MODE")
        served["provider_strict"] = os.getenv(PROVIDER_STRICT_ENV)

    worker_entry.main(
        ["--rlk-config", str(config), "--role", "actor", "--worker-index", "0"],
        runner=runner,
    )

    assert served_argv[1:] == ["--role", "actor", "--worker-index", "0"]
    assert served["mode"] == "off"
    assert served["provider_strict"] == "0"


def test_main_forwards_the_strict_configuration(tmp_path, monkeypatch) -> None:
    """Strict cannot install here (no ``_C``, no Megatron), so the seam is the install call.

    What the entry must get right is that the parsed configuration reaches the
    installer unchanged and that the strict switches are published before AReaL
    is imported.
    """
    from rl_engine.integrations.orchestrators.areal import worker_entry as module
    from rl_engine.integrations.orchestrators.areal.install import export_runtime_environment

    seen: dict[str, object] = {}

    def recorder(config) -> None:
        seen["mode"] = config.mode
        export_runtime_environment(config)

    monkeypatch.setattr(module, "install_for_worker", recorder)
    config = _write_config(tmp_path, {MODE_FIELD: "strict", READBACK_FIELD: str(tmp_path)})

    served: list[str] = []
    module.main(
        ["--rlk-config", str(config), "--role", "actor"], runner=lambda: served.append("ran")
    )

    import os

    assert served == ["ran"]
    assert seen["mode"] == "strict"
    assert os.environ["RL_KERNEL_MODE"] == "strict"
    assert os.environ[PROVIDER_STRICT_ENV] == "1"


def test_main_without_a_config_warns_and_serves_stock(caplog) -> None:
    served: list[str] = []

    def runner() -> None:
        served.append("ran")

    with caplog.at_level("WARNING"):
        worker_entry.main(["--role", "actor"], runner=runner)

    assert served == ["ran"]
    assert "stock AReaL numerics" in caplog.text


def test_main_refuses_a_config_file_that_is_not_an_object(tmp_path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(SystemExit, match="must contain a JSON object"):
        worker_entry.main(["--rlk-config", str(path)], runner=lambda: None)


def test_main_rejects_an_unknown_mode_before_serving(tmp_path) -> None:
    config = _write_config(tmp_path, {MODE_FIELD: "relaxed", READBACK_FIELD: str(tmp_path)})

    with pytest.raises(ValueError, match="#872 task 2"):
        worker_entry.main(["--rlk-config", str(config)], runner=lambda: None)
