# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Stock-AReaL worker entry that installs RL-Kernel routes before serving.

AReaL's local scheduler starts every training worker from ``SchedulingSpec.cmd``
and appends its own arguments (``--experiment-name``, ``--role``,
``--worker-index`` and friends).  Replacing that command with this module is
therefore the one injection point that reaches training workers without patching
AReaL: it reads one explicit configuration file, installs the routes, and then
hands the untouched argument vector to AReaL's own RPC server.

The configuration travels as a path in the command line rather than through the
environment because AReaL builds a training worker's environment from a fixed
whitelist (``areal.infra.utils.launcher.get_env_vars``), so an exported variable
in the launcher does not reach the worker at all.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

from rl_engine.integrations.orchestrators.areal.bootstrap import STRICT_AT_START_ENV
from rl_engine.integrations.orchestrators.areal.config import MODE_FIELD, ArealConfig
from rl_engine.integrations.orchestrators.areal.install import install_from_config

#: Module AReaL runs by default as ``SchedulingSpec.cmd``.
DEFAULT_SERVER_MODULE = "areal.infra.rpc.rpc_server"

CONFIG_FLAG = "--rlk-config"

logger = logging.getLogger(__name__)


def split_config_argument(argv: Sequence[str]) -> tuple[str | None, list[str]]:
    """Separate the integration configuration path from AReaL's own arguments.

    Both ``--rlk-config PATH`` and ``--rlk-config=PATH`` are accepted; everything
    else is passed through untouched, in order, because AReaL's RPC server parses
    the remaining vector with argparse.
    """
    remaining: list[str] = []
    config_path: str | None = None
    index = 0
    values = list(argv)
    while index < len(values):
        value = values[index]
        if value == CONFIG_FLAG:
            index += 1
            if index >= len(values):
                raise SystemExit(f"{CONFIG_FLAG} requires a path")
            if config_path is not None:
                raise SystemExit(f"{CONFIG_FLAG} was given more than once")
            config_path = values[index]
        elif value.startswith(f"{CONFIG_FLAG}="):
            if config_path is not None:
                raise SystemExit(f"{CONFIG_FLAG} was given more than once")
            config_path = value.split("=", 1)[1]
        else:
            remaining.append(value)
        index += 1
    if config_path is not None and not config_path.strip():
        raise SystemExit(f"{CONFIG_FLAG} requires a path")
    return config_path, remaining


def load_config(path: str) -> ArealConfig:
    """Read the JSON document the launch wrapper writes next to the run config."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise SystemExit(f"{path} must contain a JSON object")
    if (
        os.environ.get(STRICT_AT_START_ENV) == "1"
        and str(payload.get(MODE_FIELD)).strip().lower() != "strict"
    ):
        raise SystemExit("strict worker requires an explicit strict adapter configuration")
    return ArealConfig.from_mapping(payload)


def install_for_worker(config: ArealConfig) -> Any:
    """Install the routes this worker is configured for, before AReaL imports Megatron."""
    return install_from_config(config)


def main(
    argv: Sequence[str] | None = None,
    *,
    server_module: str = DEFAULT_SERVER_MODULE,
    runner: Callable[[], Any] | None = None,
) -> None:
    """Install, then run AReaL's RPC server with the original argument vector."""
    values = list(sys.argv[1:] if argv is None else argv)
    config_path, remaining = split_config_argument(values)

    if config_path is None:
        if os.environ.get(STRICT_AT_START_ENV) == "1":
            raise SystemExit("strict worker requires --rlk-config")
        # Reachable only when a command line was written by hand: the launch
        # wrapper always adds the flag. Say so loudly instead of pretending the
        # worker is configured.
        logger.warning("%s was not given; this worker serves stock AReaL numerics", CONFIG_FLAG)
    else:
        config = load_config(config_path)
        logger.info("AReaL worker integration: mode=%s", config.mode)
        install_for_worker(config)

    if runner is None:
        module = importlib.import_module(server_module)
        runner = module.main

    sys.argv = [sys.argv[0], *remaining]
    runner()


if __name__ == "__main__":
    main()
