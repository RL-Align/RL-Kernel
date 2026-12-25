# SPDX-License-Identifier: Apache-2.0
import pytest


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MUSE_TITAN_BACKEND", "reference")
    monkeypatch.delenv("RL_KERNEL_MUSE_READBACK_DIR", raising=False)
    monkeypatch.delenv("RL_KERNEL_MUSE_GEN2", raising=False)


@pytest.fixture(autouse=True)
def _unbind_miles_head():
    """Merged tree: each toy model binds track M's process-wide strict head (one per process by
    design); tests build many models, so each test starts and ends unbound."""
    import importlib.util

    name = "rl_engine.integrations.orchestrators.miles.hooks"
    if importlib.util.find_spec(name) is None:
        yield
        return
    import importlib

    hooks = importlib.import_module(name)
    hooks.STATE["model"] = None
    yield
    hooks.STATE["model"] = None


@pytest.fixture(scope="session")
def toy(tmp_path_factory):
    from tests.integrations.engines.train.torchtitan.titan_toy import toy_root

    return toy_root(tmp_path_factory)
