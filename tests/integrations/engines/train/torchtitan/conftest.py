# SPDX-License-Identifier: Apache-2.0
import pytest


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_MUSE_TITAN_BACKEND", "reference")
    monkeypatch.delenv("RL_KERNEL_MUSE_READBACK_DIR", raising=False)
    monkeypatch.delenv("RL_KERNEL_MUSE_GEN2", raising=False)


@pytest.fixture(scope="session")
def toy(tmp_path_factory):
    from tests.integrations.engines.train.torchtitan.titan_toy import toy_root

    return toy_root(tmp_path_factory)
