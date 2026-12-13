# SPDX-License-Identifier: Apache-2.0
import contextlib
import functools
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from rl_engine.integrations.engines.rollout.vllm import dsv41_indexer
from rl_engine.integrations.engines.rollout.vllm import dsv41_plugin as plugin
from rl_engine.models.deepseek_v41 import contract
from rl_engine.models.deepseek_v41.config import DeepSeekV41Config

pytest.importorskip("vllm")

FIXTURES = Path(__file__).parents[4] / "models/deepseek_v41/fixtures"
CONFIG = FIXTURES / "config.json"
PINNED_STACK = {
    "versions": dict(contract.STACK),
    "hip": contract.HIP_VERSION,
    "rccl": list(contract.RCCL_VERSION),
    "gpu_arch": "gfx942:sramecc+:xnack-",
}


def engine_config(root, **override):
    values = dict(
        enforce_eager=True,
        tp=1,
        dcp=1,
        pcp=1,
        pp=1,
        prefix=False,
        replay=False,
        spec=None,
        images=0,
        monokernel=False,
    )
    values.update(override)
    mm = SimpleNamespace(get_limit_per_prompt=lambda m: values["images"])
    return SimpleNamespace(
        model_config=SimpleNamespace(
            model=str(root), enforce_eager=values["enforce_eager"], multimodal_config=mm
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=values["tp"],
            decode_context_parallel_size=values["dcp"],
            prefill_context_parallel_size=values["pcp"],
            pipeline_parallel_size=values["pp"],
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=values["prefix"], swa_bounded_replay=values["replay"]
        ),
        speculative_config=values["spec"],
        kernel_config=SimpleNamespace(monokernel=values["monokernel"]),
    )


def served_dir(tmp_path, *, reduced=True):
    root = tmp_path / "model"
    root.mkdir()
    shutil.copy(CONFIG, root / "config.json")
    if not reduced:
        return root
    profile = DeepSeekV41Config.from_json(CONFIG).reduced_profile("4+4")
    (root / "reduced_profile.json").write_text(
        json.dumps({**profile.to_dict(), "fingerprint": profile.fingerprint})
    )
    keys = {f"layers.{i}.attn_norm.weight": "a.safetensors" for i in profile.layer_ids}
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": keys}))
    (root / "a.safetensors").write_bytes(b"x")
    info = {"bytes": 1, "tensor_keys": sorted(keys), "ranges": []}
    (root / "a.safetensors.complete.json").write_text(json.dumps(info))
    manifest = {"revision": contract.OFFICIAL_REVISION, "profile_fingerprint": profile.fingerprint}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


@pytest.fixture(autouse=True)
def pinned_stack(monkeypatch):
    monkeypatch.setattr(
        plugin, "preflight", functools.partial(plugin.preflight, stack=PINNED_STACK)
    )


def test_default_engine_has_every_feature_off(tmp_path):
    assert plugin.features_of(engine_config(tmp_path)) == dict.fromkeys(contract.FEATURES, False)


@pytest.mark.parametrize(
    "override,feature",
    [
        ({"enforce_eager": False}, "graph"),
        ({"tp": 2}, "tp"),
        ({"dcp": 2}, "cp"),
        ({"pcp": 2}, "cp"),
        ({"prefix": True}, "prefix_cache"),
        ({"replay": True}, "bounded_replay"),
        ({"spec": object()}, "dspark"),
        ({"images": 1}, "multimodal"),
    ],
)
def test_unsigned_engine_features_fail_closed(tmp_path, override, feature):
    root = served_dir(tmp_path)
    assert plugin.features_of(engine_config(root, **override))[feature]
    with pytest.raises(contract.ContractError, match=feature):
        plugin.check_engine(engine_config(root, **override))


@pytest.mark.parametrize("override", [{"pp": 2}, {"monokernel": True}])
def test_unsigned_engine_modes_rejected(tmp_path, override):
    with pytest.raises(contract.ContractError):
        plugin.check_engine(engine_config(served_dir(tmp_path), **override))


def test_reduced_directory_records_profile_and_fingerprints(tmp_path, monkeypatch):
    out = tmp_path / "prov"
    out.mkdir()
    monkeypatch.setenv(plugin.PROVENANCE_ENV, str(out))
    record = plugin.check_engine(engine_config(served_dir(tmp_path)))
    assert plugin.kept_layers(record) == {0, 1, 2, 3, 20, 21, 22, 24}
    assert record["fingerprints"]["engram"]
    assert len(list(out.glob("provenance-*.json"))) == 1


def test_full_directory_keeps_every_layer(tmp_path):
    record = plugin.check_engine(engine_config(served_dir(tmp_path, reduced=False)))
    assert plugin.kept_layers(record) is None


def test_make_layers_builds_only_profile_layers(tmp_path, monkeypatch):
    from vllm.model_executor.models.utils import PPMissingLayer

    root = served_dir(tmp_path)
    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: engine_config(root))
    entered = []

    @contextlib.contextmanager
    def fake_selection(cfg):
        entered.append(cfg)
        yield

    monkeypatch.setattr(dsv41_indexer, "stable_indexer_selection", fake_selection)

    def original(n, layer_fn, prefix):
        return 0, n, [layer_fn(prefix=f"{prefix}.{i}") for i in range(n)]

    built = []

    def layer_fn(prefix):
        built.append(int(prefix.rsplit(".", 1)[1]))
        return SimpleNamespace(prefix=prefix)

    _, end, layers = plugin._reduced_make_layers(original)(40, layer_fn, "model.layers")
    assert end == 40 and built == [0, 1, 2, 3, 20, 21, 22, 24]
    assert isinstance(layers[23], PPMissingLayer) and layers[24].prefix == "model.layers.24"
    assert len(entered) == 1


def test_forward_skips_absent_layers():
    from vllm.model_executor.models.utils import PPMissingLayer

    seen = []

    def original(self, layer_ids, *rest):
        seen.extend(layer_ids)

    model = SimpleNamespace(layers=[object(), PPMissingLayer(), object(), PPMissingLayer()])
    plugin._skip_absent(original)(model, range(0, 4))
    assert seen == [0, 2]


def test_plugin_metadata_is_discoverable(tmp_path, monkeypatch):
    import importlib.metadata as md

    plugin.write_plugin_metadata(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    names = {e.name: e.value for e in md.entry_points(group="vllm.general_plugins")}
    assert names["rlk_dsv41"] == f"{plugin.__name__}:register"


def test_register_is_inert_without_switch(monkeypatch):
    monkeypatch.delenv(plugin.ENV, raising=False)
    called = []
    monkeypatch.setattr(plugin, "install", lambda: called.append(1))
    plugin.register()
    assert called == []
