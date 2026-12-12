"""CPU contracts at the native AReaL 3b833a77 integration boundary."""

from __future__ import annotations

import inspect
import json
import sys
from importlib import metadata
from importlib.machinery import PathFinder
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
import yaml
from omegaconf import OmegaConf

from rl_engine.integrations.engines.train.megatron import operators
from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
from rl_engine.integrations.orchestrators.areal import backend as backend_module
from rl_engine.integrations.orchestrators.areal import install, launch, verify
from rl_engine.integrations.orchestrators.areal.backend import (
    AReaLNumericsBackend,
    ChunkedLMHeadAdapter,
)
from rl_engine.integrations.orchestrators.areal.config import ArealConfig

from .test_backend import (
    _default_areal_fn,
    _FakeChunkedOutput,
    _make_engine,
    _make_output_layer,
    _make_strict_integration,
    _make_tf_config,
)
from .test_verify import _payload, _write

if sys.version_info >= (3, 11):
    from tomllib import load as load_toml
else:
    from tomli import load as load_toml

ROOT = Path(__file__).resolve().parents[4]
GROUP = "areal.megatron_numerics_backends"
NAME = "rl_kernel"
ENTRY_POINT = "rl_engine.integrations.orchestrators.areal.backend:AReaLNumericsBackend"
ROUTES = ("attention", "ffn", "logp")
LAYOUT = {"RL_KERNEL_STRICT_CANONICAL_TP": "1", "RL_KERNEL_STRICT_CANONICAL_VOCAB_SIZE": "8"}


@pytest.fixture
def isolated_entry_point(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Shadow any RL-Kernel editable metadata, but keep normal module imports."""
    site = tmp_path / "site"
    dist_info = site / "RL_Kernel-0.0.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text("Name: RL-Kernel\nVersion: 0.0.0\n", encoding="utf-8")
    (dist_info / "entry_points.txt").write_text(f"[{GROUP}]\n{NAME} = {ENTRY_POINT}\n", "utf-8")
    monkeypatch.syspath_prepend(str(site))
    return site


def test_project_and_installed_metadata_register_numerics_backend() -> None:
    with (ROOT / "pyproject.toml").open("rb") as source:
        project = load_toml(source)["project"]

    assert project["entry-points"][GROUP][NAME] == ENTRY_POINT
    assert "pyyaml" in project["dependencies"]

    try:
        installed = metadata.distribution("RL-Kernel")
    except metadata.PackageNotFoundError:
        return
    source = json.loads(installed.read_text("direct_url.json") or "{}")
    entries = installed.entry_points.select(group=GROUP, name=NAME)
    if not source.get("dir_info", {}).get("editable") or source.get("url") == ROOT.as_uri():
        assert len(entries) == 1
    for entry in entries:
        assert entry.value == ENTRY_POINT
        assert entry.load() is AReaLNumericsBackend


def test_entry_point_loads_factory_and_copies_options(isolated_entry_point: Path) -> None:
    (entry,) = metadata.entry_points(group=GROUP, name=NAME)
    assert entry.dist is not None
    assert entry.dist.locate_file("") == isolated_entry_point
    factory = entry.load()
    assert factory is AReaLNumericsBackend

    options = {"rl_kernel_areal_mode": "off"}
    factory_options = dict(options)
    backend = factory(factory_options)
    assert all(
        callable(getattr(backend, hook))
        for hook in ("configure", "on_model_built", "lm_head_logprobs_fn")
    )
    factory_options["rl_kernel_areal_mode"] = "strict"
    assert backend.options == options


@pytest.fixture
def launcher_input(tmp_path: Path) -> Path:
    source = tmp_path / "input.yaml"
    source.write_text(
        """\
scheduler: {type: local}
actor:
  backend: megatron:d1p1t1
  kl_ctl: 0.1
  megatron: {}
  scheduling_spec:
    - {cmd: serve, env_vars: {USER_ENV: worker}}
    - {cmd: serve, env_vars: {USER_ENV: secondary}}
ref:
  backend: ${actor.backend}
  megatron: ${actor.megatron}
  scheduling_spec: ${actor.scheduling_spec}
rollout:
  backend: vllm:d1p1t1
  scheduling_spec: ${actor.scheduling_spec}
""",
        encoding="utf-8",
    )
    return source


def _prepare(source: Path, mode: str) -> tuple[Path, dict, launch.LaunchPlan]:
    readbacks = source.parent / "readbacks"
    plan = launch.prepare(
        areal_config=source,
        mode=mode,
        injection="native",
        script="train.py",
        work_dir=source.parent / "off-work" if mode == "off" else None,
        readback_dir=str(readbacks),
        real_vocab_size=4 if mode == "strict" else None,
        canonical_vocab_size=8 if mode == "strict" else None,
    )
    return readbacks, yaml.safe_load(plan.yaml_path.read_text(encoding="utf-8")), plan


@pytest.fixture
def cpu_orchestration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use CPU tensors; synthesize only the framework and CUDA provenance boundaries."""
    for name in ("RL_KERNEL_AREAL_MODE", *install.EXPORTED_ENVIRON):
        monkeypatch.setenv(name, "")
    monkeypatch.setattr(operators, "_require_nvidia_cuda", lambda *_args: None)
    monkeypatch.setattr(operators, "_device_name", lambda _tensor: "cuda")
    monkeypatch.setattr(
        backend_module,
        "strict_tp_lm_head_logits",
        lambda hidden, weight, bias, tp_group: F.linear(hidden, weight, bias),
    )


def _engine_parts(megatron: dict) -> tuple[SimpleNamespace, SimpleNamespace, Mock, SimpleNamespace]:
    tf_config = _make_tf_config(sequence_parallel=True, padded_vocab_size=8)
    rebuilt = _make_tf_config(padded_vocab_size=8)
    set_extra_args = Mock()
    engine = _make_engine(
        vocab_size=4,
        enable_chunked_logits=megatron.get("enable_chunked_logits", False),
        lm_head_loss_chunk_size=megatron.get("lm_head_loss_chunk_size"),
        set_extra_args=set_extra_args,
    )
    engine.bridge.config = rebuilt
    return engine, tf_config, set_extra_args, rebuilt


def _assert_forward_signature(adapter: ChunkedLMHeadAdapter, default_fn) -> None:
    def signature(function):
        return [
            (param.name, param.kind, param.default)
            for param in inspect.signature(function).parameters.values()
        ]

    assert signature(adapter) == signature(default_fn)


def _padded_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use four equiprobable real tokens for exact BF16 gradients across chunks."""
    hidden = torch.tensor(
        [[[1, 0], [2, 0]], [[3, 0], [4, 0]], [[5, 0], [6, 0]]], dtype=torch.bfloat16
    ).requires_grad_()
    weight = torch.tensor(
        [[0, 0], [0, 1], [0, 2], [0, 3], [-2, 0], [-1, 0], [1, 0], [2, 0]],
        dtype=torch.bfloat16,
    ).requires_grad_()
    return hidden, weight, torch.tensor([[2, 3], [3, 0], [1, 2]]), torch.tensor([0, 3, 5])


def _assert_cp_forward_and_backward(
    adapter: ChunkedLMHeadAdapter, layer: SimpleNamespace, chunk_size: int
) -> None:
    canonical_hidden = torch.tensor(
        [[1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 0], [7, 0], [8, 0]],
        dtype=torch.bfloat16,
    ).requires_grad_()
    canonical_labels = torch.tensor([2, 0, 1, 3, 0, 2, 1, 0])
    _, weight, _, _ = _padded_inputs()
    layer.weight = weight
    padded_hidden = torch.cat(
        (F.pad(canonical_hidden[:5], (0, 0, 0, 3)), F.pad(canonical_hidden[5:], (0, 0, 0, 5)))
    )
    padded_labels = torch.cat(
        (F.pad(canonical_labels[:5], (0, 3)), F.pad(canonical_labels[5:], (0, 5)))
    )
    rank0 = torch.tensor([[0, 8], [1, 9], [6, 14], [7, 15]])
    rank1 = torch.tensor([[2, 10], [3, 11], [4, 12], [5, 13]])

    def run_rank(indices: torch.Tensor) -> _FakeChunkedOutput:
        output = adapter(
            layer,
            padded_hidden[indices],
            weight,
            padded_labels[indices],
            temperature=1.0,
            chunk_size=chunk_size,
            logit_scale=1.0,
        )
        assert isinstance(output, _FakeChunkedOutput)
        assert tuple(tensor.shape for tensor in output) == ((8,),) * 6
        return _FakeChunkedOutput(
            *(tensor.reshape(4, 2).transpose(0, 1).flatten() for tensor in output)
        )

    def reassemble(outer: torch.Tensor, inner: torch.Tensor) -> torch.Tensor:
        return torch.cat((outer[:2], inner[:4], outer[2:6], inner[4:], outer[6:]))

    gathered = _FakeChunkedOutput(
        *(
            reassemble(outer, inner)
            for outer, inner in zip(run_rank(rank0), run_rank(rank1), strict=True)
        )
    )
    unpadded = _FakeChunkedOutput(*(torch.cat((tensor[:5], tensor[8:11])) for tensor in gathered))

    ref_hidden = canonical_hidden.detach().requires_grad_()
    ref_weight = weight.detach().requires_grad_()
    logits = F.linear(ref_hidden, ref_weight).float()
    log_probs = logits[:, :4].log_softmax(dim=-1)
    reference = (
        log_probs.gather(-1, canonical_labels[:, None]).squeeze(-1),
        -(log_probs * log_probs.exp()).sum(dim=-1),
        logits.amin(dim=-1),
        logits.amax(dim=-1),
        logits.mean(dim=-1),
        torch.linalg.vector_norm(logits, dim=-1),
    )
    for tensor, expected in zip(unpadded, reference, strict=True):
        torch.testing.assert_close(tensor, expected, atol=0, rtol=0)

    coefficients = torch.tensor([1, 2, 1, 3, 1, 2, 3, 1], dtype=torch.float32)
    (unpadded.logprobs * coefficients).sum().backward()
    (reference[0] * coefficients).sum().backward()
    assert ref_hidden.grad is not None and ref_hidden.grad.count_nonzero() > 0
    assert ref_weight.grad is not None and ref_weight.grad.count_nonzero() > 0
    torch.testing.assert_close(canonical_hidden.grad, ref_hidden.grad, atol=0, rtol=0)
    torch.testing.assert_close(weight.grad, ref_weight.grad, atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["strict", "observe", "off"])
def test_native_launcher_to_worker_readbacks(
    launcher_input: Path, mode: str, monkeypatch: pytest.MonkeyPatch, cpu_orchestration: None
) -> None:
    source = yaml.safe_load(launcher_input.read_text(encoding="utf-8"))
    if mode == "strict":
        source["actor"]["megatron"]["lm_head_loss_chunk_size"] = 2
        launcher_input.write_text(yaml.safe_dump(source), encoding="utf-8")
    readbacks, yaml_doc, plan = _prepare(launcher_input, mode)
    megatron = yaml_doc["actor"]["megatron"]
    assert yaml_doc["actor"]["scheduling_spec"] == source["actor"]["scheduling_spec"]
    resolved_source = OmegaConf.to_container(OmegaConf.create(source), resolve=True)
    resolved_output = OmegaConf.to_container(OmegaConf.create(yaml_doc), resolve=True)
    expected_ref = dict(resolved_source["ref"])
    if mode != "off":
        expected_ref["megatron"] = megatron
        assert yaml_doc["ref"]["megatron"] == megatron
    assert resolved_output["ref"] == expected_ref
    assert plan.rewritten_roles == (() if mode == "off" else ("actor", "ref", "rollout"))

    expected_options: dict[str, str | int] = {
        "rl_kernel_areal_mode": mode,
        "rl_kernel_readback_dir": str(readbacks),
    }
    if mode == "strict":
        expected_options.update(
            rl_kernel_canonical_tp=1, rl_kernel_canonical_vocab_size=8, rl_kernel_real_vocab_size=4
        )
    if mode == "off":
        assert resolved_output == resolved_source
    else:
        assert megatron["numerics_backend"] == NAME
        assert megatron["numerics_options"] == expected_options
        assert plan.environment["RL_KERNEL_VLLM_INTEGRATION"] == "1"
        assert yaml_doc["rollout"]["scheduling_spec"] == [
            {**spec, "env_vars": {**spec["env_vars"], **plan.environment}}
            for spec in source["actor"]["scheduling_spec"]
        ]

    if mode == "strict":
        assert megatron["enable_chunked_logits"] is True
        assert megatron["lm_head_loss_chunk_size"] == 2
        assert plan.environment["RL_KERNEL_VLLM_REAL_VOCAB_SIZE"] == "4"
        assert plan.environment["RL_KERNEL_VLLM_PADDED_VOCAB_SIZE"] == "8"
    else:
        assert "enable_chunked_logits" not in megatron
        assert "lm_head_loss_chunk_size" not in megatron
        assert "RL_KERNEL_VLLM_REAL_VOCAB_SIZE" not in plan.environment
        assert "RL_KERNEL_VLLM_PADDED_VOCAB_SIZE" not in plan.environment

    options = megatron.get("numerics_options", expected_options)
    config = ArealConfig.from_mapping(options)
    backend = AReaLNumericsBackend(options)
    engine, tf_config, bridge, rebuilt = _engine_parts(megatron)
    integration = (
        _make_strict_integration()
        if mode == "strict"
        else MegatronIntegration(config.plan, rl_kernel_operators={})
    )
    installer = Mock(return_value=integration)
    monkeypatch.setattr(install, "initialize_from_environment", installer)
    monkeypatch.setitem(sys.modules, "areal.models.mcore.registry", None)
    monkeypatch.setattr(backend_module, "_chunked_output_type", lambda: _FakeChunkedOutput)

    configured = backend.configure(engine, tf_config)
    layer = _make_output_layer(local_vocab=8, hidden_dim=2)
    backend.on_model_built(engine, [SimpleNamespace(output_layer=layer)])
    adapter = backend.lm_head_logprobs_fn(engine, _default_areal_fn)
    if mode != "strict":
        assert configured is tf_config
        assert adapter is None
        bridge.assert_not_called()
        if mode == "off":
            installer.assert_not_called()
        else:
            installer.assert_called_once_with(tf_config, patch_logp_output_layer=False)
        return

    assert configured is rebuilt
    bridge.assert_called_once_with(sequence_parallel=False)
    installer.assert_called_once_with(rebuilt, patch_logp_output_layer=False)
    assert isinstance(adapter, ChunkedLMHeadAdapter)
    _assert_cp_forward_and_backward(adapter, layer, megatron["lm_head_loss_chunk_size"])

    fake_route = Mock(return_value=None)
    fake_route.backend_id = "rlkernel.fake"
    fake_route.provenance = {"runtime_platform": "cuda"}
    for route in ("attention", "ffn"):
        integration.install_operator(route, fake_route)
        integration.execute(route, _default_areal_fn)
    assert integration.readback()["operators"]["logp"]["call_count"] == 8
    _write(readbacks, "vllm-rollout.json", _payload(target="rollout", layout=LAYOUT))
    verdict = verify.check_directory(readbacks, expected_routes=ROUTES, expected_layout=LAYOUT)
    assert verdict.failures() == []


def test_live_upstream_contract(
    launcher_input: Path,
    isolated_entry_point: Path,
    monkeypatch: pytest.MonkeyPatch,
    cpu_orchestration: None,
) -> None:
    areal_spec = find_spec("areal")
    api_spec = (
        PathFinder.find_spec("areal.api", areal_spec.submodule_search_locations)
        if areal_spec is not None and areal_spec.submodule_search_locations is not None
        else None
    )
    if api_spec is None or api_spec.submodule_search_locations is None:
        pytest.skip("AReaL API package is unavailable")
    if (
        PathFinder.find_spec("areal.api.numerics_backend", api_spec.submodule_search_locations)
        is None
    ):
        pytest.skip("installed AReaL does not provide areal.api.numerics_backend")
    pytest.importorskip("areal.api.numerics_backend")

    from areal.api.cli_args import MegatronEngineConfig
    from areal.engine import megatron_engine as upstream_engine
    from areal.engine.megatron_utils import numerics_backend as upstream
    from areal.models.mcore import registry
    from areal.models.mcore import vocab_parallel_head as head

    default_fn = head.chunked_lm_head_logprobs_entropy
    assert upstream.ENTRY_POINT_GROUP == GROUP
    assert upstream.load_numerics_backend(None) is None

    _, yaml_doc, _ = _prepare(launcher_input, "strict")
    megatron = yaml_doc["actor"]["megatron"]
    config = MegatronEngineConfig(**megatron)
    assert config.enable_chunked_logits is True
    assert config.lm_head_loss_chunk_size == 1024
    assert (
        config.numerics_options
        == ArealConfig.from_mapping(megatron["numerics_options"]).to_numerics_options()
    )

    backend = upstream.load_numerics_backend(config.numerics_backend, config.numerics_options)
    assert isinstance(backend, AReaLNumericsBackend)
    engine, tf_config, bridge, rebuilt = _engine_parts(megatron)
    engine.config.megatron = config
    monkeypatch.setattr(
        install, "initialize_from_environment", Mock(return_value=_make_strict_integration())
    )
    assert upstream.configure_tf_config(backend, engine, tf_config) is rebuilt
    bridge.assert_called_once_with(sequence_parallel=False)

    hidden, weight, _, offsets = _padded_inputs()
    input_ids = torch.tensor([1, 2, 3, 2, 3])
    labels = upstream_engine._padded_lm_head_labels(input_ids, offsets, hidden.shape[0])
    assert labels.tolist() == [[2, 3], [3, 0], [1, 2]]
    layer = _make_output_layer(local_vocab=8, hidden_dim=2)
    layer.weight = weight
    model = Mock(spec=registry.GPTModel, output_layer=layer)
    model.shared_embedding_or_output_weight.return_value = weight
    adapter = upstream.finalize_model(backend, engine, [model], default_fn)
    assert isinstance(adapter, ChunkedLMHeadAdapter)
    _assert_forward_signature(adapter, default_fn)

    output = adapter(
        layer, hidden, weight, labels, temperature=1.0, chunk_size=config.lm_head_loss_chunk_size
    )
    assert isinstance(output, head.ChunkedLMHeadOutput)
    repacked = upstream_engine._map_chunked_lm_head_output(
        output,
        lambda tensor: upstream_engine._repack_padded_lm_head_output(
            tensor, offsets, hidden.shape[0]
        ),
    )
    assert isinstance(repacked, head.ChunkedLMHeadOutput)
    assert len(repacked) == 6
    for tensor, original in zip(repacked, output, strict=True):
        torch.testing.assert_close(tensor, original[[0, 2, 4, 1, 3]], atol=0, rtol=0)
