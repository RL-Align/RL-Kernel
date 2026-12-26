# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Row 28 tests. The ones with the pinned trainer need ``LTX2_REF``, as for row 25's tests."""

import hashlib
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from rl_engine.models.ltx.adapter_serialization import (
    fuse_lora,
    load_lora,
    save_lora,
    write_sidecar,
)
from rl_engine.models.ltx.evidence import AdapterIdentity
from rl_engine.models.ltx.lora_target_map import LoRALinear, add_lora
from tests.models.ltx.test_latent_flow_objective import ltx_ref, trainer_path  # noqa: F401

pytestmark = pytest.mark.unit
BASE = "a" * 64
TARGETS = ["transformer_blocks.0.attn1.to_q", "transformer_blocks.0.attn1.to_out.0"]
KEYS = [f"diffusion_model.{name}.lora_{x}.weight" for name in sorted(TARGETS) for x in "AB"]
# SHA-256 of the file that the pinned trainer writes for the factors of ``make_model``.
EXPORTS = {
    torch.bfloat16: "4228670b76f6d4eb22310e568de9da00abf540a3c317d67a9d8e91b2a67410dc",
    torch.float32: "d7c05773442e106b2931c54dc34bfbd6bbf9fc994d2d7ad9881c7d49d3af4954",
}
# SHA-256 of the sorted JSON object that gives each factor's ``TensorRecord`` digest.
DIGESTS = {
    torch.bfloat16: "83344269c19d69279de9b2bdeaa31d4be552de7501ba3e4598b8a4ced114506c",
    torch.float32: "7d487cdfda7f5c2a58d28c3a7074eea63c15aca88493689bee7eb4f7cd20d726",
}


def make_base():
    """Two targets and another projection."""
    attention = nn.ModuleDict({"to_q": nn.Linear(8, 4), "to_out": nn.Sequential(nn.Linear(4, 8))})
    model = nn.Module()
    model.proj_out = nn.Linear(8, 8)
    model.transformer_blocks = nn.ModuleList([nn.ModuleDict({"attn1": attention})])
    return fill(model).bfloat16()


def fill(model, bits=24):
    """Set the trainable parameters to multiples of ``2**-bits`` between -1 and 1."""
    rng = torch.Generator().manual_seed(0)
    for p in model.parameters():
        if p.requires_grad:
            p.data.copy_(torch.randint(1 - 2**bits, 2**bits, p.shape, generator=rng) / 2**bits)
    return model


def make_model(bits=24):
    """The base with an adapter. Only FP32 holds factors with 24 bits. Alpha / rank is 1.5."""
    model = make_base()
    add_lora(model, TARGETS, rank=2, alpha=3)
    return fill(model, bits)


@pytest.fixture(params=EXPORTS, ids=["bf16", "fp32"])
def dtype(request):
    return request.param


@pytest.fixture
def path(tmp_path, dtype):
    path = tmp_path / "weights.safetensors"
    save_lora(make_model().state_dict(), path, 2, 3, BASE, dtype)
    return path


def test_reload(path, dtype):
    """The file is the trainer's. A model gets its factors in FP32 and gives the same ``to_q``."""
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPORTS[dtype]
    model, exported = make_base(), make_model()
    adapter = load_lora(model, TARGETS, path, BASE)
    for name, p in exported.named_parameters():
        if ".lora_" in name:
            p.data = p.data.to(dtype).float()
    torch.testing.assert_close(model.state_dict(), exported.state_dict(), rtol=0, atol=0)
    tokens = torch.randn(2, 8, dtype=torch.bfloat16)
    layers = [m.get_submodule(TARGETS[0]) for m in (model, exported)]
    assert torch.equal(layers[0](tokens), layers[1](tokens))
    assert not torch.equal(layers[0](tokens), layers[0].base(tokens))
    assert adapter == AdapterIdentity(DIGESTS[dtype], BASE, "unmerged", 2, 3.0, strength=1.5)


def test_digest(tmp_path):
    """It covers the names and the dtype, but not the metadata."""
    path = tmp_path / "weights.safetensors"
    # Factors that are not contiguous give the same file, by default in BF16.
    strided = {name: x.t().contiguous().t() for name, x in make_model().state_dict().items()}
    save_lora(strided, path, 2, 3, BASE)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPORTS[torch.bfloat16]
    factors = load_file(path)
    variants = [
        ({name: x.float() for name, x in factors.items()}, None, False),
        ({name.replace("to_q", "to_v"): x for name, x in factors.items()}, None, False),
        (factors, {"reference_downscale_factor": "2"}, True),
    ]
    for variant, metadata, equal in variants:
        save_file(variant, path, metadata)
        write_sidecar(path, 2, 3, BASE)
        adapter = AdapterIdentity.from_json(path.with_suffix(".json").read_text())
        assert (adapter.sha256 == DIGESTS[torch.bfloat16]) == equal


def assert_unchanged(model):
    assert not any(isinstance(layer, LoRALinear) for layer in model.modules())
    assert all(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("change", [*KEYS, "base", "strength", "merge_mode"])
def test_stale_identity(path, change):
    """A08: another base, setting or factor is refused before the model changes."""
    model, sidecar = make_base(), path.with_suffix(".json")
    if change in KEYS:
        factors = load_file(path)
        save_file(factors | {change: factors[change] + 1}, path)
    elif change != "base":
        adapter = AdapterIdentity.from_json(sidecar.read_text())
        changed = {"strength": 1.0} if change == "strength" else {"merge_mode": "fused"}
        sidecar.write_text(replace(adapter, **changed).to_json())
    with pytest.raises(
        ValueError, match=r"^weights.safetensors: sidecar has Ada.*\), expected Ada"
    ):
        load_lora(model, TARGETS, path, "b" * 64 if change == "base" else BASE)
    assert_unchanged(model)


def test_missing_sidecar(path):
    path.with_suffix(".json").unlink()
    with pytest.raises(FileNotFoundError, match="weights.json"):
        load_lora(make_base(), TARGETS, path, BASE)


EXTRA = "diffusion_model.proj_out.lora_A.weight"


@pytest.mark.parametrize(
    "names",
    [KEYS[:1], KEYS, [EXTRA], [EXTRA, KEYS[0]]],
    ids=["missing", "all-missing", "extra", "both"],
)
def test_other_factors(path, names):
    """Missing and extra factors are refused before the model changes. Their digest is right."""
    model, factors = make_base(), load_file(path)
    for name in names:
        if factors.pop(name, None) is None:
            factors[name] = torch.zeros(2, 8)
    save_file(factors, path)
    write_sidecar(path, 2, 3, BASE)
    with pytest.raises(ValueError) as error:
        load_lora(model, TARGETS, path, BASE)
    assert_unchanged(model)
    assert str(error.value) == f"weights.safetensors has missing or extra factors: {names[:3]}"


def test_other_shape(path):
    """Also what a wrong rank in the sidecar gives."""
    write_sidecar(path, 3, 3, BASE)
    with pytest.raises(RuntimeError, match="size mismatch for .*to_q.lora_a.weight"):
        load_lora(make_base(), TARGETS, path, BASE)


def make_state(target, a, b):
    """The factors of a layer with one input, one output and rank 1."""
    return {f"{target}.lora_{x}.weight": torch.full((1, 1), float(v)) for x, v in zip("ab", (a, b))}


@pytest.mark.parametrize("base_dtype", [torch.bfloat16, torch.float32])
def test_fused_vector(tmp_path, base_dtype):
    """BF16 rounds the base, A, 1.5 B and the sum.

    One rounding at the end gives -2.515625, and so does a base that is not rounded first.
    """
    layer = nn.Linear(1, 1, bias=False, dtype=base_dtype)
    model = nn.ModuleDict({"attn1": nn.ModuleDict({"to_q": layer})})
    nn.init.constant_(layer.weight, -1 - 3 * 2**-9)
    path, state = tmp_path / "weights.safetensors", make_state("attn1.to_q", -1 - 2**-9, 1 + 2**-7)
    save_lora(state, path, 1, 1.5, BASE, torch.float32)
    load_lora(model, ["attn1.to_q"], path, BASE)
    fuse_lora(model)
    assert model["attn1"]["to_q"] is layer and layer.weight.dtype == base_dtype
    assert layer.weight.item() == -2.53125
    assert not any(p.requires_grad for p in model.parameters())


@pytest.mark.parametrize("bias", [False, True])
def test_unit_scale(tmp_path, bias):
    """Alpha equal to rank, on three layers of which two have a factor that is zero."""
    values = {"to_q": (2, 0), "to_k": (0, 3), "to_v": (2, 3)}
    path, base = tmp_path / "weights.safetensors", nn.ModuleDict()
    state = {}
    for name, factors in values.items():
        base[name] = nn.Linear(1, 1, bias=bias)
        nn.init.zeros_(base[name].weight)
        state |= make_state(name, *factors)
    save_lora(state, path, 1, 1, BASE)
    adapter = load_lora(base, [*values], path, BASE)
    loaded = {name: x for name, x in base.state_dict().items() if ".lora_" in name}
    torch.testing.assert_close(loaded, state, rtol=0, atol=0)
    fuse_lora(base)
    assert adapter.strength == 1 and [base[name].weight.item() for name in values] == [0, 0, 6]


def test_fused_targets():
    """BF16 holds these factors and deltas, so only the sums are rounded."""
    model, expected = make_model(bits=2), make_base().state_dict()
    for name in TARGETS:
        layer = model.get_submodule(name)
        delta = 1.5 * layer.lora_b.weight @ layer.lora_a.weight
        expected[f"{name}.weight"] = (layer.base.weight + delta).bfloat16()
    fuse_lora(model)
    torch.testing.assert_close(model.state_dict(), expected, rtol=0, atol=0)


def test_pinned_export(trainer_path, tmp_path, dtype):  # noqa: F811
    from ltx_trainer.checkpoint_manager import WEIGHTS_FILE, CheckpointManager
    from ltx_trainer.training_strategies.flexible.strategy import FlexibleStrategy

    lora = SimpleNamespace(rank=2, alpha=3, dropout=0, target_modules=["to_q", "to_out.0"])
    strategy = SimpleNamespace(
        config=SimpleNamespace(lora=lora, training_mode="lora"),
        accelerator=SimpleNamespace(
            distributed_type="NO",
            wait_for_everyone=lambda: None,
            get_state_dict=lambda model: None,
            unwrap_model=lambda model, keep_torch_compile: model,
        ),
        optimization=SimpleNamespace(schedulers={}),
        _checkpoint_metadata=dict,
    )
    model = fill(FlexibleStrategy._setup_lora(strategy, make_base()))
    strategy.models = SimpleNamespace(models={"transformer": model})
    payload = FlexibleStrategy.collect_checkpoint(strategy, include_optimizer=False)
    precision = str(dtype).removeprefix("torch.")
    folder = CheckpointManager(tmp_path, precision=precision, keep_last_n=1).write(
        step=1, payload=payload, rng={}, wandb_run_id=None, fingerprint={}, write_resume_state=False
    )
    exported = (folder / WEIGHTS_FILE).read_bytes()
    assert hashlib.sha256(exported).hexdigest() == EXPORTS[dtype]


@pytest.mark.parametrize("base_dtype", [torch.bfloat16, torch.float32])
def test_pinned_loader(trainer_path, path, tmp_path, base_dtype):  # noqa: F811
    """The official loader with strength alpha / rank gives the same weights."""
    from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP
    from ltx_core.loader.simple_builder import SimpleBuilder

    class Configurator:
        @staticmethod
        def from_metadata(metadata):
            return make_base()

    base = make_base().to(base_dtype)
    save_file(base.state_dict(), tmp_path / "base.safetensors")
    builder = SimpleBuilder(Configurator, (tmp_path / "base.safetensors",))
    builder = builder.lora((path,), 1.5, (LTXV_LORA_COMFY_RENAMING_MAP,))
    expected = builder.build(torch.device("cpu"), base_dtype).state_dict()
    load_lora(base, TARGETS, path, BASE)
    fuse_lora(base)
    torch.testing.assert_close(base.state_dict(), expected, rtol=0, atol=0)
