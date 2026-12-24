# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json
import multiprocessing
from collections import OrderedDict
from dataclasses import replace

import pytest
import torch
from safetensors import safe_open
from torch import nn

from rl_engine.models.sana_video25.adapter_serialization import load_lora, merge_lora, save_lora
from rl_engine.models.sana_video25.checkpoint_identity import BASE_WEIGHTS, CHECKPOINT, FILES
from rl_engine.models.sana_video25.evidence import ArtifactRef, tensor_digest
from rl_engine.models.sana_video25.lora_target_map import add_lora

pytestmark = pytest.mark.unit
BASE = ArtifactRef(BASE_WEIGHTS, CHECKPOINT["revision"], **FILES[BASE_WEIGHTS])
TARGETS = ["2", "10"]  # as blocks 2 and 10, which a safetensors file sorts the other way round
NAMES = ["2.lora_a.weight", "2.lora_b.weight", "10.lora_a.weight", "10.lora_b.weight"]
TOKENS = torch.randn(4, 512, generator=torch.Generator().manual_seed(0)).bfloat16()


def fill(model, bits):
    """Set the trainable parameters to multiples of ``2**-bits`` between -1 and 1."""
    rng = torch.Generator().manual_seed(0)
    for p in model.parameters():
        if p.requires_grad:
            p.data.copy_(torch.randint(1 - 2**bits, 2**bits, p.shape, generator=rng) / 2**bits)


def make_base():
    model = nn.Sequential(
        OrderedDict({"2": nn.Linear(512, 256), "10": nn.Linear(256, 8)})
    ).bfloat16()
    fill(model, bits=7)
    return model


@pytest.fixture
def model():
    """The base with an adapter. The factors have more bits than BF16 holds, and their product is
    exact in FP32, so the merged weights are the same on every machine."""
    model = make_base()
    add_lora(model, TARGETS, rank=3, alpha=2.5)
    fill(model, bits=10)
    return model


@pytest.fixture
def path(model, tmp_path):
    """The saved adapter."""
    path = tmp_path / "lora.safetensors"
    save_lora(model.state_dict(), path, 3, 2.5, BASE)
    return path


def reload(path):
    """Add the adapter to a fresh base, save it again and return the digest of an output."""
    model = make_base()
    rank, alpha = load_lora(model, TARGETS, path, BASE)
    save_lora(model.state_dict(), path.with_stem("again"), rank, alpha, BASE)
    return tensor_digest(model(TOKENS))


def test_reload(model, path):
    """A fresh process gets rank, alpha, the ordered factors and the output back byte for byte."""
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        assert pool.apply(reload, (path,)) == tensor_digest(model(TOKENS))
    manifest = path.with_suffix(".json").read_bytes()
    assert path.with_name("again.json").read_bytes() == manifest


@pytest.mark.parametrize(("alpha", "text"), [(2.5, "2.5"), (32, "32.0")])
def test_file_format(model, tmp_path, alpha, text):
    """Upstream's inference script reads two strings and the FP32 factors, the loader a manifest."""
    path, state = tmp_path / "lora.safetensors", model.state_dict()
    save_lora(state, path, 3, alpha, BASE)
    with safe_open(path, "pt") as file:
        assert file.metadata() == {"rank": "3", "alpha": text}
        digests = {name: tensor_digest(file.get_tensor(name)) for name in file.keys()}
    assert digests == {name: tensor_digest(state[name]) for name in NAMES}
    manifest = json.loads(path.with_suffix(".json").read_bytes())
    assert manifest["base"] == BASE.to_dict()
    inventory = [("rank", "3"), ("alpha", text), *((name, digests[name]) for name in NAMES)]
    assert list(manifest["adapter"].items()) == inventory


def test_other_base(path):
    """A08: another base is rejected before the file with the factors is opened."""
    path.unlink()
    with pytest.raises(ValueError, match="lora.safetensors was trained on"):
        load_lora(make_base(), TARGETS, path, replace(BASE, sha256="0" * 64))


def test_manifest_mismatch(path):
    """A08: a file that is not the one of its manifest is rejected, and the difference is named."""
    manifest = json.loads(path.with_suffix(".json").read_bytes())
    for name in ("alpha", "10.lora_b.weight"):
        changed = manifest | {"adapter": manifest["adapter"] | {name: "3.0"}}
        path.with_suffix(".json").write_text(json.dumps(changed))
        with pytest.raises(ValueError, match=rf"\['{name}'\] differ from the manifest"):
            load_lora(make_base(), TARGETS, path, BASE)


def test_invalid_factors(model, tmp_path):
    """A missing factor and one that is not FP32 are rejected, also when the manifest agrees."""
    path = tmp_path / "lora.safetensors"
    name = "2.lora_b.weight"
    state = model.state_dict()
    for changed_state in (
        {key: tensor for key, tensor in state.items() if key != name},
        state | {name: state[name].bfloat16()},
    ):
        save_lora(changed_state, path, 3, 2.5, BASE)
        with pytest.raises(ValueError, match=rf"missing \[\('{name}', torch.float32"):
            load_lora(make_base(), TARGETS, path, BASE)


def test_merge(model):
    """The digest comes from upstream's ``merge_lora``, which rounds the update and then the sum."""
    merge_lora(model)
    digests = {name: tensor_digest(p) for name, p in model.named_parameters()}
    assert list(digests) == ["2.weight", "2.bias", "10.weight", "10.bias"]
    assert hashlib.sha256(json.dumps(digests).encode()).hexdigest() == (
        "3fbcf9fc20e64dd6766fc7e13c2216ca9995a5ef34ec953d84139a4d4d85cb31"
    )
