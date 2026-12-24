# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json
from pathlib import Path
from pickle import UnpicklingError

import pytest
import torch

from rl_engine.models.wan.causal_checkpoint_identity import (
    PINS,
    base_tensors,
    load_weights,
    weights_digest,
)

pytestmark = pytest.mark.unit

ENTRY = "generator_ema"
QUERY, HEAD = "model.blocks.29.self_attn.q.weight", "model.head.modulation"


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def test_release_pins():
    """The pins are unchanged since they were compared with GitHub and Hugging Face."""
    assert json_digest(PINS) == "82433e2c1a46d8b3451860bb2e99496da053f8bc5f313a27dfad228fc4b4c249"


def test_base_tensors():
    """The digest uses the names and shapes of Self-Forcing and the rename table of Diffusers."""
    assert (
        json_digest(base_tensors("model."))
        == "72750bc8e20d67699d47931bf07b7ea23d0a282bec53eabe30a7f8d2332ca6a5"
    )


@pytest.fixture
def tensors(monkeypatch):
    """Every tensor of the checkpoint, with two values per axis."""
    table = PINS["base"]["tensors"].items()
    small = {name: (base_name, [2] * len(shape)) for name, (base_name, shape) in table}
    monkeypatch.setitem(PINS["base"], "tensors", small)
    generator = torch.Generator().manual_seed(1)
    return {
        name: torch.randn(shape, generator=generator)
        for name, (_, shape) in base_tensors("model.").items()
    }


def save_pinned(root, monkeypatch, entries):
    """Write a checkpoint file, pin it as ``small`` and return its path."""
    path = root / "small.pt"
    torch.save(entries, path)
    content = path.read_bytes()
    pin = {"size": len(content), "sha256": hashlib.sha256(content).hexdigest()}
    released = PINS["checkpoints"]["self_forcing_dmd"]
    monkeypatch.setitem(PINS["checkpoints"], "small", released | pin)
    return path


def test_ema_weights(tmp_path, monkeypatch, tensors):
    """The EMA weights load in BF16 under the base names, also next to the other weights."""
    others = {name: -tensor for name, tensor in tensors.items()}
    path = save_pinned(tmp_path, monkeypatch, {"generator": others, ENTRY: tensors})
    weights = load_weights(path, "small", 3)
    assert set(weights) == {base_name for base_name, _ in base_tensors("model.").values()}
    assert {tensor.dtype for tensor in weights.values()} == {torch.bfloat16}
    assert torch.equal(weights["blocks.29.attn1.to_q.weight"], tensors[QUERY].bfloat16())
    assert torch.equal(weights["scale_shift_table"], tensors[HEAD].bfloat16())


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda tensors: {"generator": tensors}, "no entry generator_ema, only ['generator']"),
        (
            lambda tensors: {ENTRY: tensors | {"model.new": torch.ones(2)}},
            "missing [], unexpected [('model.new', 'torch.float32', (2,))]",
        ),
        (
            lambda tensors: {ENTRY: {name: tensors[name] for name in tensors if name != HEAD}},
            f"missing [('{HEAD}', 'torch.float32', (2, 2, 2))], unexpected []",
        ),
        (
            lambda tensors: {ENTRY: tensors | {HEAD: tensors[HEAD][0]}},
            f"missing [('{HEAD}', 'torch.float32', (2, 2, 2))], "
            f"unexpected [('{HEAD}', 'torch.float32', (2, 2))]",
        ),
        (
            lambda tensors: {ENTRY: tensors | {HEAD: tensors[HEAD].double()}},
            f"missing [('{HEAD}', 'torch.float32', (2, 2, 2))], "
            f"unexpected [('{HEAD}', 'torch.float64', (2, 2, 2))]",
        ),
    ],
    ids=["no EMA entry", "unknown name", "missing name", "shape", "dtype"],
)
def test_rejected_tensors(tmp_path, monkeypatch, tensors, change, message):
    path = save_pinned(tmp_path, monkeypatch, change(tensors))
    with pytest.raises(ValueError) as error:
        load_weights(path, "small", 3)
    assert str(error.value) == f"{path}: {message}"


def test_other_prefix(tmp_path, monkeypatch, tensors):
    """No other prefix is removed. The error names the first three tensors of both sides."""
    wrapped = {name.replace("model.", "model.module."): tensors[name] for name in tensors}
    path = save_pinned(tmp_path, monkeypatch, {ENTRY: wrapped})
    with pytest.raises(ValueError) as error:
        load_weights(path, "small", 3)
    message = str(error.value)
    assert (message.count("('model.blocks."), message.count("('model.module.")) == (3, 3)


def test_other_file(tmp_path, monkeypatch, tensors):
    """A file with the same size, names and shapes but other values is rejected."""
    path = save_pinned(tmp_path, monkeypatch, {ENTRY: tensors})
    pin = PINS["checkpoints"]["small"]
    torch.save({ENTRY: {name: -tensor for name, tensor in tensors.items()}}, path)
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match=f"small.pt: SHA-256 {sha256}, pinned {pin['sha256']}$"):
        load_weights(path, "small", 3)
    path.write_bytes(b"other")
    with pytest.raises(ValueError, match=f"small.pt: 5 bytes, pinned {pin['size']}$"):
        load_weights(path, "small", 3)


def test_pickled_function(tmp_path, monkeypatch):
    path = save_pinned(tmp_path, monkeypatch, {ENTRY: print})
    with pytest.raises(UnpicklingError):
        load_weights(path, "small", 3)


@pytest.mark.parametrize(
    "checkpoint, chunk_frames, pinned", [("frame-wise", 3, 1), ("self_forcing_dmd", 1, 3)]
)
def test_chunk_setting(monkeypatch, checkpoint, chunk_frames, pinned):
    monkeypatch.setitem(PINS["checkpoints"], "frame-wise", {"chunk_frames": 1})
    message = f"^{checkpoint}: chunk_frames {chunk_frames}, pinned {pinned}$"
    with pytest.raises(ValueError, match=message):
        load_weights(Path("checkpoint.pt"), checkpoint, chunk_frames)


def test_weights_digest():
    """From the names, dtypes, shapes and bytes in plain Python."""
    weights = {"b": torch.tensor([1.0, -2.0]), "a": torch.tensor([[1.0, 0.5]]).bfloat16()}
    assert (
        weights_digest(weights)
        == "8e225cc5af7d66454a8514f5350e5f80e35aaacd6351d56c0b3091051fdd6714"
    )
