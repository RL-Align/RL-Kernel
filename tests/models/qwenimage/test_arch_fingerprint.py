# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""``qwenimage_arch_fingerprint`` (RFC #386): pinned facts, formulas and fail-closed checks."""

import copy
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_engine.models.qwenimage import fingerprint as fp
from rl_engine.models.qwenimage import graph as g

RELEASED = fp.pinned_checkpoint()["configs"]["transformer"]
TABLE = fp.expected_tensor_table(fp.transformer_config())

# ``transformer/config.json`` of other public releases.
QWEN_IMAGE_21 = {
    "_class_name": "QwenImage21Transformer2DModel",
    "attention_head_dim": 128,
    "axes_dims_rope": [16, 56, 56],
    "context_in_dim": 4096,
    "in_channels": 64,
    "num_attention_heads": 32,
    "num_layers": 32,
    "out_channels": 64,
    "patch_size": 1,
    "mlp_ratio": 3,
    "eps": 1e-06,
    "causal_condition": True,
}
EDIT_2511 = {**RELEASED, "zero_cond_t": True}
LAYERED = {**RELEASED, "use_additional_t_cond": True, "use_layer3d_rope": True}
REJECTED_CONFIGS = [
    (QWEN_IMAGE_21, "transformer.class"),
    (EDIT_2511, "transformer.config.zero_cond_t"),
    (LAYERED, "transformer.config.use_additional_t_cond"),
    ({**RELEASED, "use_layer3d_rope": True}, "transformer.config.use_layer3d_rope"),
    ({**RELEASED, "num_layers": 59}, "transformer.config.num_layers"),
    ({**RELEASED, "guidance_embeds": 0}, "transformer.config.guidance_embeds"),
    ({**RELEASED, "causal_condition": True}, "transformer.config.causal_condition"),
    (
        {k: v for k, v in RELEASED.items() if k != "axes_dims_rope"},
        "transformer.config.axes_dims_rope",
    ),
]
NAME = "transformer_blocks.7.attn.add_k_proj.weight"


def _replace(table, *names, **new):
    """Copy of ``table`` without ``names`` and with the ``new`` entries."""
    return {**{k: v for k, v in table.items() if k not in names}, **new}


REJECTED_TABLES = [
    # A rename is reported at the missing released name.
    (_replace(TABLE, NAME, **{NAME.replace("add_k", "k"): TABLE[NAME]}), f"tensor {NAME}"),
    (_replace(TABLE, **{"extra.weight": ("BF16", (1,))}), "tensor extra.weight"),
    (_replace(TABLE, **{NAME: ("F32", TABLE[NAME][1])}), f"tensor {NAME}.dtype"),
    (_replace(TABLE, **{NAME: ("BF16", (3072, 1536))}), f"tensor {NAME}.shape"),
]


def _rejects(field, check, *args, **kwargs):
    with pytest.raises(fp.FingerprintMismatch) as error:
        check(*args, **kwargs)
    assert error.value.field == field
    assert field in str(error.value)


# --- pinned facts -----------------------------------------------------------------------------


def test_fingerprint_digest_is_pinned():
    fingerprint = fp.build_fingerprint()
    assert fingerprint["fingerprint_sha256"] == fp.FINGERPRINT_SHA256
    assert fingerprint == json.loads(json.dumps(fingerprint))
    assert fingerprint["checkpoint"]["repo"] == g.REPO
    assert fingerprint["checkpoint"]["revision"] == g.REVISION
    assert fingerprint["graph"] == {"nodes": 1506, "digest": fp.graph_digest(g.build_graph())}


def test_analytic_table_equals_the_released_headers():
    pinned = fp.pinned_checkpoint()["tensor_table"]
    assert len(TABLE) == pinned["tensors"] == 1933
    assert fp.parameter_count(TABLE) == pinned["parameters"] == 20_430_401_088
    assert fp.tensor_table_digest(TABLE) == pinned["digest"]
    assert {dtype for dtype, _ in TABLE.values()} == {"BF16"}


@pytest.mark.parametrize(
    "path, value, field",
    [
        (("configs", "transformer", "patch_size"), 1, "checkpoint.tensor_table"),
        (("tensor_table", "digest"), "0" * 64, "checkpoint.tensor_table"),
        (("configs", "scheduler", "max_shift"), 1.15, "fingerprint_sha256"),
        (("files", "transformer/config.json", "size"), 372, "fingerprint_sha256"),
        (("revision",), "main", "checkpoint.revision"),
    ],
)
def test_edited_snapshot_is_rejected(monkeypatch, path, value, field):
    edited = copy.deepcopy(fp.pinned_checkpoint())
    target = edited
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    monkeypatch.setattr(fp, "pinned_checkpoint", lambda: edited)
    _rejects(field, fp.build_fingerprint)


@pytest.mark.parametrize("name", ["SIGMA_FORMULA", "CFG_FORMULA", "SDE_FORMULA", "LOGP_FORMULA"])
def test_edited_formula_is_rejected(monkeypatch, name):
    formula = getattr(fp, name)
    monkeypatch.setattr(fp, name, (*formula[:-1], (formula[-1][0], formula[-1][1] + " * 1")))
    _rejects("fingerprint_sha256", fp.build_fingerprint)


def test_module_needs_no_torch():
    # ``rl_engine/__init__.py`` imports torch itself, so an empty module stands in for it.
    code = (
        "import sys, types; sys.modules['torch'] = types.ModuleType('torch')\n"
        "from rl_engine.models.qwenimage import fingerprint as fp; fp.build_fingerprint()"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[3])


# --- formulas ---------------------------------------------------------------------------------


def _run(formula, **names):
    """Evaluate a formula; returns all names."""
    for name, expression in formula:
        names[name] = eval(expression, {}, names)
    return names


def _sigmas(image_tokens, steps):
    return _run(
        fp.SIGMA_FORMULA,
        **fp.scheduler_config(),
        image_tokens=image_tokens,
        steps=steps,
        linspace=np.linspace,
        exp=math.exp,
        fp32=lambda x: x.astype(np.float32),
        append=lambda x, value: np.append(x, np.float32(value)),
    )


def _bytes(x):
    return x.contiguous().view(torch.uint8).numpy().tobytes()


def test_sigma_formula_endpoints():
    assert _sigmas(256, 10)["mu"] == 0.5
    assert _sigmas(8192, 10)["mu"] == 0.9
    sigmas = _sigmas(4096, 50)["sigmas"]
    assert sigmas.dtype == np.float32 and sigmas.shape == (51,)
    assert sigmas[0] == 1.0 and sigmas[-1] == 0.0
    assert sigmas[-2] == pytest.approx(0.02, abs=1e-7)
    assert (np.diff(sigmas) < 0).all()


@pytest.mark.parametrize("tokens", [1024, 4096, 6889, 6032])
@pytest.mark.parametrize("steps", [2, 10, 50])
def test_sigma_and_timestep_formulas_equal_diffusers(tokens, steps):
    pytest.importorskip("diffusers")
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.pipelines.qwenimage.pipeline_qwenimage import calculate_shift

    config = fp.scheduler_config()
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(config)
    mu = calculate_shift(
        tokens,
        config["base_image_seq_len"],
        config["max_image_seq_len"],
        config["base_shift"],
        config["max_shift"],
    )
    scheduler.set_timesteps(sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)
    sigmas = torch.from_numpy(_sigmas(tokens, steps)["sigmas"])
    assert _bytes(sigmas) == _bytes(scheduler.sigmas)

    released = scheduler.timesteps.to(torch.bfloat16) / 1000  # pipeline_qwenimage.py
    ours = _run(
        fp.TIMESTEP_FORMULA, sigma=sigmas[:-1], bf16=lambda x: x.to(torch.bfloat16), **config
    )["timestep"]
    assert ours.dtype == torch.bfloat16
    assert _bytes(ours) == _bytes(released)


def test_first_timestep_cast_changes_bytes():
    sigmas = torch.from_numpy(_sigmas(4096, 50)["sigmas"])[:-1]
    released = (sigmas * 1000).to(torch.bfloat16) / 1000
    assert not torch.equal(released, (sigmas * 1000 / 1000).to(torch.bfloat16))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cfg_formula_equals_the_released_expression(dtype):
    generator = torch.Generator().manual_seed(0)
    noise_pred, neg_noise_pred = torch.randn(
        2, 2, 33, 64, generator=generator, dtype=torch.float32
    ).to(dtype)
    # pipeline_qwenimage.py
    comb_pred = neg_noise_pred + 4.0 * (noise_pred - neg_noise_pred)
    cond_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
    noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
    released = comb_pred * (cond_norm / noise_norm)
    ours = _run(
        fp.CFG_FORMULA,
        cond=noise_pred,
        neg=neg_noise_pred,
        true_cfg_scale=4.0,
        norm=lambda x: torch.norm(x, dim=-1, keepdim=True),
    )["velocity"]
    assert _bytes(ours) == _bytes(released)


def _flow_grpo_step(sample, model_output, sigmas, step, noise_level, noise=None, prev_sample=None):
    """``sde_step_with_logprob`` at the pinned Flow-GRPO revision, ``sde`` branch."""
    model_output = model_output.float()
    sample = sample.float()
    if prev_sample is not None:
        prev_sample = prev_sample.float()
    sigma, sigma_prev, sigma_max = sigmas[step], sigmas[step + 1], sigmas[1].item()
    dt = sigma_prev - sigma
    std_dev_t = torch.sqrt(sigma / (1 - torch.where(sigma == 1, sigma_max, sigma))) * noise_level
    prev_sample_mean = (
        sample * (1 + std_dev_t**2 / (2 * sigma) * dt)
        + model_output * (1 + std_dev_t**2 * (1 - sigma) / (2 * sigma)) * dt
    )
    if prev_sample is None:
        prev_sample = prev_sample_mean + std_dev_t * torch.sqrt(-1 * dt) * noise
    log_prob = (
        -((prev_sample.detach() - prev_sample_mean) ** 2)
        / (2 * ((std_dev_t * torch.sqrt(-1 * dt)) ** 2))
        - torch.log(std_dev_t * torch.sqrt(-1 * dt))
        - torch.log(torch.sqrt(2 * torch.as_tensor(math.pi)))
    )
    return prev_sample, log_prob.mean(dim=(1, 2)), prev_sample_mean


@pytest.mark.parametrize("step", [0, 1, 8])
def test_sde_and_logp_formulas_equal_flow_grpo(step):
    sigmas = torch.from_numpy(_sigmas(1024, 10)["sigmas"])
    generator = torch.Generator().manual_seed(step)
    sample, velocity, noise = torch.randn(3, 2, 33, 64, generator=generator)
    sample, velocity = sample.to(torch.bfloat16), velocity.to(torch.bfloat16)
    ops = {
        "sqrt": torch.sqrt,
        "log": torch.log,
        "where": torch.where,
        "pi": math.pi,
        "fp32": lambda x: torch.as_tensor(x, dtype=torch.float32),
        "bf16": lambda x: x.to(torch.bfloat16),
        "mean_over_non_batch_dims": lambda x: x.mean(dim=(1, 2)),
    }
    ours = _run(
        fp.SDE_FORMULA,
        sample=sample,
        velocity=velocity,
        noise=noise,
        sigma=sigmas[step],
        sigma_next=sigmas[step + 1],
        sigma_max=sigmas[1].item(),
        noise_level=1.2,
        **ops,
    )
    stored = ours["next_sample"]
    logp = _run(fp.LOGP_FORMULA, next_sample=stored, mean=ours["mean"], tau=ours["tau"], **ops)[
        "logp"
    ]
    assert stored.dtype == torch.bfloat16
    assert ours["mean"].dtype == ours["tau"].dtype == logp.dtype == torch.float32
    assert torch.isfinite(logp).all()

    unrounded, rollout_logp, mean = _flow_grpo_step(
        sample, velocity, sigmas, step, 1.2, noise=noise
    )
    _, training_logp, _ = _flow_grpo_step(sample, velocity, sigmas, step, 1.2, prev_sample=stored)
    assert _bytes(ours["mean"]) == _bytes(mean)
    assert _bytes(stored) == _bytes(unrounded.to(torch.bfloat16))
    assert _bytes(logp) == _bytes(training_logp)
    # Flow-GRPO scores the unrounded latent in the rollout: the declared deviation.
    assert not torch.equal(logp, rollout_logp)


# --- live model -------------------------------------------------------------------------------


def _model(config=RELEASED, table=TABLE):
    """Stand-in for a live model: class name, config and state dict."""
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32}
    state = {
        name: torch.empty(shape, dtype=dtypes[dtype], device="meta")
        for name, (dtype, shape) in table.items()
    }
    cls = type(config["_class_name"], (), {"config": config, "state_dict": lambda self: state})
    return cls()


def test_live_model_is_accepted():
    fp.validate_diffusers_model(_model())


@pytest.mark.parametrize("config, field", REJECTED_CONFIGS)
def test_live_model_rejects_other_configs(config, field):
    _rejects(field, fp.validate_diffusers_model, _model(config))


@pytest.mark.parametrize("table, field", REJECTED_TABLES)
def test_live_model_rejects_other_tensors(table, field):
    _rejects(field, fp.validate_diffusers_model, _model(table=table))


def test_diffusers_model_on_meta_device():
    diffusers = pytest.importorskip("diffusers")

    def build(config):
        with torch.device("meta"):
            return getattr(diffusers, config["_class_name"]).from_config(config)

    model = build(RELEASED)
    _rejects("tensor img_in.weight.dtype", fp.validate_diffusers_model, model)  # built in FP32
    fp.validate_diffusers_model(model.to(torch.bfloat16))
    for config, field in REJECTED_CONFIGS[:5]:
        _rejects(field, fp.validate_diffusers_model, build(config).to(torch.bfloat16))


# --- scheduler --------------------------------------------------------------------------------


def test_scheduler_config():
    released = fp.pinned_checkpoint()["configs"]["scheduler"]
    fp.validate_scheduler_config(released)
    for key, value in fp.scheduler_config().items():
        if isinstance(value, bool):
            changed = not value
        else:
            changed = "linear" if isinstance(value, str) else value * 2
        _rejects(
            f"scheduler.config.{key}", fp.validate_scheduler_config, {**released, key: changed}
        )
        missing = {k: v for k, v in released.items() if k != key}
        _rejects(f"scheduler.config.{key}", fp.validate_scheduler_config, missing)
    _rejects(
        "scheduler.class",
        fp.validate_scheduler_config,
        {**released, "_class_name": "UniPCMultistepScheduler"},
    )


def test_live_scheduler_config():
    diffusers = pytest.importorskip("diffusers")
    released = fp.pinned_checkpoint()["configs"]["scheduler"]
    scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_config(released)
    fp.validate_scheduler_config(scheduler.config)
    other = diffusers.FlowMatchEulerDiscreteScheduler.from_config(released, shift_terminal=None)
    _rejects("scheduler.config.shift_terminal", fp.validate_scheduler_config, other.config)


# --- checkpoint folder ------------------------------------------------------------------------

INDEX = "diffusion_pytorch_model.safetensors.index.json"


def _write_folder(path, config=RELEASED, table=TABLE):
    """Two shards with headers but no tensor data."""
    names = sorted(table)
    weight_map = {}
    for number, part in enumerate((names[:900], names[900:]), start=1):
        shard = f"diffusion_pytorch_model-0000{number}-of-00002.safetensors"
        header = {
            name: {"dtype": table[name][0], "shape": table[name][1], "data_offsets": [0, 0]}
            for name in part
        }
        raw = json.dumps({"__metadata__": {"format": "pt"}, **header}).encode()
        (path / shard).write_bytes(struct.pack("<Q", len(raw)) + raw)
        weight_map.update(dict.fromkeys(part, shard))
    (path / "config.json").write_text(json.dumps(config))
    (path / INDEX).write_text(json.dumps({"weight_map": weight_map}))
    return path


def test_folder_is_accepted_without_file_hashes(tmp_path):
    _write_folder(tmp_path)
    fp.validate_checkpoint_folder(tmp_path, check_files=False)
    # The same tensors in other files are not the released checkpoint.
    _rejects(
        "file transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        fp.validate_checkpoint_folder,
        tmp_path,
    )


@pytest.mark.parametrize("config, field", REJECTED_CONFIGS)
def test_folder_rejects_other_configs(tmp_path, config, field):
    _write_folder(tmp_path, config=config)
    _rejects(field, fp.validate_checkpoint_folder, tmp_path, check_files=False)


@pytest.mark.parametrize("table, field", REJECTED_TABLES)
def test_folder_rejects_other_tensors(tmp_path, table, field):
    _write_folder(tmp_path, table=table)
    _rejects(field, fp.validate_checkpoint_folder, tmp_path, check_files=False)


def test_folder_rejects_wrong_files(tmp_path, monkeypatch):
    _write_folder(tmp_path)
    paths = sorted(tmp_path.iterdir())
    pinned = {
        **fp.pinned_checkpoint(),
        "files": {
            f"transformer/{path.name}": {
                "size": path.stat().st_size,
                "sha256": fp._file_sha256(path),
            }
            for path in paths
        },
    }
    monkeypatch.setattr(fp, "pinned_checkpoint", lambda: pinned)
    fp.validate_checkpoint_folder(tmp_path)

    def rejects(name, field, content):
        original = (tmp_path / name).read_bytes()
        (tmp_path / name).write_bytes(content(original))
        _rejects(field, fp.validate_checkpoint_folder, tmp_path)
        (tmp_path / name).write_bytes(original)

    shard = paths[1].name
    rejects(shard, f"file transformer/{shard}.size", lambda raw: raw + b"\0")
    rejects(  # equal size, equal architecture
        "config.json",
        "file transformer/config.json.sha256",
        lambda raw: raw.replace(b"0.34.0.dev0", b"0.34.0.dev1"),
    )
    rejects(
        INDEX,
        "weight_map.img_in.bias",
        lambda raw: raw.replace(
            b'"img_in.bias": "diffusion_pytorch_model-00001',
            b'"img_in.bias": "diffusion_pytorch_model-00002',
        ),
    )
    copy_name = "z.safetensors"
    (tmp_path / copy_name).write_bytes((tmp_path / shard).read_bytes())
    _rejects("tensor img_in.bias.file", fp.validate_checkpoint_folder, tmp_path)
    (tmp_path / copy_name).unlink()
    (tmp_path / INDEX).unlink()
    _rejects(f"file transformer/{INDEX}", fp.validate_checkpoint_folder, tmp_path)


@pytest.mark.parametrize("check_files", [False, True])
def test_real_weights(check_files):
    root = os.environ.get("RL_KERNEL_QWENIMAGE_WEIGHTS")
    if not root:
        pytest.skip("RL_KERNEL_QWENIMAGE_WEIGHTS is not set")
    fp.validate_checkpoint_folder(Path(root) / "transformer", check_files=check_files)
