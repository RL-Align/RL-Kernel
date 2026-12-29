# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 39: env contract, bootstrap and import-hook binding (CPU-only)."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

from rl_engine.integrations.common import kimi_k31_strict_env as env
from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import (
    binding,
    readback,
    strict_ops,
)

pytestmark = pytest.mark.unit

BOOT = env.BOOTSTRAP_DIR / "sitecustomize.py"


def _load_bootstrap_module():
    spec = importlib.util.spec_from_file_location("_k31_sitecustomize_under_test", BOOT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    old = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith(env.PREFIX)}
    try:
        spec.loader.exec_module(module)  # no variable set: installs nothing
    finally:
        os.environ.update(old)
    return module


# ------------------------------------------------------------------ env contract
def test_defaults_are_native():
    assert env.mode({}) == "off"
    assert not env.strict_enabled({})
    assert not env.requested({})
    names = env.backend_names({})
    assert names["arith"] == env.DEFAULT_ARITH == "v3" and names["overrides"] == []
    assert {op: names[op] for op in env.OP_GROUPS} == env.ARITH_BACKENDS["v3"]


def test_arith_v2_is_v1_plus_the_kda_conv_and_norm_groups():
    v1, v2 = env.ARITH_BACKENDS["v1"], env.ARITH_BACKENDS["v2"]
    assert env.OP_GROUPS[:6] == ("situ_glu", "attn_res", "kda", "dsa_topk", "rmsnorm", "logp")
    assert {op: v1[op] for op in env.OP_GROUPS[:6]} == {op: v2[op] for op in env.OP_GROUPS[:6]}
    assert v1["kda_conv"] == v1["kda_norm"] == "native"
    assert v2["kda_conv"] == v2["kda_norm"] == "cuda"
    assert env.PROFILES[("kda_conv", "cuda")] == "k31-kda-short-conv-v1"
    assert env.PROFILES[("kda_norm", "cuda")] == "rmsnorm-gated-sigmoid-cuda-v1"
    assert env.ARITH_PARAMS["v1"] == env.ARITH_PARAMS["v2"]


def test_arith_v3_is_v2_with_the_tile_tree_norm_dweight():
    """v3 changes only the gated norm's dweight reduction (forward bits equal v2's)."""
    assert env.ARITH_BACKENDS["v3"] == env.ARITH_BACKENDS["v2"]
    p2, p3 = env.ARITH_PARAMS["v2"], env.ARITH_PARAMS["v3"]
    assert p2["kda_norm_dw_tile_rows"] == 0 and p3["kda_norm_dw_tile_rows"] == 256
    assert {k: v for k, v in p2.items() if k != "kda_norm_dw_tile_rows"} == {
        k: v for k, v in p3.items() if k != "kda_norm_dw_tile_rows"
    }
    assert env.KDA_NORM_CUDA_PROFILES == {
        0: "rmsnorm-gated-sigmoid-cuda-v1",
        256: "rmsnorm-gated-sigmoid-cuda-v2",
    }
    assert set(env.ARITH_PARAMS) == set(env.ARITH_BACKENDS)
    assert env.profile_id("kda_norm", "cuda", "v3") == "rmsnorm-gated-sigmoid-cuda-v2"
    assert env.profile_id("kda_norm", "cuda", "v2") == "rmsnorm-gated-sigmoid-cuda-v1"
    assert env.profile_id("kda_norm", "cuda", "v1") == "rmsnorm-gated-sigmoid-cuda-v1"
    for version in env.ARITH_BACKENDS:
        for key, profile in env.PROFILES.items():
            if version == "v5" and key[1] == "cuda" and key[0] in env.QUACK_PROFILES:
                assert env.profile_id(*key, version) == env.QUACK_PROFILES[key[0]] != profile
            elif key != ("kda_norm", "cuda"):
                assert env.profile_id(*key, version) == profile
    with pytest.raises(ValueError, match="unknown ARITH"):
        env.profile_id("kda", "cuda", "v9")


@pytest.mark.parametrize("version,tile_rows", [("v2", 0), ("v3", 256)])
def test_binding_passes_the_contract_dw_tile_rows(monkeypatch, fresh_state, version, tile_rows):
    seen = {}

    def factory(backend, readback, dw_tile_rows=-1):
        seen["args"] = (backend, dw_tile_rows)
        return lambda *a, **k: None

    monkeypatch.setenv(env.STRICT, "1")
    monkeypatch.setenv(env.ARITH, version)
    monkeypatch.setattr(binding.strict_ops, "make_rms_norm_gated", factory)
    binding.on_import(binding.MILES_LINEAR_ATTN, _kda_module())
    assert seen["args"] == ("cuda", tile_rows)


def test_cuda_gated_norm_profile_follows_the_tile_rows():
    rb = readback.Readback("trainer", mode="strict", backends=env.backend_names({}), out_dir=None)
    # the op's default is the default contract (v3, tile tree); the left fold only when asked
    default = strict_ops.make_rms_norm_gated("cuda", rb)
    assert default._rlk_dw_tile_rows == env.ARITH_PARAMS[env.DEFAULT_ARITH]["kda_norm_dw_tile_rows"]
    assert default._rlk_profile == env.profile_id("kda_norm", "cuda", env.DEFAULT_ARITH)
    assert default._rlk_profile == env.profile_id("kda_norm", "cuda", "v3")
    fold = strict_ops.make_rms_norm_gated("cuda", rb, dw_tile_rows=0)
    assert fold._rlk_profile == env.profile_id("kda_norm", "cuda", "v2")
    with pytest.raises(strict_ops.StrictBindingError, match="no profile"):
        strict_ops.make_rms_norm_gated("cuda", rb, dw_tile_rows=128)


def test_strict_switch_and_mode_agree():
    assert env.mode({env.STRICT: "1"}) == "strict"
    assert env.mode({env.STRICT: "1", env.MODE: "strict"}) == "strict"
    assert env.mode({env.MODE: "audit"}) == "audit"
    assert env.mode({env.MODE: "native"}) == "off"
    with pytest.raises(ValueError, match="contradicts"):
        env.mode({env.STRICT: "1", env.MODE: "audit"})
    with pytest.raises(ValueError, match="needs"):
        env.mode({env.MODE: "strict"})
    with pytest.raises(ValueError):
        env.strict_enabled({env.STRICT: "yes"})


def test_overrides_are_recorded_and_validated():
    names = env.backend_names({env.backend_env_var("kda"): "triton"})
    assert names["kda"] == "triton" and names["overrides"] == ["kda=triton"]
    # same value as the contract is not an override
    assert env.backend_names({env.backend_env_var("kda"): "cuda"})["overrides"] == []
    with pytest.raises(ValueError):
        env.backend_names({env.backend_env_var("attn_res"): "triton"})
    with pytest.raises(ValueError):
        env.backend_env_var("router")


def test_strict_launch_env_puts_bootstrap_first():
    launch = env.strict_launch_env(readback="/x", base_pythonpath="/base")
    assert launch[env.STRICT] == "1" and launch[env.MODE] == "strict"
    assert launch[env.READBACK_DIR] == "/x"
    paths = launch["PYTHONPATH"].split(os.pathsep)
    assert paths[0] == str(env.BOOTSTRAP_DIR) and paths[-1] == "/base"
    assert env.mode(launch) == "strict"
    assert env.recorded({**launch, "OTHER": "1"}) == {
        k: v for k, v in launch.items() if k.startswith(env.PREFIX)
    }


def test_every_backend_of_the_contract_has_a_profile():
    for version, backends in env.ARITH_BACKENDS.items():
        assert set(backends) == set(env.OP_GROUPS)
        assert env.ARITH_PARAMS[version]["logp_num_vocab_tiles"] > 0
        for op, name in backends.items():
            assert name in env.ALLOWED_BACKENDS[op]
            assert name == "native" or (op, name) in env.PROFILES


# ------------------------------------------------------------------ bootstrap
def test_bootstrap_mirrors_binding_targets_and_prefix():
    module = _load_bootstrap_module()
    assert module.PREFIX == env.PREFIX
    assert module.STRICT_ENV == env.STRICT and module.MODE_ENV == env.MODE
    assert tuple(module.BINDING_TARGETS) == binding.TARGETS
    assert module.BINDING == binding.__name__


def test_bootstrap_requested_only_by_the_contract_variables():
    module = _load_bootstrap_module()
    assert not module.requested({})
    assert not module.requested({env.MODE: "off"})
    assert module.requested({env.STRICT: "1"})
    assert module.requested({env.MODE: "audit"})
    assert module.requested({env.TRAIN_MODE: "passthrough"})


def test_bootstrap_forwards_strict_env_into_ray_runtime_env(monkeypatch):
    module = _load_bootstrap_module()
    common = types.ModuleType("fake_common")
    common.train_env_vars = lambda *a, **k: {"PYTHONPATH": "p"}
    monkeypatch.setenv(env.STRICT, "1")
    monkeypatch.setenv(env.READBACK_DIR, "/rb")
    module.forward_strict_env(common)
    module.forward_strict_env(common)  # idempotent
    out = common.train_env_vars()
    assert out == {"PYTHONPATH": "p", env.STRICT: "1", env.READBACK_DIR: "/rb"}


def test_bootstrap_selects_sglang_package_only_when_present(tmp_path):
    module = _load_bootstrap_module()
    environ: dict[str, str] = {env.STRICT: "1"}
    module.select_sglang_package(environ)
    present = os.path.isfile(module._SGLANG_PACKAGE_INIT)
    assert (module.SGLANG_PACKAGE_ENV in environ) == present
    native: dict[str, str] = {}
    module.select_sglang_package(native)
    assert native == {}


def _run_python(code: str, extra_env: dict[str, str]) -> subprocess.CompletedProcess:
    root = str(env.RL_KERNEL_ROOT)
    base = {k: v for k, v in os.environ.items() if not k.startswith(env.PREFIX)}
    base["PYTHONPATH"] = os.pathsep.join([str(env.BOOTSTRAP_DIR), root])
    base.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code], env=base, capture_output=True, text=True, timeout=120
    )


def test_bootstrap_is_inert_without_variables():
    code = (
        "import sys; "
        "print(any(type(f).__name__ == 'K31HookFinder' for f in sys.meta_path), "
        "'torch' in sys.modules)"
    )
    proc = _run_python(code, {})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == ["False", "False"]


def test_bootstrap_hooks_a_target_module_at_import(tmp_path):
    # a fake Miles package exposing the kimi_k3.ops seam
    pkg = tmp_path / "miles_plugins" / "models" / "kimi_k3"
    pkg.mkdir(parents=True)
    for d in (tmp_path / "miles_plugins", tmp_path / "miles_plugins" / "models", pkg):
        (d / "__init__.py").write_text("")
    (pkg / "ops.py").write_text(
        "def situ_and_mul(x, beta=4.0, linear_beta=25.0):\n    return 'native'\n"
        "def attn_res_aggregate(*a):\n    return 'native'\n"
        "class KimiRMSNorm:\n    def forward(self, x):\n        return 'native'\n"
    )
    code = (
        "import sys; sys.path.insert(0, %r); "
        "import miles_plugins.models.kimi_k3.ops as ops; "
        "print(hasattr(ops.situ_and_mul, '_rlk_k31_native'), ops.situ_and_mul(1))"
    ) % str(tmp_path)
    proc = _run_python(code, {env.TRAIN_MODE: "passthrough"})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1].split() == ["True", "native"]


# ------------------------------------------------------------------ binding
@pytest.fixture
def fresh_state(monkeypatch, tmp_path):
    for key in [k for k in os.environ if k.startswith(env.PREFIX)]:
        monkeypatch.delenv(key)
    monkeypatch.setenv(env.READBACK_DIR, str(tmp_path / "rb"))
    binding.state.cache_clear()
    yield tmp_path / "rb"
    binding.state.cache_clear()


def _fake(name: str, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def test_passthrough_records_native_visits_and_keeps_results(monkeypatch, fresh_state):
    monkeypatch.setenv(env.TRAIN_MODE, "passthrough")
    linear_attn = _fake(binding.MILES_LINEAR_ATTN, kda_recurrence=lambda *a, **k: "kda-native")
    model = _fake(binding.MILES_K3_MODEL, situ_and_mul=lambda x: "situ-native")
    binding.on_import(binding.MILES_LINEAR_ATTN, linear_attn)
    binding.on_import(binding.MILES_K3_MODEL, model)  # marks the process as K3.1
    assert binding.k31_active()
    assert linear_attn.kda_recurrence(1) == "kda-native"
    assert model.situ_and_mul(1) == "situ-native"
    snap = binding.state().readback.snapshot()
    assert snap["ops"]["kda"]["visits_by_backend"] == {"native": 1}
    assert snap["ops"]["situ_glu"]["visits_by_backend"] == {"native": 1}
    assert snap["mode"] == "off/passthrough" and not snap["fallback_free"]
    # idempotent: a second hook does not double-wrap
    first = linear_attn.kda_recurrence
    binding.on_import(binding.MILES_LINEAR_ATTN, linear_attn)
    assert linear_attn.kda_recurrence is first


def test_strict_rebinds_every_kimi_seam(monkeypatch, fresh_state):
    monkeypatch.setenv(env.STRICT, "1")

    class KimiRMSNorm:
        def forward(self, x):
            return "native"

    ops = _fake(
        binding.MILES_OPS,
        situ_and_mul=lambda x: "native",
        attn_res_aggregate=lambda *a: "native",
        KimiRMSNorm=KimiRMSNorm,
    )
    model = _fake(binding.MILES_K3_MODEL, situ_and_mul=lambda x: "native")
    layers = _fake(binding.MILES_K3_LAYERS, attn_res_aggregate=lambda *a: "native")
    linear_attn = _fake(
        binding.MILES_LINEAR_ATTN,
        kda_recurrence=lambda *a, **k: "native",
        causal_short_conv=lambda *a, **k: "native",
        rms_norm_gated=lambda *a, **k: "native",
    )
    k31 = _fake(binding.MILES_K31_MODEL, get_dsa_topk_fn=lambda name: "native")
    for name, module in (
        (binding.MILES_OPS, ops),
        (binding.MILES_K3_MODEL, model),
        (binding.MILES_K3_LAYERS, layers),
        (binding.MILES_LINEAR_ATTN, linear_attn),
        (binding.MILES_K31_MODEL, k31),
    ):
        binding.on_import(name, module)
    assert ops.situ_and_mul._rlk_strict == "cuda"
    assert model.situ_and_mul._rlk_strict == "cuda"
    assert ops.attn_res_aggregate._rlk_strict == "cuda"
    assert layers.attn_res_aggregate._rlk_strict == "cuda"
    assert linear_attn.kda_recurrence._rlk_strict == "cuda"
    for name in ("causal_short_conv", "rms_norm_gated"):  # generic seams: gated on K3.1
        assert hasattr(getattr(linear_attn, name), binding._PATCHED)
    assert KimiRMSNorm.forward._rlk_strict == "canonical"
    assert k31.get_dsa_topk_fn("torch")._rlk_strict == "cuda"
    assert len(binding.state().installed) >= 6


def test_generic_logp_seam_stays_native_for_non_k31_models(monkeypatch, fresh_state):
    monkeypatch.setenv(env.STRICT, "1")
    math_utils = _fake(binding.MILES_MATH_UTILS, compute_log_probs=lambda *a, **k: "native")
    binding.on_import(binding.MILES_MATH_UTILS, math_utils)
    assert math_utils.compute_log_probs(None, None, None) == "native"
    assert not binding.k31_active()


def test_native_override_unbinds_one_group(monkeypatch, fresh_state):
    monkeypatch.setenv(env.STRICT, "1")
    monkeypatch.setenv(env.backend_env_var("kda"), "native")
    linear_attn = _fake(binding.MILES_LINEAR_ATTN, kda_recurrence=lambda *a, **k: "kda-native")
    binding.on_import(binding.MILES_K3_MODEL, _fake(binding.MILES_K3_MODEL, situ_and_mul=len))
    binding.on_import(binding.MILES_LINEAR_ATTN, linear_attn)
    assert linear_attn.kda_recurrence() == "kda-native"
    snap = binding.state().readback.snapshot()
    assert snap["overrides"] == ["kda=native"] and not snap["fallback_free"]


# ------------------------------------------------------------------ KDA short conv + gated norm
def _kda_module():
    def native(*a, **k):
        raise AssertionError("native fla path called under strict")

    return _fake(
        binding.MILES_LINEAR_ATTN,
        kda_recurrence=native,
        causal_short_conv=native,
        rms_norm_gated=native,
    )


def _mirror_conv(x, weight, cu):
    """fla causal_conv1d + SiLU semantics per packed sequence, FP32, one cast."""
    import torch

    out = torch.empty_like(x)
    k = weight.shape[1]
    bounds = cu.tolist()
    for a, b in zip(bounds, bounds[1:]):
        seq = torch.nn.functional.pad(x[a:b].float().t(), (k - 1, 0))
        acc = torch.nn.functional.conv1d(seq[None], weight.float()[:, None], groups=x.shape[1])[0]
        out[a:b] = torch.nn.functional.silu(acc).t().to(x.dtype)
    return out


def _mirror_gated_norm(x, g, w, eps):
    import torch

    x32 = x.float()
    y = x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps) * w.float()
    return (y * torch.sigmoid(g.float())).to(x.dtype)


def test_strict_binds_kda_short_conv_and_gated_norm(monkeypatch, fresh_state):
    """ARITH v2+: Miles' causal_short_conv / rms_norm_gated run the strict ops (golden on CPU)."""
    import torch

    monkeypatch.setenv(env.STRICT, "1")
    monkeypatch.setenv(env.backend_env_var("kda_conv"), "golden")
    monkeypatch.setenv(env.backend_env_var("kda_norm"), "golden")
    linear_attn = _kda_module()
    binding.on_import(binding.MILES_LINEAR_ATTN, linear_attn)
    binding.on_import(binding.MILES_K3_MODEL, _fake(binding.MILES_K3_MODEL, situ_and_mul=len))

    gen = torch.Generator().manual_seed(0)
    x = torch.randn(1, 21, 16, generator=gen).bfloat16().requires_grad_()
    w = (torch.randn(16, 4, generator=gen) * 0.5).requires_grad_()  # FP32, as Miles trains it
    cu = torch.tensor([0, 7, 21], dtype=torch.int32)
    y = linear_attn.causal_short_conv(x, w, "silu", "mix", cu, None)
    assert y.shape == x.shape and y.dtype == torch.bfloat16
    ref = _mirror_conv(x.detach()[0], w.detach(), cu)
    assert (y[0].float() - ref.float()).abs().max() < 2e-2
    # each packed sequence alone gives the same bits (no leakage across cu_seqlens)
    alone = linear_attn.causal_short_conv(
        x.detach()[:, 7:], w.detach(), "silu", "mix", torch.tensor([0, 14], dtype=torch.int32)
    )
    assert torch.equal(alone, y.detach()[:, 7:])
    # batch rows without cu_seqlens are independent sequences
    rows = linear_attn.causal_short_conv(
        x.detach()[:, :14].reshape(2, 7, 16), w.detach(), "silu", "mix"
    )
    assert torch.equal(rows[0], y.detach()[0, :7])
    y.float().sum().backward()
    assert x.grad is not None and w.grad is not None and w.grad.dtype == torch.float32

    xn = torch.randn(12, 8, generator=gen).bfloat16().requires_grad_()
    g = torch.randn(12, 8, generator=gen).bfloat16().requires_grad_()
    wn = torch.randn(8, generator=gen).bfloat16().requires_grad_()
    yn = linear_attn.rms_norm_gated(xn, g, wn, None, "sigmoid", eps=1e-5)
    assert torch.equal(yn, _mirror_gated_norm(xn.detach(), g.detach(), wn.detach(), 1e-5))
    assert torch.equal(
        linear_attn.rms_norm_gated(
            xn.detach()[3:5], g.detach()[3:5], wn.detach(), None, "sigmoid", eps=1e-5
        ),
        yn.detach()[3:5],
    )
    yn.float().sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad.float()).all() for t in (xn, g, wn))

    snap = binding.state().readback.snapshot()
    assert snap["ops"]["kda_conv"]["visits_by_backend"] == {"golden": 3}
    assert snap["ops"]["kda_conv"]["entries"] == {"weight_float32": {"golden": 3}}
    assert snap["ops"]["kda_norm"]["visits_by_backend"] == {"golden": 2}
    assert not any("kda_short_conv" in u or "gated_output_norm" in u for u in snap["unbound"])


@pytest.mark.parametrize(
    "name,args,kwargs,match",
    [
        ("causal_short_conv", ("x", "w", "silu", "mix", None, object()), {}, "context-parallel"),
        ("causal_short_conv", ("x", "w", None, "mix"), {}, "SiLU only"),
        ("causal_short_conv", ("x2", "w", "silu", "mix", "cu"), {}, "batch 1"),
        ("rms_norm_gated", ("n", "g", "wn", "bias", "sigmoid"), {}, "no bias"),
        ("rms_norm_gated", ("n", "g", "wn", None, "swish"), {}, "sigmoid gate"),
        ("rms_norm_gated", ("n", "g", "wn", None, "sigmoid"), {"prenorm": True}, "prenorm"),
    ],
)
def test_strict_kda_conv_and_norm_fail_closed(monkeypatch, fresh_state, name, args, kwargs, match):
    """Negative control: an input the strict op has no contract for raises, never runs fla."""
    import torch

    monkeypatch.setenv(env.STRICT, "1")
    monkeypatch.setenv(env.backend_env_var("kda_conv"), "golden")
    monkeypatch.setenv(env.backend_env_var("kda_norm"), "golden")
    linear_attn = _kda_module()
    binding.on_import(binding.MILES_LINEAR_ATTN, linear_attn)
    binding.on_import(binding.MILES_K3_MODEL, _fake(binding.MILES_K3_MODEL, situ_and_mul=len))
    values = {
        "x": torch.zeros(1, 4, 8, dtype=torch.bfloat16),
        "x2": torch.zeros(2, 4, 8, dtype=torch.bfloat16),
        "w": torch.zeros(8, 4),
        "cu": torch.tensor([0, 4], dtype=torch.int32),
        "n": torch.zeros(4, 8, dtype=torch.bfloat16),
        "g": torch.zeros(4, 8, dtype=torch.bfloat16),
        "wn": torch.ones(8, dtype=torch.bfloat16),
        "bias": torch.zeros(8, dtype=torch.bfloat16),
    }
    call = [values.get(a, a) if isinstance(a, str) else a for a in args]
    with pytest.raises(strict_ops.StrictBindingError, match=match):
        getattr(linear_attn, name)(*call, **kwargs)


def test_kda_conv_and_norm_stay_native_for_non_k31_models(monkeypatch, fresh_state):
    """Miles' GDN layers share these functions: without a K3/K3.1 module they stay fla."""
    monkeypatch.setenv(env.STRICT, "1")
    linear_attn = _fake(
        binding.MILES_LINEAR_ATTN,
        kda_recurrence=lambda *a, **k: "kda",
        causal_short_conv=lambda *a, **k: "fla-conv",
        rms_norm_gated=lambda *a, **k: "fla-norm",
    )
    binding.on_import(binding.MILES_LINEAR_ATTN, linear_attn)
    assert not binding.k31_active()
    assert linear_attn.causal_short_conv(1) == "fla-conv"
    assert linear_attn.rms_norm_gated(1) == "fla-norm"
    snap = binding.state().readback.snapshot()
    assert snap["ops"]["kda_conv"]["visits_by_backend"] == {}


def test_arith_v1_leaves_kda_conv_and_norm_native_and_listed(monkeypatch, fresh_state):
    monkeypatch.setenv(env.STRICT, "1")
    monkeypatch.setenv(env.ARITH, "v1")
    linear_attn = _fake(
        binding.MILES_LINEAR_ATTN,
        kda_recurrence=lambda *a, **k: "kda",
        causal_short_conv=lambda *a, **k: "fla-conv",
        rms_norm_gated=lambda *a, **k: "fla-norm",
    )
    binding.on_import(binding.MILES_K3_MODEL, _fake(binding.MILES_K3_MODEL, situ_and_mul=len))
    binding.on_import(binding.MILES_LINEAR_ATTN, linear_attn)
    assert linear_attn.causal_short_conv(1) == "fla-conv"
    assert linear_attn.rms_norm_gated(1) == "fla-norm"
    snap = binding.state().readback.snapshot()
    assert snap["arith"] == "v1"
    assert snap["ops"]["kda_conv"]["visits_by_backend"] == {"native": 1}
    assert snap["ops"]["kda_norm"]["visits_by_backend"] == {"native": 1}
    assert [u for u in snap["unbound"] if u in readback.GROUP_UNBOUND.values()] == list(
        readback.GROUP_UNBOUND.values()
    )


def test_every_kda_path_is_in_the_hook_target():
    assert set(binding.KDA_PATHS) <= set(binding.TARGETS)
    assert set(binding.KDA_PATHS[binding.MILES_LINEAR_ATTN]) == {
        "kda_recurrence",
        "causal_short_conv",
        "rms_norm_gated",
    }


# ------------------------------------------------------------------ logp per loss type
def _logp_modules():
    """Fake Miles loss-hub modules exposing every trainer logprob seam of ``LOGP_PATHS``."""

    def native(tag):
        def fn(*args, **kwargs):
            return tag

        return fn

    class RowLogProb:
        @staticmethod
        def apply(*args):
            return "row-native"

    modules = {}
    for name, paths in binding.LOGP_PATHS.items():
        attrs = {}
        for attr in paths:
            attrs[attr] = RowLogProb if attr == "RowLogProb" else native(f"{attr}-native")
        modules[name] = _fake(name, **attrs)
    return modules


def _mirror_selected(logits, ids, vocab, temperature=1.0):
    import torch

    logp = torch.log_softmax(logits.float()[:, :vocab] / temperature, dim=-1)
    out = logp.gather(-1, ids.clamp_min(0))
    return torch.where(ids >= 0, out, 0.0)


def test_every_logp_module_is_a_hook_target():
    assert set(binding.LOGP_PATHS) <= set(binding.TARGETS)
    assert set(binding.LOGP_PATHS) <= set(binding.HOOKS)


def test_strict_binds_score_centering_logp(monkeypatch, fresh_state):
    """--loss-type score_centering: the strict WS2 operator runs (reference backend on CPU)."""
    import torch

    monkeypatch.setenv(env.STRICT, "1")
    monkeypatch.setenv(env.backend_env_var("logp"), "reference")
    modules = _logp_modules()
    binding.on_import(binding.MILES_K31_MODEL, _fake(binding.MILES_K31_MODEL, get_dsa_topk_fn=len))
    for name, module in modules.items():
        binding.on_import(name, module)
    g = torch.Generator().manual_seed(0)
    width, vocab = 1024, 1000
    logits = (torch.randn(33, width, generator=g) * 3).requires_grad_()
    ids = torch.randint(0, vocab, (33, 9), generator=g)
    ids[:5, -3:] = -1
    for name in (
        binding.MILES_SC_SELECTED,
        binding.MILES_SC_PACKAGE,
        binding.MILES_SC_LOSS,
        binding.MILES_LOGIT_PROCESSORS,
    ):
        fn = modules[name].selected_log_probs_and_entropy
        logp, entropy = fn(logits, ids, vocab_size=vocab, temperature=0.8, chunk_size=8)
        assert logp.shape == (33, 9) and entropy.shape == (33,)
        torch.testing.assert_close(
            logp.detach(), _mirror_selected(logits.detach(), ids, vocab, 0.8), rtol=1e-5, atol=1e-5
        )
        assert bool((logp.detach()[:5, -3:] == 0).all())
    logp.sum().backward()
    assert logits.grad is not None and bool(torch.isfinite(logits.grad).all())
    assert bool((logits.grad[:, vocab:] == 0).all())  # padded columns take no gradient
    snap = binding.state().readback.snapshot()
    entries = snap["ops"]["logp"]["entries"]
    assert entries == {"selected_log_probs_and_entropy": {"reference": 4}}
    with pytest.raises(binding.strict_ops.StrictBindingError):
        modules[binding.MILES_SC_LOSS].selected_log_probs_and_entropy(
            logits, ids, vocab_size=vocab, sampling_support=True
        )


@pytest.mark.parametrize(
    ("module_name", "attr"),
    [
        (module_name, attr)
        for module_name, paths in binding.LOGP_PATHS.items()
        for attr, role in paths.items()
        if role.startswith("rejected")
    ],
)
def test_strict_rejects_every_unbound_logp_path(monkeypatch, fresh_state, module_name, attr):
    """Negative control: a trainer logprob path without a strict contract raises."""
    monkeypatch.setenv(env.STRICT, "1")
    modules = _logp_modules()
    binding.on_import(binding.MILES_K31_MODEL, _fake(binding.MILES_K31_MODEL, get_dsa_topk_fn=len))
    binding.on_import(module_name, modules[module_name])
    target = getattr(modules[module_name], attr)
    call = target.apply if attr == "RowLogProb" else target
    with pytest.raises(binding.strict_ops.StrictBindingError, match="without the strict WS2"):
        call(None, None)
    snap = binding.state().readback.snapshot()
    assert any("rejected" in f for f in snap["fallbacks"]) and not snap["fallback_free"]


def test_unbound_logp_paths_stay_native_for_non_k31_models(monkeypatch, fresh_state):
    monkeypatch.setenv(env.STRICT, "1")
    modules = _logp_modules()
    for name, module in modules.items():
        binding.on_import(name, module)
    assert not binding.k31_active()
    fused = modules[binding.MILES_FUSED_LOGP]
    assert fused.fused_log_probs_and_entropy() == "fused_log_probs_and_entropy-native"
    assert modules[binding.MILES_ROW_LOGP].RowLogProb.apply() == "row-native"
    sc = modules[binding.MILES_SC_LOSS]
    assert sc.selected_log_probs_and_entropy() == "selected_log_probs_and_entropy-native"


def test_passthrough_counts_each_logp_entry(monkeypatch, fresh_state):
    monkeypatch.setenv(env.TRAIN_MODE, "passthrough")
    modules = _logp_modules()
    binding.on_import(binding.MILES_K31_MODEL, _fake(binding.MILES_K31_MODEL, get_dsa_topk_fn=len))
    for name, module in modules.items():
        binding.on_import(name, module)
    assert modules[binding.MILES_MATH_UTILS].compute_log_probs() == "compute_log_probs-native"
    sc = modules[binding.MILES_SC_LOSS]
    assert sc.selected_log_probs_and_entropy() == "selected_log_probs_and_entropy-native"
    fused = modules[binding.MILES_FUSED_LOGP]
    assert fused.fused_log_probs_and_entropy() == "fused_log_probs_and_entropy-native"
    entries = binding.state().readback.snapshot()["ops"]["logp"]["entries"]
    assert entries["compute_log_probs"] == {"native": 1}
    assert entries["selected_log_probs_and_entropy"] == {"native": 1}
    assert entries["fused_log_probs.fused_log_probs_and_entropy"] == {"native": 1}


# ------------------------------------------------------------------ readback
def _rb(tmp_path, mode="strict", **backends):
    names = {**env.backend_names({}), **backends}
    return readback.Readback("trainer", mode=mode, backends=names, out_dir=tmp_path)


def test_readback_gate(tmp_path):
    rb = _rb(tmp_path)
    default = env.ARITH_BACKENDS[env.DEFAULT_ARITH]
    # ARITH v4-only groups stay native under the default and are not expected
    for op in [op for op in env.OP_GROUPS if default[op] != "native"]:
        assert not rb.snapshot()["fallback_free"]
        rb.visit(op, default[op], env.PROFILES[(op, default[op])])
    snap = rb.snapshot()
    assert snap["complete"] and snap["fallback_free"]
    assert snap["unbound"] == []
    rb.visit("kda", "triton")
    assert not rb.snapshot()["fallback_free"]


def test_readback_files_round_trip(tmp_path):
    rb = _rb(tmp_path)
    for op in env.OP_GROUPS:
        rb.visit(op, env.ARITH_BACKENDS[env.DEFAULT_ARITH][op], f"{op}-id")
    path = rb.flush()
    assert path is not None and path.name.startswith("trainer-r")
    other = readback.Readback(
        "rollout", mode="strict", backends=env.backend_names({}), out_dir=tmp_path
    )
    other.flush()
    records = readback.load(tmp_path)
    assert {r["side"] for r in records} == {"trainer", "rollout"}
    summary = readback.summarize(readback.load(tmp_path, side="trainer"))
    assert summary["processes"] == 1 and summary["fallback_free"]
    assert summary["ops"]["gemm"]["profiles"] == ["gemm-id"]
    assert not readback.summarize(records)["fallback_free"]
    json.dumps(summary)


def test_readback_fallback_and_audit(tmp_path):
    rb = _rb(tmp_path)
    rb.audit("logp", tokens=4, mismatched=1, max_abs=0.5)
    rb.audit("logp", unavailable="no kernel")
    rb.fallback("kda", "rejected cp")
    snap = rb.snapshot()
    assert snap["audit"]["logp"]["calls"] == 2 and snap["audit"]["logp"]["mismatched"] == 1
    assert snap["fallbacks"] == ["kda: rejected cp"] and not snap["fallback_free"]
    assert readback.summarize([]) == {
        "processes": 0,
        "complete": False,
        "fallback_free": False,
        "ops": {},
    }


def test_bootstrap_dir_is_not_a_package():
    assert not (Path(env.BOOTSTRAP_DIR) / "__init__.py").exists()
