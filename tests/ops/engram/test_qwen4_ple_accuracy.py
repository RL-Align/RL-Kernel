# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Test the measurement protocol independently of device qualification."""

import pytest
import torch

from benchmarks.operators.embedding.qualify_qwen4_ple import controlled, measure, qualify
from rl_engine.contracts.numerical import load_contract


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink"])
def test_compare_preserves_baseline(tmp_path, monkeypatch, alias):
    from benchmarks.operators.embedding import qualify_qwen4_ple as runner

    baseline = tmp_path / "baseline.json"
    baseline.write_text("[]")
    output = tmp_path / "report.json"
    if alias == "same":
        output = baseline
    elif alias == "symlink":
        output.symlink_to(baseline)
    else:
        output.hardlink_to(baseline)
    monkeypatch.setattr(
        "sys.argv",
        ["qualify", "--cpu-smoke", "--compare", str(baseline), "--output", str(output)],
    )
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2
    assert baseline.read_text() == "[]"


def test_compare_missing_baseline_cannot_create_itself(tmp_path, monkeypatch):
    from benchmarks.operators.embedding import qualify_qwen4_ple as runner

    missing = str(tmp_path / "missing.json")
    monkeypatch.setattr(
        "sys.argv", ["qualify", "--cpu-smoke", "--compare", missing, "--output", missing]
    )
    with pytest.raises(FileNotFoundError):
        runner.main()
    assert not list(tmp_path.iterdir())


def test_accuracy_preserves_fp32_reference_and_distinct_gradient_rows():
    contract = load_contract()
    a = torch.tensor([0.0, 1.0], dtype=torch.bfloat16)
    ref = torch.tensor([0.075, 1.0001])
    f = measure(contract, "key.out", a, ref)
    g = measure(contract, "key.d_weight", a, ref, True)
    assert f["outside_tolerance"] == 1 and not f["passed"]
    assert g["passed"] and g["outside_tolerance"] == 0
    assert f["fp32_bit_mismatches"] == 2
    assert not f["proposed_class"]
    with pytest.raises(ValueError):
        measure(contract, "key.out", a, ref.bfloat16())


def test_accuracy_refuses_nonfinite_and_checks_lookup_signed_zero():
    a = torch.tensor([-0.0], dtype=torch.bfloat16)
    assert not measure(load_contract(), "lookup.rows", a, torch.zeros(1))["passed"]
    bad = measure(load_contract(), "conv.out", a, torch.tensor([float("nan")]))
    assert bad["nonfinite"] == 1 and not bad["passed"] and bad["proposed_class"]


def test_control_restores_precision_even_after_failure():
    prev = torch.get_float32_matmul_precision()
    old = torch.backends.cudnn.allow_tf32
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(RuntimeError, match="sentinel"), controlled("cpu"):
            assert not torch.backends.cuda.matmul.allow_tf32
            assert not torch.backends.cudnn.allow_tf32
            assert (torch.ones(2, 2) @ torch.ones(2, 2)).dtype == torch.float32
            raise RuntimeError("sentinel")
        assert (torch.ones(2, 2) @ torch.ones(2, 2)).dtype == torch.bfloat16
    assert torch.get_float32_matmul_precision() == prev
    assert torch.backends.cudnn.allow_tf32 == old


def test_cpu_protocol_covers_every_trainable_pipeline_input():
    with controlled("cpu"):
        result = qualify("cpu", 3, 4, 92311)
    names = {r["name"] for r in result["rows"]}
    assert {
        f"pipeline.d_{k}" for k in ("hidden", "key", "value", "nk", "nq", "nc", "conv", "history")
    } <= names
    assert "pipeline.d_table" not in names
    assert all(d["bits"] == 0 for d in result["native"].values())
    assert result["default_vs_eager"] == {k: result["native"][k] for k in ("residual", "state")}
    rounding = result["residual_rounding"]
    assert rounding["elements"] == 3 * 4 * 4
    assert 0 < rounding["bits"] < rounding["elements"]
    assert rounding["max_abs"] > 0


def test_wide_gradient_boundaries_on_cpu(monkeypatch):
    """Replay the smoke fixture with eager math behind the CUDA branch's casts."""
    from benchmarks.operators.embedding import qualify_qwen4_ple as runner
    from rl_engine.kernels.ops.cuda.engram import qwen4_ple as cuda
    from rl_engine.kernels.ops.pytorch.engram import qwen4_ple as eager

    def project(embed, weight):
        return torch.nn.functional.linear(embed.float(), weight.float())

    def conv(*args, offsets, **kwargs):
        assert offsets is None
        return eager.dilated_conv(*args, **kwargs)

    def gate(*args):
        outputs = eager.ple_gate_reference(*(t.float() for t in args))
        return tuple(t.to(args[0].dtype) for t in outputs)

    def pipeline(x, ids, weights, lengths, *, state, mask):
        if x.dtype == torch.float32:
            return eager.ple_forward(x, ids, weights, lengths, state=state, mask=mask)
        embed = eager.lookup_rows(weights.table, ids, device=x.device)
        return cuda._wide_branch(embed, x, weights, lengths, 3, 1e-6, state, mask)

    monkeypatch.setattr(cuda._WideProjection, "apply", project)
    monkeypatch.setattr(cuda, "ple_gate_cuda", eager.ple_gate_reference)
    monkeypatch.setattr(cuda, "_ple_conv_cuda", conv)
    monkeypatch.setattr(runner, "ple_gate_reference", gate)
    monkeypatch.setattr(runner, "ple_forward", pipeline)
    with controlled("cpu"):
        rows = qualify("cpu", 8, 16, 92311)["rows"]
    gradients = [r for r in rows if r["name"].startswith(("gate.d_", "pipeline.d_"))]
    assert len(gradients) == 14
    assert not [r for r in gradients if not r["passed"]]


@pytest.mark.parametrize("tokens", [0, 5])
def test_wide_projection_wiring_with_cpu_gemm(monkeypatch, tokens):
    from contextlib import nullcontext

    from rl_engine.backends.shared.triton.gemm import det_gemm
    from rl_engine.kernels.ops.cuda.engram.qwen4_ple import _WideProjection

    monkeypatch.setattr(det_gemm, "_triton_gemm_fp32", lambda a, b: a.float() @ b.float())
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(
        "rl_engine.kernels.ops.cuda.engram.qwen4_ple._wide_weight_grad",
        lambda g, e: (g.t() @ e.float()).bfloat16(),
    )
    embed = torch.randn(tokens, 7, dtype=torch.bfloat16)
    weight = torch.randn(13, 7, dtype=torch.bfloat16, requires_grad=True)
    out = _WideProjection.apply(embed, weight)
    assert out.dtype == torch.float32
    dy = torch.randn_like(out)
    (grad,) = torch.autograd.grad(out, weight, dy)
    assert torch.equal(grad, (dy.t() @ embed.float()).bfloat16())
    with pytest.raises(ValueError, match="frozen"):
        _WideProjection.apply(embed.requires_grad_(), weight)


def test_cuda_default_profile_is_wide():
    from inspect import signature

    from rl_engine.kernels.ops.cuda.engram.qwen4_ple import ple_forward_cuda

    assert "wide" not in signature(ple_forward_cuda).parameters


@pytest.mark.parametrize("tokens", [0, 1, 31, 32, 33, 65])
def test_weight_grad_trials(monkeypatch, tokens):
    from benchmarks.operators.embedding.profile_qwen4_ple import weight_grad, require_same_bytes
    from rl_engine.backends.shared.triton.gemm import det_gemm as gemm

    class CpuLaunch:
        def __getitem__(self, grid):
            assert grid in ((2, 1), (3, 1))

            def launch(a, b, out, m, n, k, *strides, **options):
                if grid == (3, 1):
                    assert (options["BLOCK_M"], options["BLOCK_N"]) == (32, 64)
                    assert out.dtype == torch.bfloat16 and a.t().is_contiguous()
                assert (m, n, k) == (67, 13, tokens)
                assert strides == a.stride() + b.stride() + out.stride()
                assert options["PROMOTE_INPUTS"] and options["BLOCK_K"] == 32
                out.copy_(a.float() @ b.float())

            return launch

    cuda = torch.cuda.is_available() and not torch.version.hip
    if not cuda:
        monkeypatch.setattr(gemm, "_det_gemm_fp32_kernel", CpuLaunch(), raising=False)
    device = "cuda" if cuda else "cpu"
    dy = torch.randn(tokens, 67, device=device)
    embed = torch.randn(tokens, 13, device=device, dtype=torch.bfloat16)
    expected = (
        gemm._triton_gemm_fp32(dy.t(), embed).bfloat16()
        if cuda and tokens
        else (dy.t() @ embed.float()).bfloat16()
    )
    from rl_engine.kernels.ops.cuda.engram.qwen4_ple import _wide_weight_grad

    for grad in (dy, dy.t().contiguous().t(), dy[:, :1].expand_as(dy)):
        ref = (
            gemm._triton_gemm_fp32(grad.t(), embed).bfloat16()
            if cuda and tokens
            else (grad.t() @ embed.float()).bfloat16()
        )
        require_same_bytes("integrated", (_wide_weight_grad(grad, embed),), (ref,))
    for store in (False, True):
        for stride in (False, True):
            actual = weight_grad(dy, embed, direct_store=store, strided=stride)
            require_same_bytes("gradient", (actual,), (expected,))


def test_trial_rejects_signed_zero():
    from benchmarks.operators.embedding.profile_qwen4_ple import require_same_bytes

    with pytest.raises(AssertionError):
        require_same_bytes("gradient", (torch.tensor([-0.0]),), (torch.tensor([0.0]),))


def test_projection_trials_bind_independent_backward_graphs(monkeypatch):
    from contextlib import nullcontext

    from benchmarks.operators.embedding import profile_qwen4_ple as bench
    from rl_engine.backends.shared.triton.gemm import det_gemm
    from rl_engine.kernels.ops.cuda.engram import qwen4_ple as ple

    def mm(a, b):
        return a.float() @ b.float()

    calls = []

    def trial(g, e, *, direct_store, strided):
        calls.append((direct_store, strided))
        return mm(g.t(), e).bfloat16()

    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(
        "rl_engine.kernels.ops.cuda.engram.qwen4_ple._wide_weight_grad",
        lambda g, e: (g.t() @ e.float()).bfloat16(),
    )
    monkeypatch.setattr(det_gemm, "_triton_gemm_fp32", mm)
    monkeypatch.setattr(bench, "weight_grad", trial)
    monkeypatch.setattr(bench, "paired", lambda cases, *_: [f() for f in cases.values()])
    embed = torch.randn(5, 7, dtype=torch.bfloat16)
    weights = tuple(torch.randn(n, 7, dtype=torch.bfloat16, requires_grad=True) for n in (9, 3))
    original = ple._WideProjection

    def build():
        return tuple(ple._WideProjection.apply(embed, w) for w in weights)

    def vjp(outputs):
        return torch.autograd.grad(sum(y.sum() for y in outputs), weights, retain_graph=True)

    bench.projection_trials(embed, *weights, build, vjp, build(), 1, 1)
    assert ple._WideProjection is original
    assert calls[-6:] == [(True, False)] * 2 + [(False, True)] * 2 + [(True, True)] * 2


@pytest.mark.parametrize("height", [4, 8])
def test_sampled_checkpoint_shard_views(height):
    from benchmarks.operators.embedding.check_qwen4_ple_checkpoint import sampled_table

    ids = [0, 1, 3, 4, 7, 8, 9]
    rows = torch.arange(21, dtype=torch.bfloat16).reshape(7, 3)
    table = sampled_table(ids, rows, 4, height, 3, 10)
    actual = table.lookup(torch.tensor(ids)[:, None], device=torch.device("cpu"))
    assert torch.equal(actual.view(torch.int16), rows.view(torch.int16))
    with pytest.raises(ValueError):
        table.lookup(torch.tensor([[10]]), device=torch.device("cpu"))
