# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Grouped BF16 expert GEMM (P3b): fail-closed checks, autograd wiring, GPU bit properties."""

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from rl_engine.backends.cuda.moe import grouped_expert_gemm as gg

_GPU_REASON = gg.grouped_gemm_unsupported_reason() if torch.cuda.is_available() else "no CUDA"
gpu = pytest.mark.skipif(_GPU_REASON is not None, reason=f"grouped backend: {_GPU_REASON}")


def _randn(*shape: int, seed: int, device: str = "cuda") -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen).bfloat16().to(device)


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(_bits(a), _bits(b))


# ---------------------------------------------------------------- CPU: contract checks


def test_backend_id_is_stable():
    assert gg.grouped_gemm_backend_id() == "rlkernel.moe_grouped_gemm.torch_grouped_mm.v1"


def test_expert_offsets_are_int32_cumsum():
    offs = gg.expert_offsets(torch.tensor([3, 0, 2]))
    assert offs.dtype == torch.int32 and offs.tolist() == [3, 3, 5]


def test_cpu_tensors_fail_closed():
    x, w = _randn(5, 16, seed=0, device="cpu"), _randn(2, 8, 16, seed=1, device="cpu")
    offs = torch.tensor([2, 5], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="needs a CUDA tensor"):
        gg.grouped_expert_forward(x, w, offs)


@pytest.mark.parametrize(
    "x_dtype, offs, w_shape, error",
    [
        (torch.float32, [2, 5], (2, 8, 16), TypeError),
        (torch.bfloat16, [2.0, 5.0], (2, 8, 16), ValueError),
        (torch.bfloat16, [5], (2, 8, 16), ValueError),
        (torch.bfloat16, [2, 5], (2, 12, 16), ValueError),
    ],
)
def test_operand_checks(x_dtype, offs, w_shape, error):
    x = torch.zeros(5, w_shape[2], dtype=x_dtype)
    w = torch.zeros(*w_shape, dtype=torch.bfloat16)
    offs_t = torch.tensor(offs, dtype=torch.float32 if isinstance(offs[0], float) else torch.int32)
    with pytest.raises(error):
        gg.grouped_expert_forward(x, w, offs_t)


def test_autograd_wires_forward_and_both_gradients(monkeypatch):
    # CPU: torch's per-group fallback stands in for CUTLASS; this checks shapes and wiring.
    monkeypatch.setattr(gg, "_require_supported", lambda device: None)
    counts = torch.tensor([3, 0, 4])
    offs = gg.expert_offsets(counts)
    x = _randn(7, 16, seed=2, device="cpu").requires_grad_(True)
    w = _randn(3, 8, 16, seed=3, device="cpu").requires_grad_(True)
    dy = _randn(7, 8, seed=4, device="cpu")
    gg.grouped_expert_linear(x, w, offs).backward(dy)

    ref_x, ref_w = x.detach().float(), w.detach().float()
    rows = torch.repeat_interleave(torch.arange(3), counts)
    ref_y = torch.einsum("rk,rnk->rn", ref_x, ref_w[rows])
    ref_dx = torch.einsum("rn,rnk->rk", dy.float(), ref_w[rows])
    ref_dw = torch.zeros_like(ref_w).index_add_(0, rows, dy.float()[:, :, None] * ref_x[:, None, :])
    y = gg.grouped_expert_forward(x.detach(), w.detach(), offs)
    torch.testing.assert_close(y.float(), ref_y, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(x.grad.float(), ref_dx, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(w.grad.float(), ref_dw, rtol=2e-2, atol=2e-2)
    assert torch.count_nonzero(w.grad[1]) == 0


# ---------------------------------------------------------------- GPU: bit properties

E, N, K = 8, 256, 512


def _problem(counts: list[int], seed: int):
    rows = sum(counts)
    return (
        _randn(rows, K, seed=seed),
        _randn(E, N, K, seed=seed + 1),
        _randn(rows, N, seed=seed + 2),
        gg.expert_offsets(torch.tensor(counts)).cuda(),
    )


def _three(x, w, dy, offs):
    return (
        gg.grouped_expert_forward(x, w, offs),
        gg.grouped_expert_input_grad(dy, w, offs),
        gg.grouped_expert_weight_grad(x, dy, offs),
    )


@gpu
def test_matches_fp32_reference():
    counts = [5, 0, 1, 64, 300, 17, 0, 129]
    x, w, dy, offs = _problem(counts, seed=10)
    y, dx, dw = _three(x, w, dy, offs)
    rows = torch.repeat_interleave(torch.arange(E, device="cuda"), torch.tensor(counts).cuda())
    wf = w.float()
    torch.testing.assert_close(
        y.float(), torch.einsum("rk,rnk->rn", x.float(), wf[rows]), rtol=1e-2, atol=1e-2
    )
    torch.testing.assert_close(
        dx.float(), torch.einsum("rn,rnk->rk", dy.float(), wf[rows]), rtol=1e-2, atol=1e-2
    )
    ref_dw = torch.zeros_like(wf)
    for e, (lo, hi) in enumerate(
        zip(
            [0, *torch.tensor(counts).cumsum(0).tolist()[:-1]],
            torch.tensor(counts).cumsum(0).tolist(),
        )
    ):
        ref_dw[e] = dy[lo:hi].float().t() @ x[lo:hi].float()
    torch.testing.assert_close(dw.float(), ref_dw, rtol=2e-2, atol=5e-2)
    assert torch.count_nonzero(dw[1]) == 0 and torch.count_nonzero(dw[6]) == 0


@gpu
def test_run_to_run_bitwise():
    args = _problem([7, 33, 0, 250, 1, 64, 512, 3], seed=20)
    first, second = _three(*args), _three(*args)
    assert all(_same(a, b) for a, b in zip(first, second))


@gpu
@pytest.mark.parametrize("extra", [1, 31, 255, 2048])
def test_forward_and_input_grad_rows_do_not_depend_on_batch(extra):
    # Probe rows of expert 3 alone, then with `extra` more rows in expert 3 (before and
    # after the probe rows) and more rows in every other expert.
    probe_x, w, probe_dy = _randn(16, K, seed=30), _randn(E, N, K, seed=31), _randn(16, N, seed=32)
    alone_offs = gg.expert_offsets(torch.tensor([0, 0, 0, 16, 0, 0, 0, 0])).cuda()
    alone_y = gg.grouped_expert_forward(probe_x, w, alone_offs)
    alone_dx = gg.grouped_expert_input_grad(probe_dy, w, alone_offs)

    before = extra // 2
    counts = [extra] * E
    counts[3] = extra + 16
    rows = sum(counts)
    x, dy = _randn(rows, K, seed=33), _randn(rows, N, seed=34)
    start = 3 * extra + before
    x[start : start + 16], dy[start : start + 16] = probe_x, probe_dy
    offs = gg.expert_offsets(torch.tensor(counts)).cuda()
    y = gg.grouped_expert_forward(x, w, offs)[start : start + 16]
    dx = gg.grouped_expert_input_grad(dy, w, offs)[start : start + 16]
    assert _same(y, alone_y)
    assert _same(dx, alone_dx)


@gpu
def test_weight_grad_of_an_expert_ignores_other_experts():
    x_e, dy_e = _randn(40, K, seed=40), _randn(40, N, seed=41)
    alone = gg.grouped_expert_weight_grad(
        x_e, dy_e, gg.expert_offsets(torch.tensor([0, 40, 0, 0, 0, 0, 0, 0])).cuda()
    )[1]
    counts = [300, 40, 1, 0, 77, 1024, 5, 9]
    rows = sum(counts)
    x, dy = _randn(rows, K, seed=42), _randn(rows, N, seed=43)
    x[300:340], dy[300:340] = x_e, dy_e
    dw = gg.grouped_expert_weight_grad(x, dy, gg.expert_offsets(torch.tensor(counts)).cuda())
    assert _same(dw[1], alone)


# ---------------------------------------------------------------- GPU: G7 probe verdicts


def _probe_module():
    path = Path(__file__).resolve().parents[3] / "scripts" / "check_moe_g7_probe.py"
    spec = importlib.util.spec_from_file_location("check_moe_g7_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@gpu
@pytest.mark.parametrize("experts, expect_pass", [("grouped", True), ("splitk_control", True)])
def test_g7_probe_verdict(tmp_path, experts, expect_pass):
    probe = _probe_module()
    out = tmp_path / f"{experts}.json"
    rc = probe.main(
        [
            "--experts",
            experts,
            "--out",
            str(out),
            "--hidden",
            "256",
            "--ffn",
            "128",
            "--num-experts",
            "16",
            "--top-k",
            "4",
            "--tokens",
            "512",
            "--probe-tokens",
            "16",
            "--timing-tokens",
            "64",
            "--warmup",
            "1",
            "--repeats",
            "1",
        ]
    )
    payload = json.loads(out.read_text())
    assert payload["verdict"]["pass"] is expect_pass, payload.get("error", payload["verdict"])
    assert rc == 0
    if experts == "grouped":
        assert payload["environment"]["grouped_gemm_backend"] == gg.GROUPED_GEMM_BACKEND_ID
