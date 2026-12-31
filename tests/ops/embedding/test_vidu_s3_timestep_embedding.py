# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests of the Vidu S3 timestep embedding (``vidu-s3-temb-cuda-v1``) and the pinned table.

Synthetic weights only. Both GEMM profiles (``fused`` and ``det``) are compared with plain torch
within bf16 tolerance and bitwise against themselves across batch compositions and runs. The
``det`` profile (and every backward) needs the repo's det_gemm startup contract
(``CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1``) and is skipped without it.
"""

import pytest
import torch

from rl_engine.ops.embedding import vidu_s3_timestep_embedding as op

pytestmark = [pytest.mark.ws1, pytest.mark.cuda_only]

if not torch.cuda.is_available():
    pytest.skip("CUDA is required", allow_module_level=True)

try:
    from rl_engine.backends.cuda.embedding import vidu_s3_timestep_embedding as be

    _M = be.backend()
except Exception as exc:  # extension missing / JIT disabled
    pytest.skip(f"CUDA timestep-embedding backend unavailable: {exc}", allow_module_level=True)

DEV = "cuda"


def _weights(h=4096, seed=0, scale2=0.02):
    g = torch.Generator(device=DEV).manual_seed(seed)
    w1 = (torch.randn(h, 256, device=DEV, generator=g) * 0.05).bfloat16()
    b1 = (torch.randn(h, device=DEV, generator=g) * 0.1).bfloat16()
    w2 = (torch.randn(h, h, device=DEV, generator=g) * scale2).bfloat16()
    b2 = (torch.randn(h, device=DEV, generator=g) * 0.1).bfloat16()
    return w1, b1, w2, b2


def _times(m, seed=1):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.rand(m, device=DEV, generator=g).to(torch.bfloat16)


def _bits(x):
    return x.view(torch.int16)


def _det_error():
    try:
        w = _weights(256)
        op.vidu_s3_timestep_embedding(_times(2), *w, gemm="det")
    except RuntimeError as exc:
        return str(exc)
    return None


_DET_ERR = _det_error()


@pytest.fixture(params=["fused", "det"])
def gemm(request):
    if request.param == "det" and _DET_ERR is not None:
        pytest.skip(f"det_gemm contract unavailable: {_DET_ERR[:80]}")
    return request.param


@pytest.fixture
def det_only():
    if _DET_ERR is not None:
        pytest.skip(f"det_gemm contract unavailable: {_DET_ERR[:80]}")


def _emb(t, w, gemm, **kw):
    return op.vidu_s3_timestep_embedding(t, *w, gemm=gemm, **kw)


@pytest.mark.parametrize("m", [1, 3, 8, 64, 65, 300])
def test_features_bitwise_vs_torch_cuda(m):
    t = _times(m)
    assert torch.equal(_bits(_M.vidu_s3_temb_features(t)), _bits(op.timestep_features_reference(t)))


def test_features_released_schedule_bitwise():
    t = torch.tensor(op.AVATAR_TIMESTEPS + (0.9,), dtype=torch.bfloat16, device=DEV)
    assert torch.equal(_bits(_M.vidu_s3_temb_features(t)), _bits(op.timestep_features_reference(t)))


@pytest.mark.parametrize("h", [256, 512, 1024, 2048, 4096])
@pytest.mark.parametrize("m", [1, 5, 70])
def test_forward_close_to_torch(gemm, h, m):
    w = _weights(h)
    t = _times(m)
    out = _emb(t, w, gemm)
    ref = op.timestep_embedding_reference(t, *w)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("fp32_silu", [False, True])
def test_fp32_silu_flag_is_bit_identical(gemm, fp32_silu):
    w = _weights()
    t = _times(6)
    ref = op.vidu_s3_timestep_embedding(t, *w, impl="reference", fp32_silu=fp32_silu)
    ref2 = op.vidu_s3_timestep_embedding(t, *w, impl="reference", fp32_silu=not fp32_silu)
    assert torch.equal(ref, ref2)
    assert torch.equal(_emb(t, w, gemm, fp32_silu=fp32_silu), _emb(t, w, gemm))


def test_deterministic_run_to_run(gemm):
    w = _weights()
    t = _times(130)
    a = _emb(t, w, gemm)
    for _ in range(3):
        assert torch.equal(a, _emb(t, w, gemm))


def test_batch_invariance(gemm):
    w = _weights()
    t = _times(257)
    full = _emb(t, w, gemm)
    for lo, hi in [(0, 1), (5, 6), (60, 70), (255, 257), (0, 257), (64, 128)]:
        assert torch.equal(_emb(t[lo:hi].clone(), w, gemm), full[lo:hi])
    perm = torch.randperm(257, device=DEV, generator=torch.Generator(device=DEV).manual_seed(3))
    assert torch.equal(_emb(t[perm].contiguous(), w, gemm), full[perm])


def test_large_batch_rows_and_tail_tiles(gemm):
    w = _weights()
    t = _times(1100, seed=4)
    full = _emb(t, w, gemm)
    for m in (7, 9, 63, 65, 127, 129, 999):
        assert torch.equal(_emb(t[:m].contiguous(), w, gemm), full[:m])


def test_duplicate_times_give_identical_rows(gemm):
    w = _weights()
    t = torch.tensor([0.75, 0.0, 0.75, 1.0, 0.75], dtype=torch.bfloat16, device=DEV)
    out = _emb(t, w, gemm)
    assert torch.equal(out[0], out[2]) and torch.equal(out[0], out[4])


def test_empty_batch(gemm):
    w = _weights(256)
    out = _emb(torch.empty(0, dtype=torch.bfloat16, device=DEV), w, gemm)
    assert out.shape == (0, 256)


def _grads(m, h, gemm, seed=0):
    w = [p.clone().requires_grad_(True) for p in _weights(h, seed)]
    t = _times(m, seed + 1)
    out = op.vidu_s3_timestep_embedding(t, *w, gemm=gemm)
    dout = torch.randn(
        out.shape, device=DEV, generator=torch.Generator(device=DEV).manual_seed(9)
    ).bfloat16()
    out.backward(dout)
    return t, dout, [p.grad for p in w]


@pytest.mark.parametrize("m,h", [(1, 256), (7, 1024), (37, 4096), (600, 4096)])
def test_backward_vs_fp64(det_only, gemm, m, h):
    t, dout, grads = _grads(m, h, gemm)
    w = [p.detach().double().requires_grad_(True) for p in _weights(h)]
    feat = op.timestep_features_reference(t).double()
    hid = torch.nn.functional.silu(torch.nn.functional.linear(feat, w[0], w[1]))
    torch.nn.functional.linear(hid, w[2], w[3]).backward(dout.double())
    for name, g, r in zip(("dw1", "db1", "dw2", "db2"), grads, [p.grad for p in w], strict=True):
        err = (g.double() - r).abs().max() / r.abs().max()
        assert err < 2e-2, (name, float(err))


def test_backward_deterministic(det_only, gemm):
    _, _, g1 = _grads(129, 4096, gemm)
    _, _, g2 = _grads(129, 4096, gemm)
    for a, b in zip(g1, g2, strict=True):
        assert torch.equal(a, b)


def test_colsum_and_silu_bwd_kernels():
    x = (torch.randn(300, 512, device=DEV)).bfloat16()
    torch.testing.assert_close(
        _M.vidu_s3_temb_colsum(x).float(), x.float().sum(0), rtol=2e-2, atol=5e-2
    )
    pre = torch.randn(40, 256, device=DEV).bfloat16()
    dh = torch.randn(40, 256, device=DEV).bfloat16()
    p = pre.float().requires_grad_(True)
    torch.nn.functional.silu(p).backward(dh.float())
    torch.testing.assert_close(
        _M.vidu_s3_temb_silu_bwd(dh, pre).float(), p.grad, rtol=2e-2, atol=2e-2
    )


def test_no_grad_path_saves_nothing(gemm):
    w = _weights(256)
    t = _times(4)
    with torch.no_grad():
        out = _emb(t, w, gemm)
    assert not out.requires_grad


def test_fail_closed(gemm):
    w = _weights(256)
    t = _times(4)
    with pytest.raises(TypeError):
        op.vidu_s3_timestep_embedding(t.float(), *w, gemm=gemm)
    with pytest.raises(TypeError):
        op.vidu_s3_timestep_embedding(t, w[0].float(), *w[1:], gemm=gemm)
    with pytest.raises(ValueError):
        op.vidu_s3_timestep_embedding(t, w[0][:, :128], *w[1:], gemm=gemm)
    with pytest.raises(ValueError):
        op.vidu_s3_timestep_embedding(t, *w, impl="nope")
    with pytest.raises(ValueError):
        op.vidu_s3_timestep_embedding(t, *w, gemm="nope")
    with pytest.raises(TypeError):
        op.vidu_s3_timestep_embedding(t, *w, fp32_silu=1)
    if gemm == "fused":
        with pytest.raises((RuntimeError, ValueError)):
            op.vidu_s3_timestep_embedding(t, *_weights(384), gemm="fused")  # 384 unsupported


def test_det_without_contract_fails_closed():
    if _DET_ERR is None:
        pytest.skip("det_gemm contract is available in this process")
    with pytest.raises(RuntimeError):
        op.vidu_s3_timestep_embedding(_times(2), *_weights(256), gemm="det")


# --------------------------------------------------------------------------- pinned table
def test_released_schedule():
    assert op.released_schedule("avatar") == (0.0, 0.75, 0.953125, 1.0)
    assert op.released_schedule("editing") == (0.0, 0.75, 1.0)
    assert op.released_schedule("avatar", 0.5) == (0.0, 0.75, 0.953125, 1.0, 0.5)
    with pytest.raises(ValueError):
        op.released_schedule("editing", 0.5)
    with pytest.raises(ValueError):
        op.released_schedule("other")


def test_pinned_table_build_lookup_identity():
    w = _weights(512)
    tab = op.PinnedTimestepTable.build(*w, task="avatar")
    assert tab.table.device.type == "cpu" and tab.table.dtype == torch.bfloat16
    assert tab.table.shape == (4, 512) and tab.identity.fp32_silu is True
    assert tab.identity.schedule == op.AVATAR_TIMESTEPS and len(tab.identity.sha256) == 64
    assert tab.verify()
    assert torch.equal(tab.lookup(2), tab.table[2])
    assert tab.step_index(0.953125) == 2
    with pytest.raises(KeyError):
        tab.step_index(0.5)
    with pytest.raises(IndexError):
        tab.lookup(4)
    again = op.PinnedTimestepTable.build(*w, task="avatar")
    assert again.identity.sha256 == tab.identity.sha256
    ed = op.PinnedTimestepTable.build(*w, task="editing")
    assert ed.table.shape[0] == 3 and ed.identity.fp32_silu is False


def test_pinned_table_detects_tampering():
    w = _weights(256)
    tab = op.PinnedTimestepTable.build(*w, task="editing")
    bad = tab.table.clone()
    bad[0, 0] = bad[0, 0] + 1
    with pytest.raises(ValueError):
        op.PinnedTimestepTable(bad, tab.identity)


def test_cpu_table_is_close_to_gpu_recompute():
    """The CPU table and the GPU recompute agree to bf16 rounding noise but are not asserted
    bitwise equal -- that difference is why strict mode looks the table up."""
    w = _weights(1024)
    tab = op.PinnedTimestepTable.build(*w, task="avatar")
    t = torch.tensor(tab.identity.schedule, dtype=torch.bfloat16, device=DEV)
    gpu = op.vidu_s3_timestep_embedding(t, *w, gemm="fused").cpu()
    rep = op.recompute_difference(tab.table, gpu)
    assert rep["total_elements"] == 4 * 1024
    torch.testing.assert_close(gpu.float(), tab.table.float(), rtol=3e-2, atol=3e-2)
