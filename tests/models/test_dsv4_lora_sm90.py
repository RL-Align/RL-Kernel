# SPDX-License-Identifier: Apache-2.0
"""Exact DSv4 rollouts across graph reuse, weight updates, and small-M tile boundaries."""

import pytest
import torch

from rl_engine.models.deepseek_v4 import lora


@pytest.fixture
def hopper():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("SM90 only")
    from rl_engine.kernels.ops.cuda.matmul.deepgemm import deepgemm_available

    if not deepgemm_available():
        pytest.skip("pinned DeepGEMM required")


def _exact(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.isfinite(actual).all()
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


@pytest.mark.parametrize("m", [1, 2, 4, 8, 16, 17, 32, 64, 65, 127, 129, 256, 257, 2049])
@pytest.mark.parametrize("pair", [True, False])
@torch.no_grad()
def test_rank16_replay(hopper, monkeypatch, m, pair):
    monkeypatch.setenv("RLK_LORA_FUSED_EPILOGUE", "1")
    from rl_engine.backends.shared.triton.gemm.dsv4_lora_sm90 import up

    slices = [("wq_a", 0, 1024), ("wkv", 1024, 1536)] if pair else [("wq_b", 0, 32768)]
    d = 4096 if pair else 1024
    x = torch.randn(m, d, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(m, slices[-1][2] + 6, device="cuda", dtype=torch.bfloat16)[:, 3:-3]

    def fresh(seed):
        return {
            name: lora.LoraAdapter.init(
                d, hi - lo, 16, 19.75 if lo == 0 else -10.5, seed=lo + seed, zero_b=not seed
            )
            for name, lo, hi in slices
        }

    ads = fresh(0)
    lora.prepare_rollout_adapters([(ads, None)])
    if pair:
        assert ads["wq_a"].joint_a is ads["wkv"].joint_a

    def run():
        return lora.lora_apply(base, x, ads, slices=slices)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            _exact(run(), base)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = run()
        for seed in (11, 73, 11):
            ref = fresh(seed)
            for key, ad in ads.items():
                ad.a.copy_(ref[key].a)
                ad.b.copy_(ref[key].b)
            graph.replay()
            joint = lora._gemm_nt(x, ads["wq_a"].joint_a) if pair else None
            for i, (key, lo, hi) in enumerate(slices):
                ad = ref[key]
                a, b = lora._padded(ad)
                h = lora._gemm_nt(x, a)
                if pair:
                    _exact(joint[:, 64 * i : 64 * (i + 1)], h)
                expected = lora.lora_apply(base[:, lo:hi], x, ad)
                _exact(result[:, lo:hi], expected)
                # Cancel the full unrounded FP32 reference before BF16 conversion.
                # This catches accumulator differences hidden by ordinary BF16 rounding.
                acc = lora._gemm_nt(h.bfloat16(), b)
                cancelled = up(-acc, h[:, :16], ads[key].b, 1.0)
                _exact(cancelled, torch.zeros_like(cancelled))
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("rank", [16, 32, 64])
@torch.no_grad()
def test_distinct_mul_add(hopper, rank):
    from rl_engine.backends.shared.triton.gemm.dsv4_lora_sm90 import up

    h = torch.zeros((1, rank), device="cuda", dtype=torch.bfloat16)
    h[0, :2] = 1
    b = torch.zeros((129, rank), device="cuda", dtype=torch.bfloat16)
    b[:, 0] = 1
    b[:, 1] = -(2**-13)
    y = torch.full((1, 129), -1.0, device="cuda", dtype=torch.float32)
    _exact(up(y, h, b, 1 + 2**-13), torch.zeros_like(y, dtype=torch.bfloat16))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_base_tma(hopper, dtype):
    from rl_engine.backends.shared.triton.gemm.dsv4_lora_sm90 import _use_tma, up

    m, n = (2048, 16384) if dtype == torch.float32 else (1024, 4096)
    h = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, 64, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(m, n, device="cuda", dtype=dtype)
    assert _use_tma(base, h, b)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        scale = 0.37
        for _ in range(3):
            up(base, h, b, scale)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = up(base, h, b, scale)
        for _ in range(2):
            base.normal_()
            h.normal_()
            b.normal_()
            graph.replay()
            acc = lora._gemm_nt(h, b)
            _exact(result, (base.float() + acc * scale).bfloat16())
            _exact(up(-acc, h, b, 1.0), torch.zeros_like(result))

        # Fused multiply-add would leave a nonzero residual of -2**-26.
        h.zero_()[:, :2] = 1
        b.zero_()[:, 0] = 1
        b[:, 1] = -(2**-13)
        _exact(up(base.fill_(-1), h, b, 1 + 2**-13), torch.zeros_like(result))
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.parametrize("case", ["misaligned", "tail", "small", "fp32_h", "rank32"])
@torch.no_grad()
def test_fp32_base_fallback(hopper, case):
    from rl_engine.backends.shared.triton.gemm.dsv4_lora_sm90 import _use_tma, up

    m = {"tail": 1025, "small": 64}.get(case, 1024)
    n = 4096
    k = 32 if case == "rank32" else 64
    offset = int(case == "misaligned")
    base = torch.randn(m * n + offset, device="cuda", dtype=torch.float32)[offset:].view(m, n)
    dtype = torch.float32 if case == "fp32_h" else torch.bfloat16
    h = torch.randn(m, k, device="cuda", dtype=dtype)
    b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
    assert not _use_tma(base, h, b)
    hp, bp = (torch.nn.functional.pad(t, (0, 64 - k)) for t in (h.bfloat16(), b))
    acc = lora._gemm_nt(hp, bp)
    _exact(up(base, h, b, -0.37), (base + acc * -0.37).bfloat16())


@torch.no_grad()
def test_fp32_tma_batch_invariance(hopper, monkeypatch):
    from rl_engine.backends.shared.triton.gemm import dsv4_lora_sm90 as sm90

    if sm90.gluon is None:
        pytest.skip("Hopper Gluon unavailable")
    # Cross both the TMA size threshold and a partial row tile on the pointer path.
    m, n = 2112, 16448
    h = torch.randn(m, 64, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, 64, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(m, n, device="cuda", dtype=torch.float32)
    assert sm90._use_tma(base, h, b)
    used = []
    descriptor = sm90._descriptor

    def track(t):
        used.append(t.shape)
        return descriptor(t)

    monkeypatch.setattr(sm90, "_descriptor", track)
    result = sm90.up(base, h, b, -0.37)
    assert used
    used.clear()
    ref = (base + lora._gemm_nt(h, b) * -0.37).bfloat16()
    _exact(result, ref)
    for rows in (slice(0, 64), slice(63, 128), slice(0, 1024)):
        _exact(sm90.up(base[rows], h[rows], b, -0.37), result[rows])
    assert not used
    monkeypatch.setattr(sm90, "gluon", None)
    _exact(sm90.up(base, h, b, -0.37), result)

    monkeypatch.setattr(sm90, "TensorDescriptor", None)
    _exact(sm90.up(base, h, b, -0.37), result)


@torch.no_grad()
def test_pointer_fallback_without_tma(hopper, monkeypatch):
    from rl_engine.backends.shared.triton.gemm import dsv4_lora_sm90 as sm90

    base = torch.randn(1024, 4096, device="cuda", dtype=torch.bfloat16)
    h = torch.randn(1024, 64, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 64, device="cuda", dtype=torch.bfloat16)
    assert sm90._use_tma(base, h, b)
    monkeypatch.setattr(sm90, "gluon", None)
    monkeypatch.setattr(sm90, "TensorDescriptor", None)
    scale = -0.625
    expected = (base.float() + lora._gemm_nt(h, b) * scale).bfloat16()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _exact(sm90.up(base, h, b, scale), expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = sm90.up(base, h, b, scale)
        graph.replay()
        _exact(result, expected)
    torch.cuda.current_stream().wait_stream(stream)


@torch.no_grad()
def test_up_uses_operand_device(hopper):
    from rl_engine.backends.shared.triton.gemm.dsv4_lora_sm90 import up

    if torch.cuda.device_count() < 2:
        pytest.skip("second CUDA device required")
    device = torch.device("cuda:1")
    # Use exactly representable inputs and a closed-form reference. DeepGEMM's
    # process-local kernel cache can retain a driver handle from another device.
    base = torch.ones(17, 512, device=device, dtype=torch.bfloat16)
    h = torch.ones(17, 64, device=device, dtype=torch.bfloat16)
    b = torch.full((512, 64), 2, device=device, dtype=torch.bfloat16)
    ref = torch.full_like(base, 33)  # 1 + 64 * 2 * 0.25
    with torch.cuda.device(0):
        _exact(up(base, h, b, 0.25), ref)
        assert torch.cuda.current_device() == 0


@pytest.mark.parametrize("pair", [False, True])
@torch.no_grad()
def test_up_large_strided_base(hopper, pair):
    from rl_engine.backends.shared.triton.gemm.dsv4_lora_sm90 import up

    # The third row is beyond a signed 32-bit element offset. Touch only the
    # three logical rows of the roughly 4 GiB backing storage.
    widths = (128, 64) if pair else (192,)
    n = sum(widths)
    stride = (1 << 30) + 32
    base = torch.empty_strided((3, n), (stride, 1), device="cuda", dtype=torch.bfloat16)
    base.copy_(torch.randn(3, n, device="cuda", dtype=torch.bfloat16))
    h = torch.zeros(3, 128 if pair else 16, device="cuda", dtype=torch.float32)
    weights, scales, expected = [], (0.37, -0.625), []
    start = 0
    for index, width in enumerate(widths):
        b = torch.randn(width, 16, device="cuda", dtype=torch.bfloat16)
        raw = torch.randn(3, 16, device="cuda", dtype=torch.bfloat16)
        h[:, index * 64 : index * 64 + 16].copy_(raw)
        weights.append(b)
        hp, bp = (torch.nn.functional.pad(t, (0, 48)) for t in (raw, b))
        acc = lora._gemm_nt(hp, bp)
        expected.append((base[:, start : start + width].float() + acc * scales[index]).bfloat16())
        start += width
    second = (weights[1], scales[1]) if pair else None
    _exact(up(base, h, weights[0], scales[0], second=second), torch.cat(expected, dim=1))
