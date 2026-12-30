# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""GPU parity: the cached-algorithm cuBLASLt op gives torch.mm's bits under cuBLASLt."""

import pytest
import torch

from rl_engine.backends.extension import _C

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or _C is None or not hasattr(_C, "det_gemm_cublaslt_cached_mm"),
    reason="needs CUDA and an extension built with det_gemm_cublaslt.cpp",
)


@pytest.fixture(autouse=True)
def _cublaslt_preference():
    previous = torch.backends.cuda.preferred_blas_library()
    reduced = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    torch.backends.cuda.preferred_blas_library("cublaslt")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    _C.det_gemm_cublaslt_cache_clear()
    yield
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced
    torch.backends.cuda.preferred_blas_library(previous)


def _randn(*shape: int, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen).bfloat16().cuda()


def _bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16)


def _assert_same(got: torch.Tensor, expected: torch.Tensor) -> None:
    assert got.shape == expected.shape
    assert torch.equal(_bits(got), _bits(expected))


# Expert shapes (Qwen3-30B-A3B: H 2048, FFN 768, gate_up 1536) and edge sizes.
SHAPES = [
    (1, 1536, 2048),
    (4, 1536, 2048),
    (37, 2048, 768),
    (256, 2048, 768),
    (2048, 1536, 2048),
    (3, 24, 40),
    (5, 1, 64),
    (6, 32, 1),
]


@pytest.mark.parametrize("m, n, k", SHAPES)
def test_forward_bits_match_torch_mm(m, n, k):
    a, weight = _randn(m, k, seed=1), _randn(n, k, seed=2)
    expected = torch.mm(a, weight.t())
    for _ in range(2):  # first call builds the plan, second reuses it
        _assert_same(_C.det_gemm_cublaslt_cached(a, weight), expected)
    plans, heuristics, hits = _C.det_gemm_cublaslt_cache_stats()
    assert plans == 1 and heuristics == 1 and hits == 1


@pytest.mark.parametrize("m, n, k", SHAPES)
def test_gradient_bits_match_torch_mm(m, n, k):
    x, weight, grad_out = _randn(m, k, seed=3), _randn(n, k, seed=4), _randn(m, n, seed=5)
    # Input gradient dX = dY @ W and weight gradient dW = dY.T @ X, as det_gemm.py calls them.
    _assert_same(_C.det_gemm_cublaslt_cached_mm(grad_out, weight), torch.mm(grad_out, weight))
    _assert_same(_C.det_gemm_cublaslt_cached_mm(grad_out.t(), x), torch.mm(grad_out.t(), x))


@pytest.mark.parametrize("t1, t2", [(False, False), (False, True), (True, False), (True, True)])
def test_every_dense_layout_matches_torch_mm(t1, t2):
    mat1 = _randn(48, 96, seed=6) if not t1 else _randn(96, 48, seed=6).t()
    mat2 = _randn(96, 80, seed=7) if not t2 else _randn(80, 96, seed=7).t()
    _assert_same(_C.det_gemm_cublaslt_cached_mm(mat1, mat2), torch.mm(mat1, mat2))


def test_misaligned_operands_get_their_own_plan():
    big, weight = _randn(65, 2048, seed=8), _randn(1536, 2048, seed=9)
    # An offset of 1 element (2 bytes) changes the operand alignment class.
    a = big.flatten()[2048 + 1 : 2048 + 1 + 8 * 2048].view(8, 2048)
    assert a.data_ptr() % 4 == 2
    _assert_same(_C.det_gemm_cublaslt_cached(a, weight), torch.mm(a, weight.t()))
    _assert_same(_C.det_gemm_cublaslt_cached(big[:8], weight), torch.mm(big[:8], weight.t()))
    assert _C.det_gemm_cublaslt_cache_stats()[0] == 2


def test_out_argument_and_fallbacks():
    a, weight = _randn(16, 256, seed=10), _randn(512, 256, seed=11)
    out = torch.empty(16, 512, dtype=torch.bfloat16, device="cuda")
    assert _C.det_gemm_cublaslt_cached(a, weight, out).data_ptr() == out.data_ptr()
    _assert_same(out, torch.mm(a, weight.t()))
    assert _C.det_gemm_cublaslt_cache_stats()[0] == 1
    # Fallbacks to at::mm: non-dense operand, FP32, empty operand, non-contiguous out.
    strided = _randn(16, 512, seed=12)[:, ::2]
    assert not strided.is_contiguous() and not strided.t().is_contiguous()
    _assert_same(_C.det_gemm_cublaslt_cached(strided, weight), torch.mm(strided, weight.t()))
    assert torch.equal(
        _C.det_gemm_cublaslt_cached(a.float(), weight.float()),
        torch.mm(a.float(), weight.float().t()),
    )
    empty = a[:0]
    assert _C.det_gemm_cublaslt_cached(empty, weight).shape == (0, 512)
    out_t = torch.empty(512, 16, dtype=torch.bfloat16, device="cuda").t()
    _C.det_gemm_cublaslt_cached(a, weight, out_t)
    _assert_same(out_t, torch.mm(a, weight.t()))
    assert _C.det_gemm_cublaslt_cache_stats()[0] == 1


@pytest.mark.parametrize("allow_split_k", [True, False])
def test_reduction_settings_follow_torch(allow_split_k):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, allow_split_k)
    for m in (1, 5, 300):
        a, weight = _randn(m, 2048, seed=m), _randn(1024, 2048, seed=m + 1)
        _assert_same(_C.det_gemm_cublaslt_cached(a, weight), torch.mm(a, weight.t()))
        grad_out = _randn(m, 1024, seed=m + 2)
        _assert_same(_C.det_gemm_cublaslt_cached_mm(grad_out.t(), a), torch.mm(grad_out.t(), a))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="the strict cublaslt_nosplitk backend is SM90 only",
)
def test_strict_linear_autograd_is_bitwise_with_and_without_cache(monkeypatch):
    import os

    from rl_engine.backends.cuda.gemm import det_gemm

    if (
        os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":16:8"
        or os.environ.get("CUBLASLT_WORKSPACE_SIZE") != "1"
    ):
        pytest.skip("needs the cublaslt_nosplitk process-start environment")
    monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", "cublaslt_nosplitk")
    x0, w0, g = _randn(37, 768, seed=20), _randn(2048, 768, seed=21), _randn(37, 2048, seed=22)

    def run(cache: str):
        monkeypatch.setenv("RL_KERNEL_DET_GEMM_LT_CACHE", cache)
        x = x0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        y = det_gemm._DetLinearFn.apply(x, w)
        y.backward(g)
        return y.detach(), x.grad, w.grad

    reference = run("0")
    before = _C.det_gemm_cublaslt_cache_stats()[2] + _C.det_gemm_cublaslt_cache_stats()[1]
    cached = run("1")
    after = _C.det_gemm_cublaslt_cache_stats()[2] + _C.det_gemm_cublaslt_cache_stats()[1]
    assert after - before == 3  # forward, input gradient, weight gradient
    for got, expected in zip(cached, reference):
        _assert_same(got, expected)


def test_own_workspace_per_stream_and_bits_on_a_side_stream():
    # The op keeps its own cuBLASLt handle and one workspace per (device, stream), so it never
    # asks torch for them per call (torch 2.10-2.12 re-parse CUBLAS_WORKSPACE_CONFIG there).
    a, weight = _randn(37, 768, seed=30), _randn(2048, 768, seed=31)
    expected = torch.mm(a, weight.t())
    _assert_same(_C.det_gemm_cublaslt_cached(a, weight), expected)
    handles, free, spaces = _C.det_gemm_cublaslt_resources()
    assert handles >= 1 and spaces >= 1
    for _ in range(3):
        _assert_same(_C.det_gemm_cublaslt_cached(a, weight), expected)
    assert _C.det_gemm_cublaslt_resources() == [handles, free, spaces]

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        got = [_C.det_gemm_cublaslt_cached(a, weight) for _ in range(3)]
    torch.cuda.current_stream().wait_stream(side)
    for out in got:
        _assert_same(out, expected)
    assert _C.det_gemm_cublaslt_resources() == [handles, free, spaces + 1]


def test_cuda_graph_replay_is_bitwise():
    a, weight = _randn(64, 2048, seed=32), _randn(1536, 2048, seed=33)
    expected = torch.mm(a, weight.t())
    static_a = a.clone()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # warm up the plan outside capture
        _C.det_gemm_cublaslt_cached(static_a, weight)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = _C.det_gemm_cublaslt_cached(static_a, weight)
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        _assert_same(static_out, expected)
    static_a.copy_(_randn(64, 2048, seed=34))
    graph.replay()
    torch.cuda.synchronize()
    _assert_same(static_out, torch.mm(static_a, weight.t()))


@pytest.fixture
def plan_limit():
    previous = _C.det_gemm_cublaslt_cache_set_limit(2)
    yield 2
    _C.det_gemm_cublaslt_cache_set_limit(previous)


def test_the_least_recently_used_plan_is_dropped(plan_limit):
    weight = _randn(1536, 2048, seed=40)
    inputs = {m: _randn(m, 2048, seed=m) for m in (3, 5, 7)}

    def call(m: int) -> tuple[int, int]:
        """Heuristic queries and cache hits that one call of this row count adds."""

        before = _C.det_gemm_cublaslt_cache_stats()
        _assert_same(
            _C.det_gemm_cublaslt_cached(inputs[m], weight), torch.mm(inputs[m], weight.t())
        )
        after = _C.det_gemm_cublaslt_cache_stats()
        assert after[0] <= plan_limit
        return after[1] - before[1], after[2] - before[2]

    assert call(3) == (1, 0)
    assert call(5) == (1, 0)
    assert call(3) == (0, 1)  # 5 is now the least recently used
    assert call(7) == (1, 0)  # drops 5
    assert call(3) == (0, 1)
    assert call(5) == (1, 0)  # built again with the same bits, drops 7
    assert call(3) == (0, 1)


def test_changing_token_counts_stay_within_the_limit(plan_limit):
    x, weight = _randn(64, 768, seed=41), _randn(1024, 768, seed=42)
    grad_out = _randn(64, 1024, seed=43)
    for m in range(1, 65):  # forward, input gradient and weight gradient: three plans per count
        a, dy = x[:m], grad_out[:m]
        _assert_same(_C.det_gemm_cublaslt_cached(a, weight), torch.mm(a, weight.t()))
        _assert_same(_C.det_gemm_cublaslt_cached_mm(dy, weight), torch.mm(dy, weight))
        _assert_same(_C.det_gemm_cublaslt_cached_mm(dy.t(), a), torch.mm(dy.t(), a))
    assert _C.det_gemm_cublaslt_cache_stats()[0] == plan_limit


def test_lowering_the_limit_drops_plans_and_an_invalid_limit_is_refused(plan_limit):
    weight = _randn(512, 256, seed=44)
    for m in (3, 5):
        _C.det_gemm_cublaslt_cached(_randn(m, 256, seed=m), weight)
    assert _C.det_gemm_cublaslt_cache_stats()[0] == 2
    assert _C.det_gemm_cublaslt_cache_set_limit(1) == 2
    assert _C.det_gemm_cublaslt_cache_stats()[0] == 1
    with pytest.raises(RuntimeError, match="must be at least 1"):
        _C.det_gemm_cublaslt_cache_set_limit(0)
    assert _C.det_gemm_cublaslt_cache_set_limit(plan_limit) == 1


def test_a_captured_graph_outlives_its_dropped_plan(plan_limit):
    a, weight = _randn(64, 2048, seed=45), _randn(1536, 2048, seed=46)
    static_a = a.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = _C.det_gemm_cublaslt_cached(static_a, weight)
    for m in (3, 5, 7):  # more plans than the limit: the captured one is gone
        _C.det_gemm_cublaslt_cached(a[:m], weight)
    queries = _C.det_gemm_cublaslt_cache_stats()[1]
    for seed in (47, 48):
        static_a.copy_(_randn(64, 2048, seed=seed))
        graph.replay()
        torch.cuda.synchronize()
        _assert_same(static_out, torch.mm(static_a, weight.t()))
    assert _C.det_gemm_cublaslt_cache_stats()[1] == queries  # replay does not need the plan
    _C.det_gemm_cublaslt_cached(static_a, weight)
    assert _C.det_gemm_cublaslt_cache_stats()[1] == queries + 1


def test_concurrent_threads_on_own_streams_and_handle_reuse():
    # Each thread runs on its own stream (its own workspace); handles go back to the pool
    # when a thread exits, so a second round of threads creates no new handles.
    import threading

    a, weight = _randn(256, 2048, seed=35), _randn(768, 2048, seed=36)
    expected = torch.mm(a, weight.t())
    torch.cuda.synchronize()

    def round_of_threads(count: int) -> list[bool]:
        results: list[bool] = [False] * count
        # Every thread holds its handle until all have one, so the round needs `count` handles
        # at once (otherwise a fast thread returns its handle and a later one reuses it).
        holding = threading.Barrier(count)

        def work(i: int) -> None:
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream):
                outs = [_C.det_gemm_cublaslt_cached(a, weight) for _ in range(20)]
            stream.synchronize()
            results[i] = all(torch.equal(_bits(o), _bits(expected)) for o in outs)
            holding.wait(timeout=30)

        threads = [threading.Thread(target=work, args=(i,)) for i in range(count)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results

    def settled(min_free: int) -> list[int]:
        # Thread.join() returns before the OS thread has run its thread_local destructors,
        # which is where a thread hands its handle back; wait for that.
        import time

        deadline = time.monotonic() + 5.0
        state = _C.det_gemm_cublaslt_resources()
        while state[1] < min_free and time.monotonic() < deadline:
            time.sleep(0.01)
            state = _C.det_gemm_cublaslt_resources()
        return state

    assert all(round_of_threads(4))
    created, free, spaces = settled(4)
    assert free >= 4  # the four worker threads returned their handles on exit
    assert all(round_of_threads(4))
    created2, free2, spaces2 = settled(free)
    assert created2 == created and free2 == free  # reused, none created
    assert spaces2 >= spaces  # one workspace per new stream; never shared across streams
