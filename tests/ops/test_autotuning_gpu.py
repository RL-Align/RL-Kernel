# SPDX-License-Identifier: Apache-2.0
"""Run unchanged on CUDA and ROCm; CPU environments skip hardware validation."""

import pytest
import torch

pytest.importorskip("triton")
from rl_engine.backends.shared.triton import autotuning  # noqa: E402
from rl_engine.platforms.autotuner import PersistentAutotuner  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm required")


@pytest.fixture
def tuning(monkeypatch, tmp_path):
    """Enable auto-mode tuning with a fresh tuner cached in ``tmp_path``."""
    monkeypatch.setenv("RL_KERNEL_MODE", "auto")
    monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "1")
    monkeypatch.setattr(autotuning, "_TUNER", PersistentAutotuner(tmp_path))
    return tmp_path


def equal_bits(a, b):
    """Assert both tensors have the same dtype, shape and bytes."""
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _case(name, dtype):
    """Return ``(op, inputs)`` for ``name`` with small odd-sized or strided tensors."""

    def tensor(shape):
        """Create a random CUDA tensor of ``shape`` that requires gradients."""
        return torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)

    if name in ("silu", "swiglu", "swiglu_packed"):
        from rl_engine.backends.shared.triton.activation.swiglu import TritonSiLUOp, TritonSwiGLUOp
        from rl_engine.contracts.operators.activation import SwiGLUPackedOrder

        x = tensor((3, 1030))[:, ::2]
        if name == "silu":
            return TritonSiLUOp(), (x,)
        swiglu = TritonSwiGLUOp()
        # TritonSwiGLUOp takes keyword arguments only.
        if name == "swiglu":
            return (lambda gate, up: swiglu(gate=gate, up=up)), (x, tensor(x.shape))
        return (
            lambda packed: swiglu(packed_input=packed, packed_order=SwiGLUPackedOrder.UP_GATE)
        ), (tensor((3, 2 * 515)),)
    if name == "rope":
        from rl_engine.backends.shared.triton.rope.rope import TritonRoPEOp

        return TritonRoPEOp(), (tensor((2, 5, 128)), torch.arange(5, device="cuda"))
    if name == "embedding":
        from rl_engine.backends.shared.triton.embedding.embedding import TritonEmbeddingOp

        return TritonEmbeddingOp(), (torch.tensor([1, 3, 1, 0], device="cuda"), tensor((7, 65)))
    if name == "rmsnorm":
        from rl_engine.backends.shared.triton.norm.rmsnorm import RMSNormTritonOp

        return RMSNormTritonOp(), (tensor((3, 129)), tensor((129,)))
    if name == "ratio_kl":
        from rl_engine.backends.shared.triton.loss.ratio_kl import TritonRatioKLOp

        return TritonRatioKLOp(), (
            tensor((2, 3, 133)),
            tensor((2, 3, 133)).detach(),
            torch.zeros((2, 3), device="cuda", dtype=torch.long),
            torch.tensor([[1, 0, 1], [1, 1, 0]], device="cuda"),
            torch.randn((2, 3), device="cuda"),
        )
    if name == "logp":
        from rl_engine.backends.shared.triton.tuned import TunedLogpOp

        return TunedLogpOp(), (tensor((3, 1031)), torch.tensor([0, -100, 1030], device="cuda"))
    if name == "gemm":
        from rl_engine.backends.shared.triton.tuned import TunedGemmOp

        op = TunedGemmOp()
        return (op if dtype == torch.bfloat16 else op.forward_fp32), (
            tensor((5, 65)),
            tensor((65, 7)),
        )
    if name == "attention":
        from rl_engine.backends.shared.triton.tuned import TunedAttentionOp

        op = TunedAttentionOp(require_bitwise_libm=False)
        return op, (tensor((1, 2, 3, 128)), tensor((1, 1, 5, 128)), tensor((1, 1, 5, 128)))
    raise AssertionError(name)


@pytest.mark.parametrize(
    "name",
    [
        "silu",
        "swiglu",
        "swiglu_packed",
        "rope",
        "embedding",
        "rmsnorm",
        "ratio_kl",
        "logp",
        "gemm",
        "attention",
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_forward_backward_and_hot_cache(tuning, monkeypatch, name, dtype):
    """Tuned outputs and gradients match the fixed run; repeat calls skip selection."""
    if (name == "gemm" and dtype == torch.float16) or (
        name == "attention" and dtype == torch.float32
    ):
        pytest.skip("Existing operator does not support this dtype")
    op, inputs = _case(name, dtype)
    variables = tuple(x for x in inputs if x.requires_grad)
    if name == "gemm" and dtype == torch.float32:
        variables = ()  # Existing FP32-input GEMM supports forward only.
    monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "0")
    baseline = op(*inputs)
    baseline = baseline if isinstance(baseline, tuple) else (baseline,)
    grad_outputs = tuple(torch.randn_like(x) for x in baseline)
    expected_grads = torch.autograd.grad(baseline, variables, grad_outputs) if variables else ()
    monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "1")
    for repetition in range(2):
        if repetition:

            def unexpected_selection(*args, **kwargs):
                """Fail if a hot launch reaches the selector."""
                pytest.fail("Hot launches must bypass selection and disk access")

            monkeypatch.setattr(autotuning._TUNER, "select", unexpected_selection)
        actual = op(*inputs)
        actual = actual if isinstance(actual, tuple) else (actual,)
        # Backward must retain the policy chosen by forward.
        monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "0")
        grads = torch.autograd.grad(actual, variables, grad_outputs) if variables else ()
        monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "1")
        for left, right in zip(baseline + expected_grads, actual + grads, strict=True):
            equal_bits(left, right)
    assert autotuning._TUNER._memory


def test_grpo_normalization(tuning, monkeypatch):
    """GRPO group advantages are bitwise identical with tuning off and on."""
    from rl_engine.backends.shared.triton.loss.grpo_loss import TritonGRPOLossOp

    op = TritonGRPOLossOp()
    rewards = torch.randn(12, device="cuda")
    monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "0")
    baseline = op.group_advantages(rewards, samples_per_prompt=3)
    monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "1")
    equal_bits(baseline, op.group_advantages(rewards, samples_per_prompt=3))


def test_strict_core_never_tunes(tuning):
    """A core backend called outside a performance scope never reaches the tuner."""
    from rl_engine.backends.shared.triton.logprob.batch_invariant_logp import (
        TritonBatchInvariantLogpOp,
    )

    x = torch.randn((3, 17), device="cuda", requires_grad=True)
    out = TritonBatchInvariantLogpOp()(x, torch.zeros(3, device="cuda", dtype=torch.long))
    out.sum().backward()
    assert not autotuning._TUNER._memory


def test_graph_capture_cold_and_warm(tuning):
    """Graph replays of SiLU, captured cold or after tuning, match eager output."""
    from rl_engine.backends.shared.triton.activation.swiglu import TritonSiLUOp

    op = TritonSiLUOp()
    x = torch.randn(123, device="cuda")
    # Compile and initialize CUDA without populating the tuning cache.
    with autotuning.tuning_scope(autotuning.TuneState(False)):
        op(x)
    torch.cuda.synchronize()
    for warm in (False, True):
        if warm:
            op(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = op(x)
        graph.replay()
        equal_bits(y, op(x))


def test_special_values_and_empty(tuning, monkeypatch):
    """SiLU keeps zeros, infinities and NaN bitwise; empty inputs keep their shape."""
    from rl_engine.backends.shared.triton.activation.swiglu import TritonSiLUOp

    op = TritonSiLUOp()
    x = torch.tensor([0.0, -0.0, float("inf"), -float("inf"), float("nan"), 1e-38], device="cuda")
    monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "0")
    expected = op(x)
    monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "1")
    equal_bits(expected, op(x))
    assert op(torch.empty((0, 13), device="cuda")).shape == (0, 13)


@pytest.mark.parametrize("mode", ["strict", "audit", "off"])
def test_modes_disable_even_explicit_backends(tuning, monkeypatch, mode):
    """Non-auto modes disable tuning even for an explicit tuned backend."""
    from rl_engine.backends.shared.triton.tuned import TunedLogpOp

    monkeypatch.setenv("RL_KERNEL_MODE", mode)
    op = TunedLogpOp()
    x = torch.randn((2, 33), device="cuda", requires_grad=True)
    op(x, torch.zeros(2, device="cuda", dtype=torch.long)).sum().backward()
    assert not autotuning._TUNER._memory
    assert not op.autotune_provenance["enabled"]


def test_fixed_gemm_attention_and_indirect_lm_head(tuning):
    """Fixed GEMM, LM head and attention backends never reach the tuner."""
    from rl_engine.backends.shared.triton.attention.deterministic_attn import (
        TritonDeterministicAttentionOp,
    )
    from rl_engine.backends.shared.triton.embedding.lm_head import TritonLMHeadOp
    from rl_engine.backends.shared.triton.gemm.det_gemm import TritonDetGemmOp

    a = torch.randn((2, 32), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn((32, 8), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    TritonDetGemmOp()(a, b).sum().backward()
    TritonLMHeadOp()(a, b.t().contiguous()).sum().backward()
    q = torch.randn((1, 1, 2, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    TritonDeterministicAttentionOp(require_bitwise_libm=False)(q, q, q).sum().backward()
    assert not autotuning._TUNER._memory


@pytest.mark.parametrize("name", ["rmsnorm", "ratio_kl", "logp"])
def test_cached_configuration_on_new_values(tuning, monkeypatch, name):
    """A cached configuration stays bitwise equal to the fixed launch on new inputs."""
    op, inputs = _case(name, torch.float32)
    op(*inputs)
    for _ in range(3):
        inputs = tuple(
            torch.randn_like(x).requires_grad_(x.requires_grad) if x.is_floating_point() else x
            for x in inputs
        )
        monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "0")
        expected = op(*inputs)
        monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "1")
        actual = op(*inputs)
        if not isinstance(expected, tuple):
            expected, actual = (expected,), (actual,)
        for left, right in zip(expected, actual, strict=True):
            equal_bits(left, right)


def test_fp32_input_gemm_backward_retains_existing_error(tuning, monkeypatch):
    """FP32-input GEMM backward raises the existing ``TypeError`` with tuning off or on."""
    from rl_engine.backends.shared.triton.tuned import TunedGemmOp

    a = torch.randn((2, 8), device="cuda", requires_grad=True)
    b = torch.randn((8, 3), device="cuda", requires_grad=True)
    for enabled in ("0", "1"):
        monkeypatch.setenv("RL_KERNEL_AUTOTUNE", enabled)
        with pytest.raises(TypeError, match="BF16 inputs"):
            TunedGemmOp().forward_fp32(a, b).sum().backward()


def test_graph_profiler_resets_read_write_buffers(tuning):
    """Graph profiling restores read/write buffers so the scratch holds one update."""
    from rl_engine.backends.shared.triton.attention.deterministic_attn import (
        _softmax_backward_kernel,
    )
    from rl_engine.platforms.autotuner import TuneConfig

    ds = torch.arange(256, device="cuda", dtype=torch.float32).reshape(1, 256)
    original = ds.clone()
    probabilities = torch.full_like(ds, 1 / 256)
    reference = ds.clone()
    raw = _softmax_backward_kernel.kernel[(1,)]
    raw(reference, probabilities, 256, LANES=256, num_warps=4)
    observed = []

    def run(config, buffers):
        """Launch the softmax backward kernel and remember the buffers it received."""
        observed[:] = buffers
        return raw(*buffers, LANES=256, num_warps=4, **config.to_dict())

    timings = autotuning._profile_candidates(
        (TuneConfig(),), (ds, probabilities, 256), (0,), (0,), run
    )
    assert timings[TuneConfig()] > 0
    equal_bits(ds, original)
    # After many graph replays, scratch must still represent exactly one update.
    equal_bits(observed[0], reference)


def test_profiling_preserves_callers_stream(tuning):
    """Tuning on a side stream keeps it current and matches the fixed output."""
    from rl_engine.backends.shared.triton.activation.swiglu import TritonSiLUOp

    op = TritonSiLUOp()
    x = torch.randn(577, device="cuda")
    caller = torch.cuda.Stream()
    caller.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(caller):
        actual = op(x)
        assert torch.cuda.current_stream() == caller
        with autotuning.tuning_scope(autotuning.TuneState(False)):
            expected = op(x)
        equal_bits(actual, expected)
    torch.cuda.current_stream().wait_stream(caller)


@pytest.mark.parametrize(
    "name",
    [
        "silu",
        "swiglu",
        "swiglu_packed",
        "rope",
        "embedding",
        "rmsnorm",
        "ratio_kl",
        "gemm",
        "attention",
        "logp",
    ],
)
def test_hot_new_values_and_gradients(tuning, monkeypatch, name):
    """Hot launches on new seeds match fixed results; backward keeps the forward policy."""
    from benchmarks.tuning.autotuning_cases import make_case

    for seed in (0, 1, 2026):
        torch.manual_seed(seed)
        case = make_case(name, torch.bfloat16, width=128)
        monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "0")
        baseline = case.forward()
        grad = tuple(torch.randn_like(x) for x in baseline)
        expected = torch.autograd.grad(baseline, case.variables, grad)
        monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "1")
        if seed != 0:
            monkeypatch.setattr(
                autotuning._TUNER, "select", lambda *a, **kw: pytest.fail("Hot selection")
            )
        actual = case.forward()
        monkeypatch.setenv("RL_KERNEL_MODE", "strict")
        result = torch.autograd.grad(actual, case.variables, grad)
        monkeypatch.setenv("RL_KERNEL_MODE", "auto")
        for a, b in zip(baseline + expected, actual + result, strict=True):
            equal_bits(a, b)


@pytest.mark.parametrize("name", ["silu", "rmsnorm", "gemm", "attention", "logp"])
@pytest.mark.parametrize("warm", [False, True])
def test_forward_backward_graph_no_disk_or_profile(tuning, monkeypatch, name, warm):
    """Captured forward/backward replays match fixed results without disk or profiling."""
    from benchmarks.tuning.autotuning_cases import make_case

    caller = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        torch.manual_seed(2026)
        case = make_case(name, torch.bfloat16, width=128)

        def run():
            """Run forward and backward; return the outputs followed by the gradients."""
            values = case.forward()
            gradients = torch.autograd.grad(
                values, case.variables, tuple(torch.ones_like(x) for x in values)
            )
            return values + gradients

        monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "0")
        expected = run()  # Compile both fixed forward and backward before capture.
        monkeypatch.setenv("RL_KERNEL_AUTOTUNE", "1")
        if warm:
            run()
        monkeypatch.setattr(
            autotuning._TUNER, "_disk_lock", lambda *a, **kw: pytest.fail("Capture disk access")
        )
        monkeypatch.setattr(
            autotuning, "_profile_candidates", lambda *a, **kw: pytest.fail("Capture profiling")
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = run()
        for _ in range(3):
            graph.replay()
            for a, b in zip(actual, expected, strict=True):
                equal_bits(a, b)
    caller.wait_stream(stream)


@pytest.mark.parametrize("name", ["gemm", "attention"])
def test_unsupported_core_dtype_preserves_fixed_error(tuning, name):
    """Tuned backends raise the fixed backend's error for unsupported dtypes."""
    from rl_engine.backends.shared.triton.tuned import TunedAttentionOp, TunedGemmOp

    if name == "gemm":
        from rl_engine.backends.shared.triton.gemm.det_gemm import TritonDetGemmOp

        fixed, tuned = TritonDetGemmOp(), TunedGemmOp()
        inputs = (
            torch.ones((2, 8), device="cuda", dtype=torch.float16),
            torch.ones((8, 3), device="cuda", dtype=torch.float16),
        )
        error_type = AssertionError
    else:
        from rl_engine.backends.shared.triton.attention.deterministic_attn import (
            TritonDeterministicAttentionOp,
        )

        fixed = TritonDeterministicAttentionOp(require_bitwise_libm=False)
        tuned = TunedAttentionOp()
        inputs = (torch.ones((1, 1, 2, 128), device="cuda", dtype=torch.float32),) * 3
        error_type = ValueError
    with pytest.raises(error_type) as baseline:
        fixed(*inputs)
    with pytest.raises(error_type) as actual:
        tuned(*inputs)
    assert str(actual.value) == str(baseline.value)
    assert not autotuning._TUNER._memory


@pytest.mark.parametrize("name", ["silu", "rmsnorm", "ratio_kl", "logp", "gemm"])
def test_new_sizes_reuse_the_selection_of_their_size_class(tuning, monkeypatch, name):
    """A changed row count in the same power-of-two bucket is not profiled again.

    The GEMM runs forward only: its weight gradient takes the row count as K, which is a
    compile-time constant of the leaf kernel, so there every row count is a kernel of its own.
    """
    from benchmarks.tuning.autotuning_cases import make_case

    def run(rows):
        """Return outputs and gradients for ``rows`` rows with tuning off, then on."""
        torch.manual_seed(rows)
        case = make_case(name, torch.bfloat16, rows=rows, width=129)
        results = []
        for enabled in ("0", "1"):
            monkeypatch.setenv("RL_KERNEL_AUTOTUNE", enabled)
            outputs = case.forward()
            if name != "gemm":
                ones = tuple(torch.ones_like(x) for x in outputs)
                outputs += torch.autograd.grad(outputs, case.variables, ones)
            results.append(outputs)
        return results

    run(67)
    signatures = len(autotuning._TUNER._memory)
    assert signatures
    monkeypatch.setattr(
        autotuning, "_profile_candidates", lambda *a, **kw: pytest.fail("Profiled a known class")
    )
    for rows in (70, 90, 127):
        for fixed, tuned in zip(*run(rows), strict=True):
            equal_bits(fixed, tuned)
    assert len(autotuning._TUNER._memory) == signatures


def test_launch_table_is_bounded(tuning, monkeypatch):
    """A kernel keeps a bounded number of ready launches, however many shapes it sees."""
    from rl_engine.backends.shared.triton.activation import swiglu

    monkeypatch.setattr(autotuning, "_MAX_LAUNCHES", 4)
    monkeypatch.setattr(swiglu._silu_fwd_kernel, "_launches", {})
    op = swiglu.TritonSiLUOp()
    for size in range(513, 533):
        op(torch.randn(size, device="cuda"))
        assert len(swiglu._silu_fwd_kernel._launches) <= 4


def _torch_kernel(launch):
    """Wrap a Python function as the kernel of a one-input, one-output ``TunableKernel``."""

    class Jit:
        """Launches ``launch(x, out, options)`` in place of a compiled kernel."""

        fn = staticmethod(_torch_kernel)

        def __getitem__(self, grid):
            """Return a launcher that ignores the grid."""
            return lambda x, out, **options: launch(x, out, options)

    return autotuning.TunableKernel(Jit(), outputs=(1,))


def test_zero_first_input_does_not_qualify_a_wrong_candidate(tuning):
    """A candidate that differs only on nonzero values is rejected on a zero first input."""
    kernel = _torch_kernel(lambda x, out, options: torch.mul(x, 2.0 if options else 1.0, out=out))
    x, out = torch.zeros(64, device="cuda"), torch.empty(64, device="cuda")
    state = autotuning.TuneState(True)
    with autotuning.tuning_scope(state):
        kernel[(1,)](x, out)
        x.fill_(3.0)
        kernel[(1,)](x, out)
    assert [record["config"] for record in state.records] == [{}, {}]
    equal_bits(out, x)


def test_callers_seed_does_not_reproduce_the_qualification_input(tuning):
    """Synthetic inputs drawn right after a usual seed still tune."""
    from rl_engine.backends.shared.triton.activation.swiglu import TritonSiLUOp

    for size, seed in ((600, 0), (1200, 1), (2400, 42), (4800, 2026)):
        torch.manual_seed(seed)
        TritonSiLUOp()(torch.randn(size, device="cuda"))
    assert len(autotuning._TUNER._memory) == 4


def test_input_that_hides_every_value_is_not_tuned(tuning):
    """If random values do not change the output, nothing was verified: do not cache."""
    kernel = _torch_kernel(lambda x, out, options: out.zero_())
    x, out = torch.zeros(64, device="cuda"), torch.empty(64, device="cuda")
    kernel[(1,)](x, out)
    equal_bits(out, torch.zeros_like(out))
    assert not autotuning._TUNER._memory and not kernel._launches
    assert not list(tuning.glob("*.json"))


def test_profiling_keeps_the_callers_random_state(tuning):
    """The seeded qualification input does not advance the caller's generators."""
    from rl_engine.backends.shared.triton.activation.swiglu import TritonSiLUOp

    before = torch.get_rng_state(), torch.cuda.get_rng_state()
    TritonSiLUOp()(torch.ones(579, device="cuda"))
    assert autotuning._TUNER._memory
    for old, new in zip(before, (torch.get_rng_state(), torch.cuda.get_rng_state()), strict=True):
        assert torch.equal(old, new)


def test_profiling_allows_cuda_work_in_other_threads(tuning):
    """A thread that allocates CUDA memory while a timing graph is captured does not fail."""
    import threading

    results = []

    def allocate():
        """Allocate more than the caching allocator holds, so the driver is called."""
        try:
            torch.empty(torch.cuda.memory_reserved() + (1 << 26), dtype=torch.uint8, device="cuda")
            results.append(None)
        except Exception as error:
            results.append(error)

    def launch(x, out, options):
        """Copy the input; during capture, first let another thread allocate."""
        if torch.cuda.is_current_stream_capturing() and not results:
            worker = threading.Thread(target=allocate)
            worker.start()
            worker.join()
        out.copy_(x)

    x, out = torch.randn(64, device="cuda"), torch.empty(64, device="cuda")
    _torch_kernel(launch)[(1,)](x, out)
    assert results == [None]
    equal_bits(out, x)


@pytest.mark.parametrize(
    "shape,kernel",
    [
        ((33, 256, 65), "_fused_group4_full_kernel"),
        ((33, 250, 65), "_fused_group4_masked_kernel"),
        ((17, 512, 32768), "_fused_group8_full_kernel"),
        ((17, 500, 32768), "_fused_group8_masked_kernel"),
    ],
)
def test_tuned_gemm_covers_the_fused_leaf_kernels(tuning, monkeypatch, shape, kernel):
    """The tuned GEMM selects launches for the fused CUDA schedule and keeps its bits.

    The GEMM uses this schedule by default on SM12x only. It is forced here, so the launches are
    covered on other NVIDIA GPUs too.
    """
    from rl_engine.backends.shared.triton.gemm import det_gemm_fused
    from rl_engine.backends.shared.triton.gemm.det_gemm import TritonDetGemmOp
    from rl_engine.backends.shared.triton.tuned import TunedGemmOp

    if torch.version.hip is not None:
        pytest.skip("The fused schedule is CUDA-only")
    monkeypatch.setattr(det_gemm_fused, "_dot_supported", lambda device: True)
    rows, inner, columns = shape
    a = torch.randn((rows, inner), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((inner, columns), device="cuda", dtype=torch.bfloat16)
    op = TunedGemmOp()
    equal_bits(op(a, b), TritonDetGemmOp()(a, b))
    launched = [
        record["kernel"].rpartition(".")[2] for record in op.autotune_provenance["launches"]
    ]
    assert launched == [kernel]
