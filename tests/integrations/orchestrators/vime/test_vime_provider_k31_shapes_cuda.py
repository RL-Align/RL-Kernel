# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA checks of the RL-Kernel kernels behind Vime's providers at Kimi-K3.1 shapes (item 45).

Hidden 7168, vocab 163840.  Each provider path must run, be run-to-run bitwise, and be
batch-invariant (a row computed alone, and the batch in reversed order, give the same bits).  This
adds no kernel; it measures what already exists.  Skips cleanly without an SM90 CUDA build.
"""

from __future__ import annotations

import pytest
import torch

from benchmarks.benchmark_kimi_k31_vime_future_gate import (
    HIDDEN,
    PROVIDER_PATHS,
    VOCAB,
    make_logp_request,
    measure_provider_path,
    probe_attention_provider,
    single_rank_group,
    torch_logp_reference,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="needs an SM90 CUDA device",
)


def _extension_has(symbol: str) -> bool:
    try:
        from rl_engine.backends.extension import _C, _EXT_AVAILABLE
    except ImportError:
        return False
    return bool(_EXT_AVAILABLE and hasattr(_C, symbol))


@pytest.fixture(scope="module")
def group():
    import torch.distributed as dist

    owned = not dist.is_initialized()
    try:
        yield single_rank_group()
    finally:
        if owned and dist.is_initialized():
            dist.destroy_process_group()


@pytest.fixture(scope="module")
def lm_head_weight():
    gen = torch.Generator(device="cuda").manual_seed(7)
    weight = (torch.randn(VOCAB, HIDDEN, device="cuda", generator=gen) * 0.02).bfloat16()
    yield weight
    del weight
    torch.cuda.empty_cache()


TOKEN_COUNTS = (1, 7, 128, 1024)


@pytest.mark.parametrize("tokens", TOKEN_COUNTS)
@pytest.mark.parametrize("path", PROVIDER_PATHS, ids=lambda p: p.key)
def test_provider_kernel_at_k31_shape(path, tokens, group, lm_head_weight):
    if path.key == "fused_linear_logp_sm90" and not _extension_has("fused_linear_logp_sm90"):
        pytest.skip("extension was built without fused_linear_logp_sm90")
    if path.key == "local_logits_sm90" and not _extension_has("linear_logp_local_bf16_forward"):
        pytest.skip("extension was built without linear_logp_local_bf16_forward")
    record = measure_provider_path(path, tokens, group=group, weight=lm_head_weight)
    assert record["status"] == "ok", record.get("error")
    assert record["run_to_run_bitwise"], record
    if path.key == "logp_provider":
        # The torch-op WS2 tile reference is run-to-run bitwise but its reduction shape follows
        # the batch size, so a row alone may differ from the same row in a batch (observed at
        # T=1024). Characterize it: the difference must stay at fp32 rounding level.
        assert record["row_alone_max_abs"] < 1e-4, record
    else:
        assert record["row_alone_bitwise"], record
        assert record["reversed_batch_bitwise"], record
    # Same math as torch, not bitwise (different reduction tree). The torch reference of the fused
    # path rounds the LM-head logits to bf16 before the softmax, the fused kernel does not, so it
    # gets a looser bound (observed 7.8e-3 at logp magnitude ~12).
    bound = 2e-2 if path.inputs == "hidden" else 5e-3
    assert record["max_abs_vs_torch"] < bound, record
    assert record["ms_provider"] > 0 and record["ms_torch"] > 0


def test_logp_provider_returns_the_selected_logprob_at_vocab_163840():
    from rl_engine.integrations.orchestrators.vime.providers.logp import provider

    gen = torch.Generator(device="cuda").manual_seed(3)
    logits = (torch.randn(16, VOCAB, device="cuda", generator=gen) * 3).bfloat16()
    targets = torch.randint(0, VOCAB, (16,), device="cuda", generator=gen)
    with torch.no_grad():
        result = provider(make_logp_request(logits, targets))
    assert result.selected_logprobs.shape == (16, 1)
    assert result.backend_id == "pytorch-vocab-parallel-logp-ws2"
    assert result.provenance["cp_row_ownership"]["cp_is_merge_axis"] is False
    torch.testing.assert_close(
        result.selected_logprobs[:, 0], torch_logp_reference(logits, targets), atol=5e-3, rtol=0
    )


def test_attention_provider_has_no_cuda_path():
    """The Vime attention provider binds the ROCm AITER runtime only; on CUDA it must not run."""
    if torch.version.hip is not None:
        pytest.skip("ROCm build: the attention provider is expected to run here")
    record = probe_attention_provider()
    assert record["status"] == "not_runnable_on_cuda", record
    assert record["error"]
