# SPDX-License-Identifier: Apache-2.0
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from rl_engine.integrations.engines.rollout.vllm.runtime import register_vllm_plugin
from rl_engine.integrations.qwen4 import sampler
from rl_engine.integrations.qwen4.trace import first_drift, start_trace


def test_lazy_registration_is_opt_in(monkeypatch):
    registry = Mock()
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(ModelRegistry=registry))
    monkeypatch.delenv("RL_KERNEL_QWEN4_ROLLOUT", raising=False)
    register_vllm_plugin()
    registry.register_model.assert_not_called()
    monkeypatch.setenv("RL_KERNEL_QWEN4_ROLLOUT", "logprob")
    register_vllm_plugin()
    registry.register_model.assert_called_once_with(
        "Qwen4MoeForConditionalGeneration",
        "rl_engine.integrations.qwen4.vllm_model:RlkQwen4ForConditionalGeneration",
    )
    registry.register_model.reset_mock()
    monkeypatch.setenv("RL_KERNEL_QWEN4_ROLLOUT", "qsa_logprob")
    register_vllm_plugin()
    registry.register_model.assert_called_once_with(
        "Qwen4MoeForConditionalGeneration",
        "rl_engine.integrations.qwen4.vllm_model:StableQsaQwen4ForConditionalGeneration",
    )
    monkeypatch.setenv("RL_KERNEL_QWEN4_ROLLOUT", "strict")
    with pytest.raises(NotImplementedError, match="decoder"):
        register_vllm_plugin()


@pytest.mark.parametrize("alternatives", [0, 5])
def test_sampler_uses_selected_ids_without_resampling(monkeypatch, alternatives):
    ids = torch.tensor([[1, 1, 2, 3, 4, 5], [0, 2, 0, 4, 5, 0]])[:, : 1 + alternatives]
    scores = torch.full(ids.shape, -3.0)
    if alternatives:
        scores[1, -1] = -torch.inf  # invalid slot padded with token ID zero
    output = SimpleNamespace(
        logprobs_tensors=SimpleNamespace(logprobs=scores, logprob_token_ids=ids),
        sampled_token_ids=ids[:, :1],
    )
    base = Mock(logprobs_mode="raw_logprobs", return_value=output)
    op = Mock(return_value=torch.tensor([-1.0, -2.0]))
    monkeypatch.setattr(sampler, "selected_logprobs", op)
    wrapped = sampler.Qwen4Sampler(base)
    logits = torch.randn(2, 6)
    assert wrapped(logits, None) is output
    base.assert_called_once_with(logits, None)
    assert op.call_args.args[1].tolist() == [1, 0]
    assert scores[:, 0].tolist() == [-1.0, -2.0]
    if alternatives:
        assert dict(zip(ids[0].tolist(), scores[0].tolist(), strict=True))[1] == -1.0
        assert scores[:, 1:].tolist() == [
            [-1.0, -3.0, -3.0, -3.0, -3.0],
            [-3.0, -2.0, -3.0, -3.0, -torch.inf],
        ]
    assert wrapped.add_request is base.add_request
    output.logprobs_tensors = None
    assert wrapped(logits, None) is output
    op.assert_called_once()
    base.logprobs_mode = "processed_logprobs"
    with pytest.raises(NotImplementedError, match="raw_logprobs"):
        sampler.Qwen4Sampler(base)


def test_trace_keeps_bytes_before_buffer_reuse():
    class Layer(torch.nn.Module):
        ple = None
        linear_attn = torch.nn.Identity()
        self_attn = torch.nn.Identity()

        def forward(self, x):
            return x, x, x

    layers = [Layer() for _ in range(4)]
    layers[3].self_attn.indexer = torch.nn.Identity()
    model = SimpleNamespace(
        language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)),
        rlk_weight_version=3,
    )
    rows, handles = start_trace(model)
    x = torch.zeros(1, 4, 2048, dtype=torch.bfloat16)
    blocks = torch.tensor([[1, 0]], dtype=torch.int32)
    layers[3].self_attn.indexer((blocks, None))
    layers[3](layers[3].self_attn(x))
    blocks.zero_()
    layers[3].self_attn.indexer((blocks, None))
    x.neg_()
    layers[3](layers[3].self_attn(x))
    for hook in handles:
        hook.remove()
    layers[3](x)
    assert len(rows) == 10
    assert first_drift(rows, rows) is None
    assert first_drift(rows[:5], rows[5:])["actual"]["tensor_role"] == "qsa_blocks"
    assert first_drift(rows[1:5], rows[6:])["actual"]["tensor_role"] == "qsa"
    assert first_drift(rows, rows[:-1])["index"] == 9


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA only")
def test_qwen4_vocab_bitwise_batch_invariance():
    gen = torch.Generator(device="cuda").manual_seed(923)
    z = torch.randn(4, 248320, device="cuda", generator=gen)
    ids = torch.tensor([0, 3879, 3880, 248319], device="cuda")
    actual = sampler.selected_logprobs(z, ids)
    single = torch.cat(
        [sampler.selected_logprobs(a[None], b[None]) for a, b in zip(z, ids, strict=True)]
    )
    assert torch.equal(actual.view(torch.int32), single.view(torch.int32))
    reference = z.double().log_softmax(-1).gather(1, ids[:, None]).flatten()
    torch.testing.assert_close(actual.double(), reference, atol=2e-6, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="CUDA only")
def test_stable_qsa_writes_vllm_buffer_and_preserves_prepared_tensors():
    pytest.importorskip("vllm")
    pytest.importorskip("rl_engine._C")
    from vllm.platforms import current_platform

    from rl_engine.integrations.qwen4.qsa import _forward
    from rl_engine.kernels.ops.cuda.topk import StableTopkCudaOp
    from rl_engine.kernels.ops.pytorch.topk import stable_topk_per_row

    current_platform.import_kernels()
    select = StableTopkCudaOp()
    scores = torch.zeros(3, 516, device="cuda")
    visible = torch.tensor([511, 512, 513], device="cuda", dtype=torch.int32)
    output = torch.empty(3, 512, device="cuda", dtype=torch.int32)
    prepared = (scores, visible)
    workspace = torch.empty(1024 * 1024, device="cuda", dtype=torch.uint8)

    class Indexer:
        def forward(self):
            for op, rows in (
                (torch.ops._C.cooperative_topk, slice(0, 1)),
                (torch.ops._C.persistent_topk, slice(1, 3)),
            ):
                op(scores[rows], visible[rows], output[rows], workspace, 512, 516)
            return output, prepared

    actual, tensors = _forward(Indexer().forward, select)
    assert actual is output and tensors is prepared
    expected = stable_topk_per_row(scores, torch.zeros_like(visible), visible, 512)
    assert torch.equal(actual, expected)
