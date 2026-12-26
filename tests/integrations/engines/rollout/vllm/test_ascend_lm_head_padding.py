# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict LM-head padding must bind the class the engine actually constructs.

vLLM-Ascend registers ``AscendParallelLMHead`` as the OOT ``ParallelLMHead``;
``CustomOp.__new__`` returns the Ascend instance, so Python runs
``AscendParallelLMHead.__init__``, which calls
``AscendVocabParallelEmbedding.__init__`` directly instead of
``super().__init__``. Patching only the upstream base therefore leaves the
Megatron padded-vocab contract silently unapplied. These tests pin the class
resolution and the resulting layout.
"""

from __future__ import annotations

import sys
import types

import pytest

from rl_engine.integrations.engines.rollout.vllm import runtime as vllm_runtime

REAL_VOCAB = 151936
PADDED_VOCAB = 152064


def _install_fake_upstream(monkeypatch):
    """Stand-ins for vLLM's ``ParallelLMHead`` / ``VocabParallelEmbedding``."""

    class VocabParallelEmbedding:
        def __init__(
            self,
            num_embeddings,
            embedding_dim=4,
            *,
            org_num_embeddings=None,
            padding_size=1,
            **_kwargs,
        ):
            self.org_vocab_size = int(org_num_embeddings or num_embeddings)
            self.num_embeddings_padded = (
                (int(num_embeddings) + padding_size - 1) // padding_size * padding_size
            )
            self.embedding_dim = embedding_dim

        def weight_loader(self, param, loaded_weight):
            pass

    class ParallelLMHead(VocabParallelEmbedding):
        def __init__(
            self,
            num_embeddings,
            embedding_dim=4,
            bias=False,
            params_dtype=None,
            org_num_embeddings=None,
            padding_size=1,
            **kwargs,
        ):
            VocabParallelEmbedding.__init__(
                self,
                num_embeddings,
                embedding_dim,
                org_num_embeddings=org_num_embeddings,
                padding_size=padding_size,
                **kwargs,
            )

    module_name = "vllm.model_executor.layers.vocab_parallel_embedding"
    module = types.ModuleType(module_name)
    module.ParallelLMHead = ParallelLMHead
    module.VocabParallelEmbedding = VocabParallelEmbedding
    monkeypatch.setitem(sys.modules, module_name, module)
    return ParallelLMHead


def _install_fake_vllm_ascend(monkeypatch, parallel_lm_head):
    """``AscendParallelLMHead`` bypasses ``ParallelLMHead.__init__``."""

    class AscendVocabParallelEmbedding(parallel_lm_head.__bases__[0]):
        pass

    class AscendParallelLMHead(parallel_lm_head):
        def __init__(
            self,
            num_embeddings,
            embedding_dim=4,
            bias=False,
            params_dtype=None,
            org_num_embeddings=None,
            padding_size=1,
            **kwargs,
        ):
            # Mirrors vllm-ascend: the upstream base __init__ never runs.
            AscendVocabParallelEmbedding.__init__(
                self,
                num_embeddings,
                embedding_dim,
                org_num_embeddings=org_num_embeddings,
                padding_size=padding_size,
                **kwargs,
            )

    module_name = "vllm_ascend.ops.vocab_parallel_embedding"
    module = types.ModuleType(module_name)
    module.AscendParallelLMHead = AscendParallelLMHead
    module.AscendVocabParallelEmbedding = AscendVocabParallelEmbedding
    package = types.ModuleType("vllm_ascend.ops")
    package.vocab_parallel_embedding = module
    root = types.ModuleType("vllm_ascend")
    root.ops = package
    monkeypatch.setitem(sys.modules, "vllm_ascend", root)
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops", package)
    monkeypatch.setitem(sys.modules, module_name, module)
    return AscendParallelLMHead


@pytest.fixture
def vocab_env(monkeypatch):
    monkeypatch.setenv("RL_KERNEL_VLLM_REAL_VOCAB_SIZE", str(REAL_VOCAB))
    monkeypatch.setenv("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE", str(PADDED_VOCAB))


def test_resolve_lm_head_classes_includes_the_ascend_oot_head(monkeypatch):
    base = _install_fake_upstream(monkeypatch)
    ascend = _install_fake_vllm_ascend(monkeypatch, base)
    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)

    assert vllm_runtime._resolve_lm_head_classes() == (base, ascend)


def test_resolve_lm_head_classes_keeps_upstream_only_off_npu(monkeypatch):
    base = _install_fake_upstream(monkeypatch)
    _install_fake_vllm_ascend(monkeypatch, base)
    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: False)

    assert vllm_runtime._resolve_lm_head_classes() == (base,)


def test_resolve_lm_head_classes_fails_closed_without_vllm_ascend(monkeypatch):
    _install_fake_upstream(monkeypatch)
    # A None entry makes the import raise ImportError.
    monkeypatch.setitem(sys.modules, "vllm_ascend", None)
    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)

    with pytest.raises(RuntimeError, match="AscendParallelLMHead"):
        vllm_runtime._resolve_lm_head_classes()


def test_ascend_head_receives_the_megatron_padded_vocab(monkeypatch, vocab_env):
    """The pre-fix patch missed this constructor entirely."""

    base = _install_fake_upstream(monkeypatch)
    ascend = _install_fake_vllm_ascend(monkeypatch, base)
    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)

    vllm_runtime._patch_qwen_lm_head_padding()

    head = ascend(REAL_VOCAB)
    assert head.org_vocab_size == PADDED_VOCAB
    assert head.num_embeddings_padded == PADDED_VOCAB
    assert head._rl_kernel_real_vocab_size == REAL_VOCAB
    # The upstream base keeps its own working patch for non-OOT deployments.
    assert base(REAL_VOCAB).num_embeddings_padded == PADDED_VOCAB


def test_patching_is_idempotent_across_base_and_subclass(monkeypatch, vocab_env):
    """A subclass inherits the base marker; it must still be patched once."""

    base = _install_fake_upstream(monkeypatch)
    ascend = _install_fake_vllm_ascend(monkeypatch, base)
    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)

    vllm_runtime._patch_qwen_lm_head_padding()
    first = ascend.__init__
    vllm_runtime._patch_qwen_lm_head_padding()

    assert ascend.__init__ is first
    assert ascend(REAL_VOCAB).num_embeddings_padded == PADDED_VOCAB


def test_positional_vocab_contract_fails_closed(monkeypatch, vocab_env):
    """Rewriting by keyword over positional args must raise a clear error."""

    base = _install_fake_upstream(monkeypatch)
    ascend = _install_fake_vllm_ascend(monkeypatch, base)
    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)

    vllm_runtime._patch_qwen_lm_head_padding()

    with pytest.raises(RuntimeError, match="positional vocab contract"):
        ascend(REAL_VOCAB, 4, False, None, REAL_VOCAB)


def test_ascend_weight_loader_clears_padding_on_reload(monkeypatch):
    from types import SimpleNamespace

    import torch

    base = _install_fake_upstream(monkeypatch)
    ascend = _install_fake_vllm_ascend(monkeypatch, base)
    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    monkeypatch.setenv("RL_KERNEL_VLLM_REAL_VOCAB_SIZE", "4")
    monkeypatch.setenv("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE", "8")
    vllm_runtime._patch_qwen_lm_head_padding()
    head = ascend(4)
    head.shard_indices = SimpleNamespace(org_vocab_start_index=0, org_vocab_end_index=8)
    param = torch.nn.Parameter(torch.ones(8, 4))
    param.output_dim = 0
    for _ in range(2):
        weight = torch.randn(4, 4)
        param.data.fill_(99)
        head.weight_loader(param, weight)
        assert torch.equal(param[:4], weight)
        assert torch.count_nonzero(param[4:]) == 0


def test_ascend_inherited_constructor_and_overrides(monkeypatch, vocab_env):
    base = _install_fake_upstream(monkeypatch)
    middle = _install_fake_vllm_ascend(monkeypatch, base)
    calls = []

    class Head(middle):
        def tie_weights(self, embedding):
            return embedding

        def weight_loader(self, param, loaded_weight):
            calls.append(loaded_weight)

    monkeypatch.setattr(
        sys.modules["vllm_ascend.ops.vocab_parallel_embedding"], "AscendParallelLMHead", Head
    )
    monkeypatch.setattr(vllm_runtime, "_npu_available", lambda: True)
    vllm_runtime._patch_qwen_lm_head_padding()
    head = Head(REAL_VOCAB)
    assert head.num_embeddings_padded == PADDED_VOCAB
    head.weight_loader(types.SimpleNamespace(), 42)
    assert calls == [42]
    embedding = object()
    assert head.tie_weights(embedding) is embedding
    assert getattr(head, vllm_runtime._STRICT_LM_HEAD_TIED)
