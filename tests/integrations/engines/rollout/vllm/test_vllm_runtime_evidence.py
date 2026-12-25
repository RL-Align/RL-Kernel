# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common.state import clear_active_integration, set_active_integration
from rl_engine.integrations.engines.rollout.vllm import memory
from rl_engine.integrations.engines.rollout.vllm import runtime as vllm_runtime
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.integrations.orchestrators.areal.verify import check_directory
from rl_engine.runtime.plan import IntegrationPlan


@pytest.mark.parametrize(
    "attention, ffn, logp",
    [
        ("P/P", "P/P", "P/P"),
        ("P/P", "R/R", "R/R"),
        ("R/R", "R/R", "R/R"),
    ],
)
def test_rollout_plan_partitions_vllm_compile_cache(monkeypatch, attention, ffn, logp):
    envs = ModuleType("vllm.envs")
    envs.compile_factors = lambda: {"original": "kept"}
    monkeypatch.setitem(sys.modules, envs.__name__, envs)
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "2")
    plan = IntegrationPlan.from_case_ids(attention=attention, ffn=ffn, logp=logp)
    vllm_runtime._patch_rollout_compile_factors(plan)
    factors = envs.compile_factors()
    assert factors["original"] == "kept"
    assert factors["rl_kernel_rollout"][1:3] == ((attention, ffn, logp), "2")


@pytest.mark.parametrize("ffn", ["P/P", "R/R"], ids=["observe", "strict"])
@pytest.mark.parametrize(
    "capture", [None, "uncompiled", "compiled"], ids=["eager", "graph", "compiled-graph"]
)
def test_qwen_ffn_separates_profile_and_real_forward_calls(monkeypatch, ffn, capture):
    class Qwen2MLP:
        def forward(self, hidden_states):
            return hidden_states + 1

    class StrictFFN:
        backend_id = "test.strict.ffn"

        def bind_packed_inference(self, instance):
            return None, 1

        def __call__(self, instance, hidden_states):
            return hidden_states + 2

    class Graph:
        failed = False

        def replay(self):
            if self.failed:
                raise RuntimeError("CUDA graph replay failed")
            return "replayed"

    class GraphContext:
        def __init__(self, graph):
            self.cuda_graph = graph

        def __enter__(self):
            return None

        def __exit__(self, *args):
            return None

    monkeypatch.setattr(torch.cuda, "graph", GraphContext)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", Graph)
    qwen = ModuleType("vllm.model_executor.models.qwen2")
    qwen.Qwen2MLP = Qwen2MLP
    monkeypatch.setitem(sys.modules, qwen.__name__, qwen)
    monkeypatch.setattr(vllm_runtime, "VllmFFNOperator", StrictFFN)
    monkeypatch.setattr(torch.version, "hip", None)
    capturing = False
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(torch._dynamo, "is_compiling", lambda: capturing and capture == "compiled")

    context = None
    forward_context = ModuleType("vllm.forward_context")

    def get_forward_context():
        assert context is not None
        return context

    forward_context.get_forward_context = get_forward_context
    forward_context.is_forward_context_available = lambda: context is not None
    monkeypatch.setitem(sys.modules, forward_context.__name__, forward_context)

    integration = VllmIntegration(IntegrationPlan.from_case_ids(ffn=ffn), rl_kernel_operators={})
    vllm_runtime._patch_qwen_ffn(integration)
    mlp = Qwen2MLP()
    hidden_states = torch.zeros(1)
    expected = 1 if ffn == "P/P" else 2

    class Sampler:
        def forward(self, logits, sampling_metadata):
            return logits

    sampler = ModuleType("vllm.v1.sample.sampler")
    sampler.Sampler = Sampler
    monkeypatch.setitem(sys.modules, sampler.__name__, sampler)
    vllm_runtime._patch_sampler(integration, strict_linear_logp=False)

    context = SimpleNamespace(attn_metadata=None)
    assert mlp.forward(hidden_states).item() == expected
    readback = integration.readback()
    assert readback["profile_calls"] == {"ffn": 1}
    assert readback["operators"] == {}

    class Runner:
        def _dummy_run(self):
            return mlp.forward(hidden_states)

    class Worker:
        def __init__(self):
            self.model_runner = Runner()

        def load_model(self):
            pass

    worker_module = ModuleType("vllm.v1.worker.gpu_worker")
    worker_module.Worker = Worker
    monkeypatch.setitem(sys.modules, worker_module.__name__, worker_module)
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda _: integration)
    vllm_runtime._patch_worker_readback()
    worker = Worker()
    worker.load_model()

    context.attn_metadata = {}
    assert worker.model_runner._dummy_run().item() == expected
    assert integration.readback()["profile_calls"] == {"ffn": 2}
    assert integration.readback()["operators"] == {}

    if capture:
        graph = Graph()
        capturing = True
        with GraphContext(graph):
            assert worker.model_runner._dummy_run().item() == expected
            assert worker.model_runner._dummy_run().item() == expected
        capturing = False
        assert integration.readback()["operators"] == {}
    else:
        assert mlp.forward(hidden_states).item() == expected

    context = None
    sample = Sampler().forward
    profile_sample = SimpleNamespace(
        max_num_logprobs=None,
        output_token_ids=[[]],
        spec_token_ids=[[]],
        no_penalties=True,
        bad_words_token_ids={},
        generators={},
    )
    sample(hidden_states, profile_sample)
    if capture:
        assert integration.readback()["operators"] == {}

    sample(hidden_states, SimpleNamespace(max_num_logprobs=1))
    if capture:
        assert "ffn" not in integration.readback()["operators"]
        assert Graph().replay() == "replayed"
        assert "ffn" not in integration.readback()["operators"]
        monkeypatch.setattr(vllm_runtime, "_VLLM_DUMMY_RUN_ACTIVE", True)
        assert graph.replay() == "replayed"
        assert "ffn" not in integration.readback()["operators"]
        monkeypatch.setattr(vllm_runtime, "_VLLM_DUMMY_RUN_ACTIVE", False)
        graph.failed = True
        with pytest.raises(RuntimeError, match="replay failed"):
            graph.replay()
        assert "ffn" not in integration.readback()["operators"]
        graph.failed = False
        assert graph.replay() == "replayed"
        record = integration.readback()["operators"]["ffn"]
        assert record["call_count"] == 2
        assert record["execution_mode"] == "compiled_cuda_graph"
        assert record["implementation"] == ("rl_kernel" if ffn == "R/R" else "production")

        assert mlp.forward(hidden_states).item() == expected
        assert graph.replay() == "replayed"
        record = integration.readback()["operators"]["ffn"]
        assert record["call_count"] == 5
        assert record["execution_mode"] == "compiled_cuda_graph"
    else:
        assert integration.readback()["operators"]["ffn"]["execution_mode"] == "eager"

    assert mlp.forward(hidden_states).item() == expected
    assert integration.readback()["operators"]["ffn"]["execution_mode"] == "eager"
    assert integration.readback()["profile_calls"] == {"ffn": 2, "logp": 1}


@pytest.mark.parametrize(
    ("enabled", "attention", "ffn", "logp"),
    [
        (False, "P/P", "P/P", "P/P"),
        (True, "P/P", "P/P", "P/P"),
        (True, "R/R", "P/P", "P/P"),
        (True, "R/R", "R/R", "R/R"),
    ],
    ids=["off", "observe", "partial-strict", "strict"],
)
def test_plugin_writes_readback_only_in_model_loading_worker(
    monkeypatch, tmp_path, enabled, attention, ffn, logp
):
    active = {}
    plan = IntegrationPlan.from_case_ids(attention=attention, ffn=ffn, logp=logp)
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "1")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.delenv("RL_KERNEL_VLLM_INTEGRATION", raising=False)
    if enabled:
        monkeypatch.setenv("RL_KERNEL_VLLM_INTEGRATION", "1")

    class Worker:
        def load_model(self, *, load_dummy_weights=False):
            if enabled:
                assert len(list(tmp_path.glob("vllm-rollout-*.json"))) == 1
            return load_dummy_weights

    envs = ModuleType("vllm.envs")
    monkeypatch.setitem(sys.modules, envs.__name__, envs)
    worker_module = ModuleType("vllm.v1.worker.gpu_worker")
    worker_module.Worker = Worker
    monkeypatch.setitem(sys.modules, worker_module.__name__, worker_module)
    monkeypatch.setattr(vllm_runtime, "get_active_integration", active.get)
    monkeypatch.setattr(vllm_runtime, "set_active_integration", active.__setitem__)
    monkeypatch.setattr(vllm_runtime, "plan_from_environment", lambda: plan)
    monkeypatch.setattr(memory, "patch_weight_pool", lambda **_kwargs: None)
    from rl_engine.integrations.engines.rollout.vllm import sampling_support

    monkeypatch.setattr(sampling_support, "install_capture", lambda: None)
    for name in (
        "_install_flash_attn_ops_compatibility",
        "_allow_vllm_parameters_on_eager_fast_path",
        "_patch_qwen3_strict_model",
        "_patch_rocm_weight_cache_refresh",
        "_patch_qwen3_layer_alignment_diagnostics",
        "_patch_tokens_api_top_logprobs",
        "_patch_qwen_lm_head_padding",
        "_patch_strict_lm_head_linear",
        "_patch_qwen_compute_logits",
    ):
        monkeypatch.setattr(vllm_runtime, name, lambda *_args: None)
    monkeypatch.setattr(
        vllm_runtime,
        "_register_attention_backend",
        lambda integration: integration.record_installed_hook("attention", "attention.backend"),
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_patch_qwen_ffn",
        lambda integration: integration.record_installed_hook("ffn", "ffn.forward"),
    )
    monkeypatch.setattr(
        vllm_runtime,
        "_patch_sampler",
        lambda integration, **_kw: integration.record_installed_hook("logp", "sampler.forward"),
    )

    vllm_runtime.register_vllm_plugin()
    assert not list(tmp_path.iterdir())
    assert Worker().load_model(load_dummy_weights=True)
    if not enabled:
        assert not active
        assert not list(tmp_path.iterdir())
        return

    (path,) = tmp_path.glob("vllm-rollout-*.json")
    readback = json.loads(path.read_text())
    assert set(readback["installed_hooks"]) == {"attention", "ffn", "logp"}
    assert readback["operators"] == {}
    if attention == "R/R":
        verdict = check_directory(tmp_path, expected_targets=("rollout",))
        assert not verdict.ok
        assert any(issue.startswith("zero calls:") for issue in verdict.files[0].issues)


@pytest.fixture
def vocab_embedding_classes(monkeypatch):
    class Embedding:
        def weight_loader(self, param, loaded_weight):
            param.data.copy_(loaded_weight)

    class ParallelLMHead(Embedding):
        def __init__(self, num_embeddings, *, org_num_embeddings=None, padding_size=64):
            self.num_embeddings = num_embeddings
            self.org_num_embeddings = org_num_embeddings
            self.padding_size = padding_size
            self.org_vocab_size = org_num_embeddings or num_embeddings
            self.num_embeddings_padded = (
                (num_embeddings + padding_size - 1) // padding_size * padding_size
            )
            self.weight = torch.nn.Parameter(torch.zeros(self.num_embeddings_padded, 2))
            self.weight.output_dim = 0
            self.weight.weight_loader = self.weight_loader

    module = ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    module.VocabParallelEmbedding = Embedding
    module.ParallelLMHead = ParallelLMHead
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return Embedding, ParallelLMHead


@pytest.mark.parametrize("positional", [True, False])
def test_equal_vocab_lm_head_keeps_strict_metadata_and_loader(
    monkeypatch, vocab_embedding_classes, positional
):
    monkeypatch.setenv("RL_KERNEL_VLLM_REAL_VOCAB_SIZE", "8")
    monkeypatch.setenv("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE", "8")
    embedding, head_class = vocab_embedding_classes
    native_loader = embedding.weight_loader
    refreshed = []
    monkeypatch.setattr(vllm_runtime, "_mark_lm_head_weight_cache_refreshable", refreshed.append)

    vllm_runtime._patch_qwen_lm_head_padding()
    head = head_class(8) if positional else head_class(num_embeddings=8)

    assert head._rl_kernel_real_vocab_size == 8
    assert getattr(head, vllm_runtime._STRICT_PROJECTION_MARKER) == "lm_head"
    assert head.padding_size == head.org_vocab_size == head.num_embeddings_padded == 8
    assert head.org_num_embeddings is None
    assert head.weight.weight_loader.__func__ is not native_loader
    loaded = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    head.weight.weight_loader(head.weight, loaded)
    assert len(refreshed) == 1 and refreshed[0] is head.weight
    torch.testing.assert_close(head.weight, loaded)


@pytest.mark.parametrize(("real", "padded"), [(0, 8), (-1, 8), (10, 8), (7, 7), (6, 7)])
def test_invalid_vocab_lm_head_contract_fails(monkeypatch, vocab_embedding_classes, real, padded):
    monkeypatch.setenv("RL_KERNEL_VLLM_REAL_VOCAB_SIZE", str(real))
    monkeypatch.setenv("RL_KERNEL_VLLM_PADDED_VOCAB_SIZE", str(padded))
    with pytest.raises(RuntimeError, match="invalid strict rollout vocab contract"):
        vllm_runtime._patch_qwen_lm_head_padding()


def test_worker_readback_reinstall_uses_current_integration_once(monkeypatch):
    calls = []

    class Worker:
        def load_model(self, value):
            calls.append(("load", value))
            return value

    module = ModuleType("vllm.v1.worker.gpu_worker")
    module.Worker = Worker
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        VllmIntegration, "activate_persistence", lambda integration: calls.append(integration)
    )
    plan = IntegrationPlan.from_case_ids(ffn="P/P")
    first = VllmIntegration(plan, rl_kernel_operators={}, defer_persist=True)
    second = VllmIntegration(plan, rl_kernel_operators={}, defer_persist=True)
    clear_active_integration("vllm")
    try:
        set_active_integration("vllm", first)
        vllm_runtime._patch_worker_readback()
        wrapped = Worker.load_model
        assert Worker().load_model("first") == "first"

        clear_active_integration("vllm")
        assert Worker().load_model("inactive") == "inactive"
        set_active_integration("vllm", second)
        vllm_runtime._patch_worker_readback()
        assert Worker.load_model is wrapped
        assert Worker().load_model("second") == "second"
        assert calls == [first, ("load", "first"), ("load", "inactive"), second, ("load", "second")]
    finally:
        clear_active_integration("vllm")


@pytest.mark.parametrize("mode", ["observe", "strict-no-attention", "full-strict-rollout"])
@pytest.mark.parametrize("worker_sampler", [False, True])
def test_profile_and_real_rollout_evidence(monkeypatch, mode, worker_sampler):
    monkeypatch.setattr(torch.version, "hip", None)
    strict_logp = mode != "observe"
    strict_attention = mode == "full-strict-rollout"
    plan = IntegrationPlan.from_case_ids(
        attention="R/R" if strict_attention else "P/P",
        ffn="R/R" if strict_logp else "P/P",
        logp="R/R" if strict_logp else "P/P",
    )
    integration = VllmIntegration(plan, rl_kernel_operators={})
    monkeypatch.setattr(vllm_runtime, "get_active_integration", lambda _: integration)

    class Attention:
        def forward(self, layer, query, key, value, kv_cache, attn_metadata, output):
            return output.zero_() if attn_metadata is None else output.fill_(1)

    registry = ModuleType("vllm.v1.attention.backends.registry")
    registry.AttentionBackendEnum = SimpleNamespace(FLASH_ATTN="FLASH_ATTN")
    registry.register_backend = lambda *_: None
    flash = ModuleType("vllm.v1.attention.backends.flash_attn")
    flash.FlashAttentionImpl = Attention
    flash.FlashAttentionBackend = type("Backend", (), {})
    flash.FlashAttentionMetadataBuilder = type("MetadataBuilder", (), {})
    config = ModuleType("vllm.config")
    config.get_current_vllm_config = lambda: SimpleNamespace(parallel_config=SimpleNamespace())
    for module in (registry, flash, config):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    for name in (
        "RlKernelAttentionImpl",
        "RlKernelAttentionBackend",
        "RlKernelAttentionMetadataBuilder",
    ):
        monkeypatch.setattr(vllm_runtime, name, None, raising=False)
    for name in ("_RLK_ATTENTION_IMPL", "_RLK_ATTENTION_BACKEND", "_RLK_ATTENTION_BUILDER"):
        monkeypatch.setattr(vllm_runtime, name, None)
    monkeypatch.setattr(vllm_runtime.VllmAttentionOperator, "bind_inference", lambda self: None)
    actual_attention = vllm_runtime.VllmAttentionOperator.__call__

    def strict_forward(operator, impl, layer, query, key, value, kv_cache, attn_metadata, output):
        if attn_metadata is None:
            return actual_attention(
                operator, impl, layer, query, key, value, kv_cache, attn_metadata, output
            )
        return output.fill_(1)

    monkeypatch.setattr(vllm_runtime.VllmAttentionOperator, "__call__", strict_forward)
    vllm_runtime._register_attention_backend(integration)

    class Sampler:
        def forward(self, logits, sampling_metadata):
            return logits

        def __call__(self, logits, input_batch):
            return logits

    sampler_module = ModuleType(
        "vllm.v1.worker.gpu.sample.sampler" if worker_sampler else "vllm.v1.sample.sampler"
    )

    class InputBatch:
        @classmethod
        def make_dummy(cls):
            batch = cls()
            batch.req_ids = ["req_0"]
            return batch

    sampler_module.Sampler = Sampler
    sampler_module.InputBatch = InputBatch
    monkeypatch.setitem(sys.modules, sampler_module.__name__, sampler_module)
    routed = []

    def fake_logp(original, **kwargs):
        def score(sampler, *args, **call_kwargs):
            routed.append("logp")
            return original(sampler, *args, **call_kwargs)

        return score

    monkeypatch.setattr(vllm_runtime, "VllmLogpOperator", fake_logp)
    if worker_sampler:
        vllm_runtime._patch_worker_sampler(integration, strict_linear_logp=strict_logp)
        sample = Sampler()
        profile = InputBatch.make_dummy()
        sample_kwarg = "input_batch"
        padding = SimpleNamespace(req_ids=["req_0"], is_padding=torch.tensor([True]))
        assert vllm_runtime._is_worker_sampler_profile_batch(padding)
    else:
        vllm_runtime._patch_sampler(integration, strict_linear_logp=strict_logp)
        sample = Sampler().forward
        profile = SimpleNamespace(
            max_num_logprobs=None,
            output_token_ids=[[]],
            spec_token_ids=[[]],
            no_penalties=True,
            bad_words_token_ids={},
            generators={},
        )
        sample_kwarg = "sampling_metadata"

    query = torch.full((1, 1, 1), 2.0)
    out = torch.empty_like(query)
    attention = vllm_runtime.RlKernelAttentionImpl()
    attention.forward(None, query, query, query, query, None, out)
    assert out.item() == 0.0
    assert sample(logits=query, **{sample_kwarg: profile}) is query
    readback = integration.readback()
    assert readback["profile_calls"] == {"attention": 1, "logp": 1}
    assert readback["operators"] == {}
    assert not routed

    attention.forward(None, query, query, query, query, attn_metadata=object(), output=out)
    assert out.item() == 1.0
    if strict_logp:
        integration.install_operator("ffn", torch.neg)
        integration.execute("ffn", torch.neg, query)
    real_batch = InputBatch() if worker_sampler else SimpleNamespace(max_num_logprobs=1)
    if worker_sampler:
        real_batch.req_ids = profile.req_ids
    assert sample(query, real_batch) is query
    assert routed == (["logp"] if strict_logp else [])
    expected = {"attention": 1, "logp": 1}
    if strict_logp:
        expected["ffn"] = 1
    assert {
        name: op["call_count"] for name, op in integration.readback()["operators"].items()
    } == expected
