# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU regression coverage for multi-family vLLM strict projections and auditing."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common.state import clear_active_integration, set_active_integration
from rl_engine.integrations.engines.rollout.vllm import runtime as vllm_runtime
from rl_engine.integrations.engines.rollout.vllm.adapter import VllmIntegration
from rl_engine.integrations.engines.rollout.vllm.operators import VllmAttentionOperator
from rl_engine.runtime.plan import IntegrationPlan


def _patch_fake_vllm_modules(
    monkeypatch,
    *,
    include_qwen2: bool = True,
    include_qwen3: bool = True,
    include_qwen3_moe: bool = True,
):
    class FakeRMSNorm:
        def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
            self.weight = torch.nn.Parameter(torch.ones(hidden_size))
            self.variance_epsilon = eps
            self.variance_size_override = None
            self.has_weight = True

        def forward_native(self, x, residual=None):
            return (x, residual) if residual is not None else x

        def forward_cuda(self, x, residual=None):
            return self.forward_native(x, residual)

        def __call__(self, x, residual=None):
            return self._forward_method(x, residual)

    class FakeLinear:
        def __init__(
            self, in_features: int, out_features: int, *, bias: bool = False, prefix: str = ""
        ):
            self.weight = torch.nn.Parameter(torch.ones(out_features, in_features))
            self.bias = torch.nn.Parameter(torch.full((out_features,), 0.25)) if bias else None
            self.tp_size = 1
            self.prefix = prefix
            self.output_partition_sizes = [out_features]

        def __call__(self, method, x):
            return method.apply(self, x, self.bias), None

    class FakeLinearMethod:
        def apply(self, layer, x, bias=None):
            out = x @ layer.weight.t()
            return out if bias is None else out + bias

    class FakeRotary:
        def __init__(self) -> None:
            self.head_size = 4
            self.rotary_dim = 4
            self.max_position_embeddings = 16
            self.base = 10000.0
            self.cos_sin_cache = torch.ones((16, 4))
            self._forward_method = self.forward_cuda

        def forward_cuda(self, positions, q, k):
            return q, k

        def __call__(self, positions, q, k):
            return self._forward_method(positions, q, k)

    linear_method = FakeLinearMethod()

    class QKVParallelLinear(FakeLinear):
        pass

    class RowParallelLinear(FakeLinear):
        def forward(self, x):
            return x

    def make_attention_cls(name: str, *, default_qk_norm: bool, default_bias: bool):
        class AttentionBase:
            def __init__(self, *, qk_norm: bool = default_qk_norm, bias: bool = default_bias):
                self.head_dim = 4
                self.num_heads = 2
                self.num_kv_heads = 2
                self.q_size = 8
                self.kv_size = 8
                self.qkv_proj = QKVParallelLinear(8, 24, bias=bias, prefix=f"{name}.qkv_proj")
                self.o_proj = RowParallelLinear(8, 8, bias=bias, prefix=f"{name}.o_proj")
                self.rotary_emb = FakeRotary()
                if qk_norm:
                    self.q_norm = FakeRMSNorm(4)
                    self.k_norm = FakeRMSNorm(4)
                self.attn = lambda q, k, v: q

            def forward(self, positions, hidden_states):
                qkv, _ = self.qkv_proj(linear_method, hidden_states)
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
                if hasattr(self, "q_norm"):
                    q = self.q_norm(q.view(-1, self.num_heads, self.head_dim)).reshape(q.shape)
                    k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim)).reshape(k.shape)
                q, k = self.rotary_emb(positions, q, k)
                out, _ = self.o_proj(linear_method, self.attn(q, k, v))
                return out

            def __call__(self, positions, hidden_states):
                return self.forward(positions, hidden_states)

        AttentionBase.__name__ = name
        return AttentionBase

    qwen2_cls = make_attention_cls("Qwen2Attention", default_qk_norm=False, default_bias=True)
    qwen3_cls = make_attention_cls("Qwen3Attention", default_qk_norm=True, default_bias=False)
    qwen3_moe_cls = make_attention_cls(
        "Qwen3MoeAttention", default_qk_norm=True, default_bias=False
    )

    layernorm_mod = ModuleType("vllm.model_executor.layers.layernorm")
    layernorm_mod.RMSNorm = FakeRMSNorm
    linear_mod = ModuleType("vllm.model_executor.layers.linear")
    linear_mod.RowParallelLinear = RowParallelLinear
    linear_mod.UnquantizedLinearMethod = FakeLinearMethod
    rotary_mod = ModuleType("vllm.model_executor.layers.rotary_embedding")
    rotary_mod.RotaryEmbedding = FakeRotary
    config_mod = ModuleType("vllm.config")

    class CompilationMode:
        NONE = "NONE"
        VLLM_COMPILE = "VLLM_COMPILE"

    class CUDAGraphMode:
        NONE = "NONE"
        FULL = "FULL"

    config_mod.CompilationMode = CompilationMode
    config_mod.CUDAGraphMode = CUDAGraphMode
    config_mod.get_current_vllm_config_or_none = lambda: SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=False),
        compilation_config=SimpleNamespace(
            mode=CompilationMode.VLLM_COMPILE,
            cudagraph_mode=CUDAGraphMode.FULL,
        ),
    )

    modules: dict[str, ModuleType | None] = {}
    if "vllm" not in sys.modules:
        for pkg_name in (
            "vllm",
            "vllm.model_executor",
            "vllm.model_executor.layers",
            "vllm.model_executor.models",
        ):
            pkg = ModuleType(pkg_name)
            pkg.__path__ = []
            modules[pkg_name] = pkg
    modules.update(
        {
            "vllm.model_executor.layers.layernorm": layernorm_mod,
            "vllm.model_executor.layers.linear": linear_mod,
            "vllm.model_executor.layers.rotary_embedding": rotary_mod,
            "vllm.config": config_mod,
        }
    )
    if include_qwen3:
        m = ModuleType("vllm.model_executor.models.qwen3")
        m.Qwen3Attention = qwen3_cls
        modules["vllm.model_executor.models.qwen3"] = m
    else:
        modules["vllm.model_executor.models.qwen3"] = None
    if include_qwen2:
        m = ModuleType("vllm.model_executor.models.qwen2")
        m.Qwen2Attention = qwen2_cls
        modules["vllm.model_executor.models.qwen2"] = m
    else:
        modules["vllm.model_executor.models.qwen2"] = None
    if include_qwen3_moe:
        m = ModuleType("vllm.model_executor.models.qwen3_moe")
        m.Qwen3MoeAttention = qwen3_moe_cls
        modules["vllm.model_executor.models.qwen3_moe"] = m
    else:
        modules["vllm.model_executor.models.qwen3_moe"] = None

    for mod_name, mod_obj in modules.items():
        monkeypatch.setitem(sys.modules, mod_name, mod_obj)
    return FakeLinear, linear_method, qwen2_cls, qwen3_cls, qwen3_moe_cls, QKVParallelLinear


def test_patch_qwen3_strict_model_resolves_and_executes_all_qwen_families(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "1")
    vllm_runtime._STRICT_PROJECTION_STATS.reset()
    _, _, qwen2_cls, qwen3_cls, qwen3_moe_cls, _ = _patch_fake_vllm_modules(monkeypatch)
    gemm_calls = []

    def fake_det_gemm(a, b):
        gemm_calls.append((tuple(a.shape), tuple(b.shape)))
        return a @ b

    vllm_runtime._patch_qwen3_strict_model(det_gemm=fake_det_gemm)
    x = torch.ones((2, 8))
    positions = torch.tensor([0, 1])

    for cls, expected_bias in ((qwen2_cls, True), (qwen3_cls, False), (qwen3_moe_cls, False)):
        attn = cls()
        assert getattr(attn.qkv_proj, vllm_runtime._STRICT_PROJECTION_MARKER) == "qkv"
        assert getattr(attn.o_proj, vllm_runtime._STRICT_PROJECTION_MARKER) == "o_proj"
        out = attn(positions, x)
        assert out.shape == (2, 8)
        assert (attn.qkv_proj.bias is not None) is expected_bias
        if expected_bias:
            expected_q = torch.full((2, 8), 8.25)
            expected_out = expected_q @ attn.o_proj.weight.t() + 0.25
            torch.testing.assert_close(out, expected_out)

    counts = vllm_runtime.strict_attention_projection_counts()
    assert counts == {
        "bound_projections": {"qkv": 3, "o_proj": 3},
        "executed_projections": {"qkv": 3, "o_proj": 3},
    }
    assert len(gemm_calls) == 6


def test_patch_qwen3_strict_model_guards_missing_qk_norm_on_rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "7.1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("RL_KERNEL_STRICT_CANONICAL_TP", "1")
    vllm_runtime._STRICT_PROJECTION_STATS.reset()

    rocm_rope_mod = ModuleType("rl_engine.backends.rocm.rope.rope")
    rocm_rope_mod.RocmDeterministicRoPEOp = lambda: SimpleNamespace(
        build_position_table=lambda max_pos, head_size, **_k: (
            torch.ones(max_pos, head_size // 2),
            torch.zeros(max_pos, head_size // 2),
        ),
        forward_token_major=lambda value, *_a, **_k: value,
    )
    rocm_gemm_mod = ModuleType("rl_engine.backends.rocm.gemm.det_gemm")
    rocm_gemm_mod.det_gemm_linear_all_reduce_inference = None
    rocm_gemm_mod.register_det_gemm_all_reduce_staging = None
    rocm_gemm_mod.row_parallel_reduce_from_slot = None
    monkeypatch.setitem(sys.modules, "rl_engine.backends.rocm.rope.rope", rocm_rope_mod)
    monkeypatch.setitem(sys.modules, "rl_engine.backends.rocm.gemm.det_gemm", rocm_gemm_mod)

    _, _, qwen2_cls, qwen3_cls, _, _ = _patch_fake_vllm_modules(
        monkeypatch, include_qwen3_moe=False
    )
    vllm_runtime._patch_qwen3_strict_model(det_gemm=lambda a, b: a @ b)

    qwen2 = qwen2_cls(qk_norm=False)
    assert not hasattr(qwen2, "q_norm")
    assert not hasattr(qwen2, "k_norm")
    out2 = qwen2(torch.tensor([0, 1]), torch.ones((2, 8)))
    assert out2.shape == (2, 8)

    qwen3 = qwen3_cls()
    assert getattr(qwen3.q_norm, vllm_runtime._STRICT_ATTENTION_RMS_NORM_MARKER) is True
    assert getattr(qwen3.k_norm, vllm_runtime._STRICT_ATTENTION_RMS_NORM_MARKER) is True

    counts = vllm_runtime.strict_attention_projection_counts()
    assert counts["bound_projections"] == {"qkv": 2, "o_proj": 2}
    assert counts["executed_projections"] == {"qkv": 1, "o_proj": 1}


def test_patch_qwen3_strict_model_skips_missing_optional_modules_and_fails_if_none(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    _patch_fake_vllm_modules(
        monkeypatch, include_qwen2=True, include_qwen3=False, include_qwen3_moe=False
    )
    classes = vllm_runtime._resolve_production_attention_classes()
    assert len(classes) == 1 and classes[0].__name__ == "Qwen2Attention"

    _patch_fake_vllm_modules(
        monkeypatch, include_qwen2=False, include_qwen3=False, include_qwen3_moe=False
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models.qwen3",
        ModuleType("vllm.model_executor.models.qwen3"),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models.qwen2",
        ModuleType("vllm.model_executor.models.qwen2"),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models.qwen3_moe",
        ModuleType("vllm.model_executor.models.qwen3_moe"),
    )
    with pytest.raises(RuntimeError, match="no supported Qwen attention classes"):
        vllm_runtime._resolve_production_attention_classes()


def test_cuda_graph_replay_and_live_operator_readback_count_projections(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(vllm_runtime, "_VLLM_DUMMY_RUN_ACTIVE", False)
    vllm_runtime._STRICT_PROJECTION_STATS.reset()
    _, linear_method, qwen2_cls, _, _, _ = _patch_fake_vllm_modules(
        monkeypatch, include_qwen3=False, include_qwen3_moe=False
    )

    class FakeGraph:
        def replay(self):
            return "replayed"

    class GraphWrapper:
        def __init__(self, cuda_graph):
            self.cuda_graph = cuda_graph

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    monkeypatch.setattr(torch.cuda, "graph", GraphWrapper)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)

    plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="P/P", logp="P/P")
    integration = VllmIntegration(plan, rl_kernel_operators={})
    op = VllmAttentionOperator(projection_stats=vllm_runtime.strict_attention_projection_counts)
    integration.install_operator("attention", op)
    integration.record_installed_hook("attention", "fake.attn")
    integration.install_operator("ffn", lambda x: x)
    vllm_runtime._patch_graph_replay(integration, lambda x: x)
    vllm_runtime._patch_qwen3_strict_model(det_gemm=lambda a, b: a @ b)

    attn = qwen2_cls()
    x = torch.ones((2, 8))
    positions = torch.tensor([0, 1])

    graph = FakeGraph()
    with torch.cuda.graph(graph):
        attn(positions, x)
    assert vllm_runtime.strict_attention_projection_counts()["executed_projections"] == {
        "qkv": 0,
        "o_proj": 0,
    }

    assert graph.replay() == "replayed"
    assert graph.replay() == "replayed"
    monkeypatch.setattr(vllm_runtime, "_VLLM_DUMMY_RUN_ACTIVE", True)
    assert graph.replay() == "replayed"
    monkeypatch.setattr(vllm_runtime, "_VLLM_DUMMY_RUN_ACTIVE", False)

    op._record_phase_provenance(
        "decode",
        {
            "runtime_platform": "cuda",
            "deterministic_projection": op._deterministic_projection_provenance("cuda"),
        },
    )
    integration.record_execution("attention", op, call_count=1)
    attn.o_proj(linear_method, x)

    readback = integration.readback()
    det_proj = readback["operators"]["attention"]["provenance"]["execution"][
        "deterministic_projection"
    ]
    assert det_proj["bound_projections"] == {"qkv": 1, "o_proj": 1}
    assert det_proj["executed_projections"] == {"qkv": 2, "o_proj": 3}


def test_unmarked_attention_projection_records_fallback_but_mlp_moe_lmhead_do_not(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    vllm_runtime._STRICT_PROJECTION_STATS.reset()
    FakeLinear, linear_method, _, _, _, QKVParallelLinear = _patch_fake_vllm_modules(monkeypatch)
    plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="P/P", logp="P/P")
    integration = VllmIntegration(plan, rl_kernel_operators={})
    clear_active_integration("vllm")
    set_active_integration("vllm", integration)
    try:
        vllm_runtime._patch_qwen3_strict_model(det_gemm=lambda a, b: a @ b)
        x = torch.ones((2, 8))

        for prefix, marker in (
            ("model.layers.0.mlp.gate_up_proj", None),
            ("model.layers.0.mlp.down_proj", None),
            ("model.layers.0.mlp.gate", None),
            ("model.layers.0.mlp.shared_expert_gate", None),
            ("lm_head", "lm_head"),
            ("", None),
        ):
            layer = FakeLinear(8, 8, prefix=prefix)
            if marker is not None:
                setattr(layer, vllm_runtime._STRICT_PROJECTION_MARKER, marker)
            linear_method.apply(layer, x)
        assert integration.readback()["fallbacks"] == []

        unpatched_o_proj = FakeLinear(8, 8, prefix="model.layers.0.self_attn.o_proj")
        linear_method.apply(unpatched_o_proj, x)
        unpatched_qkv = QKVParallelLinear(8, 24, prefix="custom.layer")
        linear_method.apply(unpatched_qkv, x)

        fallbacks = integration.readback()["fallbacks"]
        assert len(fallbacks) == 2
        assert all(fb["module"] == "attention" for fb in fallbacks)
        assert "o_proj" in fallbacks[0]["reason"]
        assert "qkv_proj" in fallbacks[1]["reason"]
    finally:
        clear_active_integration("vllm")


def test_patch_qwen3_strict_model_installs_graph_replay_and_rejects_compiled_unmarked_projection(
    monkeypatch,
):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(vllm_runtime, "_VLLM_DUMMY_RUN_ACTIVE", False)
    vllm_runtime._STRICT_PROJECTION_STATS.reset()
    FakeLinear, linear_method, qwen2_cls, _, _, _ = _patch_fake_vllm_modules(
        monkeypatch, include_qwen3=False, include_qwen3_moe=False
    )

    class FakeGraph:
        def replay(self):
            return "replayed"

    class GraphWrapper:
        def __init__(self, cuda_graph):
            self.cuda_graph = cuda_graph

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    monkeypatch.setattr(torch.cuda, "graph", GraphWrapper)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)

    plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="P/P", logp="P/P")
    integration = VllmIntegration(plan, rl_kernel_operators={})
    clear_active_integration("vllm")
    set_active_integration("vllm", integration)
    try:
        # _patch_qwen3_strict_model must install graph replay without _patch_qwen_ffn.
        vllm_runtime._patch_qwen3_strict_model(det_gemm=lambda a, b: a @ b)
        attn = qwen2_cls()
        x = torch.ones((2, 8))
        positions = torch.tensor([0, 1])

        graph = FakeGraph()
        with torch.cuda.graph(graph):
            attn(positions, x)
        assert graph.replay() == "replayed"
        assert vllm_runtime.strict_attention_projection_counts()["executed_projections"] == {
            "qkv": 1,
            "o_proj": 1,
        }

        unmarked_qkv = FakeLinear(8, 24, prefix="model.layers.0.self_attn.qkv_proj")

        def compiled_fn(tensor):
            return linear_method.apply(unmarked_qkv, tensor)

        compiled = torch.compile(compiled_fn, backend="eager")
        with pytest.raises(RuntimeError, match="unpatched under torch.compile"):
            compiled(x)
        assert any(
            fb["module"] == "attention" and "compiled stock apply" in fb["reason"]
            for fb in integration.readback()["fallbacks"]
        )
    finally:
        clear_active_integration("vllm")


def test_persisted_readback_flushes_verified_projection_counts_after_two_attention_steps(
    monkeypatch, tmp_path
):
    import json

    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(vllm_runtime, "_VLLM_DUMMY_RUN_ACTIVE", False)
    monkeypatch.setenv("RL_KERNEL_READBACK_DIR", str(tmp_path))
    vllm_runtime._STRICT_PROJECTION_STATS.reset()
    _, linear_method, qwen2_cls, _, _, _ = _patch_fake_vllm_modules(
        monkeypatch, include_qwen3=False, include_qwen3_moe=False
    )

    plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="P/P", logp="P/P")
    op = VllmAttentionOperator(projection_stats=vllm_runtime.strict_attention_projection_counts)
    integration = VllmIntegration(plan, rl_kernel_operators={"attention": op})
    integration.record_installed_hook("attention", "fake.attn")
    clear_active_integration("vllm")
    set_active_integration("vllm", integration)
    try:
        vllm_runtime._patch_qwen3_strict_model(det_gemm=lambda a, b: a @ b)
        attn = qwen2_cls()
        x = torch.ones((2, 8))

        def run_step() -> None:
            attn.qkv_proj(linear_method, x)
            op._record_phase_provenance(
                "prefill",
                {
                    "runtime_platform": "cuda",
                    "deterministic_projection": op._deterministic_projection_provenance("cuda"),
                },
            )
            integration.record_execution("attention", op, call_count=1)
            attn.o_proj(linear_method, x)

        run_step()
        (readback_file,) = tmp_path.glob("vllm-rollout-*.json")
        first = json.loads(readback_file.read_text(encoding="utf-8"))
        assert (
            first["operators"]["attention"]["provenance"]["execution"]["deterministic_projection"][
                "executed_projections"
            ]["o_proj"]
            == 0
        )

        # Layer 1 / step 2 flips projection verification to True and immediately flushes to disk.
        run_step()
        second = json.loads(readback_file.read_text(encoding="utf-8"))
        det_proj = second["operators"]["attention"]["provenance"]["execution"][
            "deterministic_projection"
        ]
        from rl_engine.integrations.common.readiness import strict_readiness_issues

        assert det_proj["bound_projections"] == {"qkv": 1, "o_proj": 1}
        assert det_proj["executed_projections"] == {"qkv": 2, "o_proj": 1}
        assert strict_readiness_issues(second) == []
    finally:
        clear_active_integration("vllm")


def test_pcp_phase_records_deterministic_projection_and_gates_strict_readiness(monkeypatch):
    from rl_engine.integrations.common.readiness import strict_readiness_issues
    from rl_engine.integrations.engines.rollout.vllm import operators as framework_operators

    stats = {
        "bound_projections": {"qkv": 0, "o_proj": 0},
        "executed_projections": {"qkv": 0, "o_proj": 0},
    }

    class FakeHandle:
        provenance: dict[str, object] = {}

        def get(self, tensor, *, topology):
            del tensor, topology
            return SimpleNamespace(bind_accelerator_runtime=lambda *_args, **_kwargs: object())

    monkeypatch.setattr(framework_operators, "_require_attention_accelerator", lambda _t: "cuda")
    monkeypatch.setattr(framework_operators, "_vllm_tp_coordinates", lambda: (1, 0, None))

    op = VllmAttentionOperator(handle=FakeHandle(), projection_stats=lambda: dict(stats))
    op._pcp = SimpleNamespace(
        world=2,
        rank=0,
        forward=lambda _rt, _impl, _q, out, *_args: out,
    )
    query = torch.zeros(1, 2, 8, dtype=torch.bfloat16)
    kv_cache = torch.zeros(2, 1, 4, 16, dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        block_table=torch.tensor([[0]], dtype=torch.int32),
        num_actual_tokens=1,
    )
    impl = SimpleNamespace(head_size=8, num_heads=2, num_kv_heads=1)

    op(impl, object(), query, query, query, kv_cache, metadata)

    plan = IntegrationPlan.from_case_ids(attention="R/R", ffn="P/P", logp="P/P")
    integration = VllmIntegration(plan, rl_kernel_operators={"attention": op})
    integration.record_installed_hook("attention", "fake.attn")
    integration.record_execution("attention", op, call_count=1)

    pcp_det_proj = op.provenance["execution"]["deterministic_projection"]
    assert pcp_det_proj["bound_projections"] == {"qkv": 0, "o_proj": 0}
    assert pcp_det_proj["executed_projections"] == {"qkv": 0, "o_proj": 0}
    assert strict_readiness_issues(integration.readback())

    stats["bound_projections"] = {"qkv": 1, "o_proj": 1}
    stats["executed_projections"] = {"qkv": 1, "o_proj": 1}
    assert strict_readiness_issues(integration.readback()) == []
