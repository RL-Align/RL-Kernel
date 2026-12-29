# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from types import SimpleNamespace

import pytest
import torch

import rl_engine.integrations.common.operators as common_operators
import rl_engine.integrations.engines.train.megatron.operators as megatron_operators
import rl_engine.integrations.engines.train.megatron.runtime as megatron_runtime
from rl_engine.integrations.engines.train.megatron.operators import (
    MegatronAttentionOperator,
    MegatronFFNOperator,
)
from rl_engine.integrations.engines.train.megatron.runtime import (
    _CanonicalColumnProjection,
    _patch_strict_attention_projections,
)


def _parallel_state(tp_world: int = 1, cp_world: int = 1):
    return SimpleNamespace(
        get_context_parallel_world_size=lambda: cp_world,
        get_context_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: tp_world,
        get_tensor_model_parallel_rank=lambda: 0,
        get_context_parallel_group=lambda: None,
    )


def test_projection_op_selects_ascend_when_npu_is_available(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(common_operators, "_npu_available", lambda: True)
    monkeypatch.setattr(
        "rl_engine.backends.ascend.gemm.det_gemm.DetGemmAscendOp",
        lambda: sentinel,
        raising=False,
    )

    import rl_engine.backends.ascend.gemm.det_gemm as det_gemm

    monkeypatch.setattr(det_gemm, "DetGemmAscendOp", lambda: sentinel)
    assert common_operators._strict_attention_projection_op() is sentinel


def test_npu_projection_calls_linear_without_cuda_column_autograd(monkeypatch):
    calls = []

    class Gemm:
        def linear(self, activations, weight):
            calls.append((tuple(activations.shape), tuple(weight.shape)))
            return activations @ weight.t()

    def rejected(*args, **kwargs):
        del args, kwargs
        raise AssertionError("NPU projection must not use the CUDA column autograd")

    monkeypatch.setattr(megatron_runtime, "_tensor_on_npu", lambda tensor: True)
    monkeypatch.setattr(_CanonicalColumnProjection, "apply", staticmethod(rejected))

    class ColumnLinear:
        def __init__(self):
            self.allreduce_dgrad = True

        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input

    class RowLinear:
        def _forward_impl(self, input, weight, *args, **kwargs):
            del args, kwargs
            return input

    class SelfAttention:
        def __init__(self):
            self.linear_qkv = ColumnLinear()
            self.linear_proj = RowLinear()

    _patch_strict_attention_projections(
        self_attention_cls=SelfAttention,
        column_linear_cls=ColumnLinear,
        row_linear_cls=RowLinear,
        det_gemm=Gemm(),
    )
    attention = SelfAttention()
    value = torch.tensor([[1.0, 2.0]])
    weight = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])

    output = attention.linear_qkv._forward_impl(value, weight, bias=None)

    assert calls == [((1, 2), (3, 2))]
    assert torch.equal(output, torch.tensor([[1.0, 2.0, 3.0]]))


def test_npu_attention_calls_ascend_kernel(monkeypatch):
    seen = {}

    class Attention:
        def forward_with_lse(self, q, k, v, *, causal, scale):
            seen["shape"] = tuple(q.shape)
            seen["causal"] = causal
            seen["scale"] = scale
            return q, None

    monkeypatch.setattr(megatron_operators, "_is_npu_tensor", lambda tensor: True)
    monkeypatch.setattr(
        megatron_operators,
        "_megatron_parallel_state",
        lambda: _parallel_state(),
    )
    operator = MegatronAttentionOperator(handle=SimpleNamespace())
    operator._ascend_attention = Attention()
    query = torch.zeros(3, 1, 2, 4)
    module = SimpleNamespace(softmax_scale=0.25)

    output = operator(module, query, query, query, attention_mask=None)

    assert seen == {"shape": (1, 2, 3, 4), "causal": True, "scale": 0.25}
    assert output.shape == (3, 1, 8)


def test_npu_attention_rejects_tensor_parallel(monkeypatch):
    monkeypatch.setattr(megatron_operators, "_is_npu_tensor", lambda tensor: True)
    monkeypatch.setattr(
        megatron_operators,
        "_megatron_parallel_state",
        lambda: _parallel_state(tp_world=2),
    )
    operator = MegatronAttentionOperator(handle=SimpleNamespace())
    operator._ascend_attention = SimpleNamespace()
    query = torch.zeros(2, 1, 2, 4)

    with pytest.raises(RuntimeError, match="TP=1"):
        operator(SimpleNamespace(), query, query, query, attention_mask=None)


def test_npu_ffn_uses_packed_ascend_linear(monkeypatch):
    calls = []

    class Gemm:
        def linear(self, activations, weight):
            calls.append(tuple(weight.shape))
            return activations @ weight.t()

    class SwiGLU:
        def __call__(self, gate, up):
            return gate + up

    monkeypatch.setattr(megatron_operators, "_is_npu_tensor", lambda tensor: True)
    monkeypatch.setattr(
        megatron_operators,
        "_megatron_parallel_state",
        lambda: _parallel_state(),
    )
    operator = MegatronFFNOperator(handle=SimpleNamespace(provenance={}))
    operator._ascend_gemm = Gemm()
    operator._ascend_swiglu = SwiGLU()
    hidden = torch.ones(2, 1, 4)
    fused = torch.ones(10, 4)
    down = torch.ones(4, 5)
    module = SimpleNamespace(
        config=SimpleNamespace(
            add_bias_linear=False,
            gated_linear_unit=True,
            sequence_parallel=False,
        ),
        linear_fc1=SimpleNamespace(weight=fused),
        linear_fc2=SimpleNamespace(weight=down),
    )

    output, bias = operator(module, hidden)

    assert calls == [(10, 4), (4, 5)]
    assert bias is None
    assert output.shape == (2, 1, 4)
    assert operator.provenance["execution"]["actual_backend"] == ("rlkernel.ascend.det_gemm_swiglu")


@pytest.mark.parametrize(
    "shape, message",
    [((2, 5, 4), "two-dimensional"), ((9, 4), "equal"), ((0, 4), "non-empty")],
)
def test_npu_ffn_rejects_invalid_packed_weight_before_gemm(monkeypatch, shape, message):
    monkeypatch.setattr(megatron_operators, "_is_npu_tensor", lambda tensor: True)
    monkeypatch.setattr(megatron_operators, "_megatron_parallel_state", _parallel_state)
    operator = MegatronFFNOperator(handle=SimpleNamespace(provenance={}))
    monkeypatch.setattr(operator, "_npu_gemm", lambda: pytest.fail("invalid weight reached GEMM"))
    module = SimpleNamespace(
        config=SimpleNamespace(gated_linear_unit=True),
        linear_fc1=SimpleNamespace(weight=torch.empty(shape)),
        linear_fc2=SimpleNamespace(weight=torch.empty(4, 5)),
    )
    with pytest.raises(RuntimeError, match=message):
        operator(module, torch.ones(2, 1, 4))


def _install_fake_megatron(monkeypatch, tp_world: int = 1):
    import sys
    from types import ModuleType

    def package(name):
        module = ModuleType(name)
        module.__package__ = name
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        parent_name, _, child = name.rpartition(".")
        if parent_name and parent_name in sys.modules:
            setattr(sys.modules[parent_name], child, module)
        return module

    package("megatron")
    package("megatron.core")
    package("megatron.core.models")
    package("megatron.core.models.gpt")
    package("megatron.core.tensor_parallel")

    class ParallelState:
        @staticmethod
        def model_parallel_is_initialized():
            return True

        @staticmethod
        def get_tensor_model_parallel_world_size():
            return tp_world

    parallel_state = ModuleType("megatron.core.parallel_state")
    parallel_state.model_parallel_is_initialized = ParallelState.model_parallel_is_initialized
    parallel_state.get_tensor_model_parallel_world_size = (
        ParallelState.get_tensor_model_parallel_world_size
    )
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", parallel_state)
    sys.modules["megatron.core"].parallel_state = parallel_state

    class ColumnParallelLinear:
        def __init__(self):
            self.weight = None
            self.bias = None
            self.sequence_parallel = False

        def forward(self, input_, weight=None, runtime_gather_output=None):
            del weight, runtime_gather_output
            return ("original", tuple(input_.shape))

    layers = ModuleType("megatron.core.tensor_parallel.layers")
    layers.ColumnParallelLinear = ColumnParallelLinear
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel.layers", layers)
    sys.modules["megatron.core.tensor_parallel"].layers = layers

    class GPTModel:
        def __init__(self):
            self.output_layer = ColumnParallelLinear()

    gpt_model = ModuleType("megatron.core.models.gpt.gpt_model")
    gpt_model.GPTModel = GPTModel
    monkeypatch.setitem(sys.modules, "megatron.core.models.gpt.gpt_model", gpt_model)
    sys.modules["megatron.core.models.gpt"].gpt_model = gpt_model

    def vocab_parallel_cross_entropy(vocab_parallel_logits, target, label_smoothing=0.0):
        del target, label_smoothing
        return torch.zeros(vocab_parallel_logits.shape[:-1])

    cross_entropy = ModuleType("megatron.core.tensor_parallel.cross_entropy")
    cross_entropy.vocab_parallel_cross_entropy = vocab_parallel_cross_entropy
    monkeypatch.setitem(sys.modules, "megatron.core.tensor_parallel.cross_entropy", cross_entropy)
    tensor_parallel = sys.modules["megatron.core.tensor_parallel"]
    tensor_parallel.cross_entropy = cross_entropy
    tensor_parallel.vocab_parallel_cross_entropy = vocab_parallel_cross_entropy
    return GPTModel, ColumnParallelLinear, tensor_parallel


def test_npu_logp_uses_existing_ascend_ops(monkeypatch):
    gemm_calls = []
    logp_calls = []

    class Gemm:
        def linear(self, activations, weight):
            gemm_calls.append((tuple(activations.shape), tuple(weight.shape)))
            return torch.ones(activations.shape[0], weight.shape[0])

    class Logp:
        def __call__(self, logits, target):
            logp_calls.append((tuple(logits.shape), tuple(target.shape)))
            return torch.full(logits.shape[:-1], -1.5)

    import rl_engine.backends.ascend.gemm.det_gemm as det_gemm
    import rl_engine.backends.ascend.logprob.logp as logp_mod

    monkeypatch.setattr(det_gemm, "DetGemmAscendOp", lambda: Gemm())
    monkeypatch.setattr(logp_mod, "FusedLogpAscendOp", lambda: Logp())
    monkeypatch.setattr(megatron_runtime, "_is_npu_tensor", lambda tensor: True)
    GPTModel, ColumnParallelLinear, tensor_parallel = _install_fake_megatron(monkeypatch)

    megatron_runtime._patch_npu_logp()
    model = GPTModel()
    hidden = torch.zeros(2, 3, 4)
    weight = torch.zeros(6, 4)
    logits, bias = model.output_layer.forward(hidden, weight)
    other = ColumnParallelLinear()
    original = other.forward(hidden, weight)
    target = torch.zeros(2, 3, dtype=torch.long)
    loss = tensor_parallel.vocab_parallel_cross_entropy(logits, target)

    assert getattr(model.output_layer, "_rlk_npu_output_layer", False) is True
    assert gemm_calls == [((6, 4), (6, 4))]
    assert bias is None
    assert logits.shape == (2, 3, 6)
    assert original == ("original", (2, 3, 4))
    assert logp_calls == [((2, 3, 6), (2, 3))]
    assert torch.equal(loss, torch.full((2, 3), 1.5))


def test_npu_logp_keeps_megatron_cross_entropy_off_npu(monkeypatch):
    import rl_engine.backends.ascend.gemm.det_gemm as det_gemm
    import rl_engine.backends.ascend.logprob.logp as logp_mod

    monkeypatch.setattr(det_gemm, "DetGemmAscendOp", lambda: SimpleNamespace())
    monkeypatch.setattr(logp_mod, "FusedLogpAscendOp", lambda: SimpleNamespace())
    monkeypatch.setattr(megatron_runtime, "_is_npu_tensor", lambda tensor: False)
    _gpt, _column, tensor_parallel = _install_fake_megatron(monkeypatch)

    megatron_runtime._patch_npu_logp()
    logits = torch.zeros(2, 3, 6)
    target = torch.zeros(2, 3, dtype=torch.long)
    loss = tensor_parallel.vocab_parallel_cross_entropy(logits, target)

    assert torch.equal(loss, torch.zeros(2, 3))


def test_npu_logp_rejects_tensor_parallel(monkeypatch):
    import rl_engine.backends.ascend.gemm.det_gemm as det_gemm
    import rl_engine.backends.ascend.logprob.logp as logp_mod

    monkeypatch.setattr(det_gemm, "DetGemmAscendOp", lambda: SimpleNamespace())
    monkeypatch.setattr(logp_mod, "FusedLogpAscendOp", lambda: SimpleNamespace())
    _install_fake_megatron(monkeypatch, tp_world=2)

    with pytest.raises(RuntimeError, match="TP=1"):
        megatron_runtime._patch_npu_logp()


def test_npu_logp_skips_non_final_pipeline_stage(monkeypatch):
    """PP ranks with post_process=False legitimately have no LM head."""

    import rl_engine.backends.ascend.gemm.det_gemm as det_gemm
    import rl_engine.backends.ascend.logprob.logp as logp_mod

    monkeypatch.setattr(det_gemm, "DetGemmAscendOp", lambda: SimpleNamespace())
    monkeypatch.setattr(logp_mod, "FusedLogpAscendOp", lambda: SimpleNamespace())
    GPTModel, ColumnParallelLinear, _tp = _install_fake_megatron(monkeypatch)

    def init_with_pipeline_flag(self, *, post_process=True):
        self.post_process = post_process
        self.output_layer = ColumnParallelLinear() if post_process else None

    GPTModel.__init__ = init_with_pipeline_flag
    megatron_runtime._patch_npu_logp()

    intermediate = GPTModel(post_process=False)
    assert intermediate.output_layer is None

    final = GPTModel(post_process=True)
    assert getattr(final.output_layer, "_rlk_npu_output_layer", False) is True


def _install_fake_transformer_block(monkeypatch):
    import sys
    from types import ModuleType

    for name in (
        "megatron",
        "megatron.core",
        "megatron.core.transformer",
        "megatron.core.transformer.transformer_block",
    ):
        module = ModuleType(name)
        module.__package__ = name
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        parent_name, _, child = name.rpartition(".")
        if parent_name and parent_name in sys.modules:
            setattr(sys.modules[parent_name], child, module)

    class TransformerBlock:
        def __init__(self):
            self.layers = []

    sys.modules["megatron.core.transformer.transformer_block"].TransformerBlock = TransformerBlock
    return TransformerBlock


def test_megatron_install_joins_attention_hooks_and_rolls_back_block_norm(monkeypatch):
    from rl_engine.integrations.common.state import clear_active_integration, get_active_integration
    from rl_engine.runtime.plan import IntegrationPlan

    TransformerBlock = _install_fake_transformer_block(monkeypatch)
    original_init = TransformerBlock.__init__

    class FakeAttention:
        def forward(self, value):
            return value

    class FakeFFN:
        def forward(self, value):
            return value

    monkeypatch.setattr(megatron_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(megatron_runtime, "_patch_layer_alignment_diagnostics", lambda: None)
    monkeypatch.setattr(megatron_runtime, "_patch_strict_rocm_rope", lambda: None)
    monkeypatch.setattr(megatron_runtime, "_patch_strict_attention_projections", lambda: None)

    plan = IntegrationPlan.from_case_ids(attention="R/P", ffn="R/P")
    clear_active_integration("megatron")
    try:
        # Failure after TransformerBlock install must restore TransformerBlock.__init__
        # and avoid publishing a half-installed integration.
        original_patch_forward = megatron_runtime._patch_forward

        def fail_patch_forward(*args, **kwargs):
            del args, kwargs
            raise RuntimeError("forward patch failed")

        monkeypatch.setattr(megatron_runtime, "_patch_forward", fail_patch_forward)
        with pytest.raises(RuntimeError, match="forward patch failed"):
            megatron_runtime.install_megatron_integration(
                plan,
                attention_classes=(FakeAttention,),
                ffn_classes=(FakeFFN,),
            )
        assert TransformerBlock.__init__ is original_init
        assert get_active_integration("megatron") is None

        # Retry succeeds and preserves both TransformerBlock.ascend_block_norm and FakeAttention.
        monkeypatch.setattr(megatron_runtime, "_patch_forward", original_patch_forward)
        integration = megatron_runtime.install_megatron_integration(
            plan,
            attention_classes=(FakeAttention,),
            ffn_classes=(FakeFFN,),
        )
        assert TransformerBlock.__init__ is not original_init
        assert integration.readback()["installed_hooks"]["attention"] == (
            "TransformerBlock.ascend_block_norm,"
            f"{FakeAttention.__module__}.{FakeAttention.__name__}.forward"
        )
    finally:
        clear_active_integration("megatron")
        TransformerBlock.__init__ = original_init


def _install_full_fake_megatron_for_rollback(monkeypatch):
    import sys
    from types import ModuleType

    GPTModel, ColumnParallelLinear, tensor_parallel = _install_fake_megatron(monkeypatch)

    def _col_forward_impl(self, input, weight, *args, **kwargs):
        del weight, args, kwargs
        return input

    ColumnParallelLinear._forward_impl = _col_forward_impl

    class RowParallelLinear:
        def _forward_impl(self, input, weight, *args, **kwargs):
            del weight, args, kwargs
            return input

    sys.modules["megatron.core.tensor_parallel.layers"].RowParallelLinear = RowParallelLinear

    def _ensure_pkg(name):
        if name in sys.modules:
            return sys.modules[name]
        module = ModuleType(name)
        module.__package__ = name
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
        parent_name, _, child = name.rpartition(".")
        if parent_name and parent_name in sys.modules:
            setattr(sys.modules[parent_name], child, module)
        return module

    _ensure_pkg("megatron.core.transformer")

    class TransformerLayer:
        def forward(self, hidden_states, *args, **kwargs):
            del args, kwargs
            return hidden_states

    tl_mod = _ensure_pkg("megatron.core.transformer.transformer_layer")
    tl_mod.TransformerLayer = TransformerLayer

    class TransformerBlock:
        def __init__(self):
            self.layers = []

    tb_mod = _ensure_pkg("megatron.core.transformer.transformer_block")
    tb_mod.TransformerBlock = TransformerBlock

    class SelfAttention:
        def __init__(self):
            self.linear_qkv = ColumnParallelLinear()
            self.linear_proj = RowParallelLinear()

    def apply_rotary_pos_emb(tensor, freqs, config, cu_seqlens=None, mscale=1.0, cp_group=None):
        del freqs, config, cu_seqlens, mscale, cp_group
        return tensor

    attn_mod = _ensure_pkg("megatron.core.transformer.attention")
    attn_mod.SelfAttention = SelfAttention
    attn_mod.apply_rotary_pos_emb = apply_rotary_pos_emb

    return SimpleNamespace(
        GPTModel=GPTModel,
        ColumnParallelLinear=ColumnParallelLinear,
        RowParallelLinear=RowParallelLinear,
        tensor_parallel=tensor_parallel,
        cross_entropy=tensor_parallel.cross_entropy,
        TransformerLayer=TransformerLayer,
        TransformerBlock=TransformerBlock,
        SelfAttention=SelfAttention,
        attention_module=attn_mod,
    )


def test_megatron_install_rolls_back_all_patches_hooks_and_markers_on_partial_failure(monkeypatch):
    import rl_engine.backends.ascend.gemm.det_gemm as det_gemm
    import rl_engine.backends.ascend.logprob.logp as logp_mod
    from rl_engine.integrations.common.state import clear_active_integration, get_active_integration
    from rl_engine.runtime.plan import IntegrationPlan

    fake = _install_full_fake_megatron_for_rollback(monkeypatch)
    monkeypatch.setenv("RL_KERNEL_LAYER_ALIGNMENT_DIAGNOSTICS", "1")
    monkeypatch.setattr(megatron_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(det_gemm, "DetGemmAscendOp", lambda: SimpleNamespace())
    monkeypatch.setattr(logp_mod, "FusedLogpAscendOp", lambda: SimpleNamespace())
    monkeypatch.setattr(
        megatron_runtime, "_strict_attention_projection_op", lambda: SimpleNamespace()
    )

    class FakeAttention:
        def forward(self, value):
            return value

    class FakeFFN:
        def forward(self, value):
            return value

    orig_layer_fwd = fake.TransformerLayer.forward
    orig_gpt_init = fake.GPTModel.__init__
    orig_col_fwd = fake.ColumnParallelLinear.forward
    orig_col_impl = fake.ColumnParallelLinear._forward_impl
    orig_row_impl = fake.RowParallelLinear._forward_impl
    orig_tp_ce = fake.tensor_parallel.vocab_parallel_cross_entropy
    orig_ce_ce = fake.cross_entropy.vocab_parallel_cross_entropy
    orig_attn_init = fake.SelfAttention.__init__
    orig_block_init = fake.TransformerBlock.__init__
    orig_fake_attn_fwd = FakeAttention.forward
    orig_fake_ffn_fwd = FakeFFN.forward

    created_integrations = []
    real_integration_cls = megatron_runtime.MegatronIntegration

    def capture_integration(*args, **kwargs):
        inst = real_integration_cls(*args, **kwargs)
        created_integrations.append(inst)
        return inst

    monkeypatch.setattr(megatron_runtime, "MegatronIntegration", capture_integration)

    plan = IntegrationPlan.from_case_ids(attention="R/P", ffn="R/P", logp="R/P")
    clear_active_integration("megatron")
    try:
        # Case 1: fail on the second _patch_forward (FFN), AFTER diagnostics,
        # _patch_npu_logp, _patch_strict_attention_projections, TransformerBlock,
        # and FakeAttention _patch_forward + hook recording have all succeeded.
        real_patch_forward = megatron_runtime._patch_forward
        calls = {"count": 0}

        def fail_on_second_forward(cls, *, integration, module):
            calls["count"] += 1
            if calls["count"] == 2:
                raise RuntimeError("second forward patch failed")
            return real_patch_forward(cls, integration=integration, module=module)

        monkeypatch.setattr(megatron_runtime, "_patch_forward", fail_on_second_forward)
        with pytest.raises(RuntimeError, match="second forward patch failed"):
            megatron_runtime.install_megatron_integration(
                plan,
                attention_classes=(FakeAttention,),
                ffn_classes=(FakeFFN,),
            )

        assert fake.TransformerLayer.forward is orig_layer_fwd
        assert not hasattr(
            fake.TransformerLayer, megatron_runtime._STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER
        )
        assert fake.GPTModel.__init__ is orig_gpt_init
        assert not hasattr(fake.GPTModel, megatron_runtime._NPU_LOGP_PATCH_MARKER)
        assert fake.ColumnParallelLinear.forward is orig_col_fwd
        assert fake.ColumnParallelLinear._forward_impl is orig_col_impl
        assert fake.RowParallelLinear._forward_impl is orig_row_impl
        assert fake.tensor_parallel.vocab_parallel_cross_entropy is orig_tp_ce
        assert fake.cross_entropy.vocab_parallel_cross_entropy is orig_ce_ce
        assert fake.SelfAttention.__init__ is orig_attn_init
        assert not hasattr(fake.SelfAttention, megatron_runtime._STRICT_ATTENTION_PATCH_MARKER)
        assert fake.TransformerBlock.__init__ is orig_block_init
        assert FakeAttention.forward is orig_fake_attn_fwd
        assert not hasattr(FakeAttention, megatron_runtime._PATCH_MARKER)
        assert FakeFFN.forward is orig_fake_ffn_fwd
        assert not hasattr(FakeFFN, megatron_runtime._PATCH_MARKER)
        assert created_integrations[-1].readback()["installed_hooks"] == {}
        assert get_active_integration("megatron") is None

        # Case 2: fail at set_active_integration after ALL patches and hook records succeeded.
        monkeypatch.setattr(megatron_runtime, "_patch_forward", real_patch_forward)
        real_set_active = megatron_runtime.set_active_integration

        def fail_publish(*args, **kwargs):
            del args, kwargs
            raise RuntimeError("publish active integration failed")

        monkeypatch.setattr(megatron_runtime, "set_active_integration", fail_publish)
        with pytest.raises(RuntimeError, match="publish active integration failed"):
            megatron_runtime.install_megatron_integration(
                plan,
                attention_classes=(FakeAttention,),
                ffn_classes=(FakeFFN,),
            )

        assert fake.TransformerLayer.forward is orig_layer_fwd
        assert fake.GPTModel.__init__ is orig_gpt_init
        assert not hasattr(fake.GPTModel, megatron_runtime._NPU_LOGP_PATCH_MARKER)
        assert fake.SelfAttention.__init__ is orig_attn_init
        assert not hasattr(fake.SelfAttention, megatron_runtime._STRICT_ATTENTION_PATCH_MARKER)
        assert fake.TransformerBlock.__init__ is orig_block_init
        assert FakeAttention.forward is orig_fake_attn_fwd
        assert not hasattr(FakeAttention, megatron_runtime._PATCH_MARKER)
        assert FakeFFN.forward is orig_fake_ffn_fwd
        assert not hasattr(FakeFFN, megatron_runtime._PATCH_MARKER)
        assert created_integrations[-1].readback()["installed_hooks"] == {}
        assert get_active_integration("megatron") is None

        # Retry succeeds cleanly without raising "already RL-Kernel patched".
        monkeypatch.setattr(megatron_runtime, "set_active_integration", real_set_active)
        integration = megatron_runtime.install_megatron_integration(
            plan,
            attention_classes=(FakeAttention,),
            ffn_classes=(FakeFFN,),
        )
        assert get_active_integration("megatron") is integration
        assert FakeAttention.forward is not orig_fake_attn_fwd
        assert FakeFFN.forward is not orig_fake_ffn_fwd
        assert fake.TransformerBlock.__init__ is not orig_block_init
        assert fake.SelfAttention.__init__ is not orig_attn_init
        assert fake.GPTModel.__init__ is not orig_gpt_init
        assert fake.TransformerLayer.forward is not orig_layer_fwd
        hooks = integration.readback()["installed_hooks"]
        assert hooks["attention"] == (
            "TransformerBlock.ascend_block_norm,"
            f"{FakeAttention.__module__}.{FakeAttention.__name__}.forward"
        )
        assert hooks["ffn"] == f"{FakeFFN.__module__}.{FakeFFN.__name__}.forward"
        assert hooks["logp"] == (
            "megatron.core.models.gpt.gpt_model.GPTModel.output_layer,"
            "megatron.core.tensor_parallel.vocab_parallel_cross_entropy"
        )
    finally:
        clear_active_integration("megatron")


def test_non_npu_mutating_patchers_return_idempotent_restore_callbacks(monkeypatch):
    import sys
    from types import ModuleType

    # _patch_strict_te_rms_norm
    class FakeRMSNorm:
        def forward(self, x):
            return x

    orig_rms_fwd = FakeRMSNorm.forward
    restore_rms = megatron_runtime._patch_strict_te_rms_norm(FakeRMSNorm)
    assert FakeRMSNorm.forward is not orig_rms_fwd
    assert hasattr(FakeRMSNorm, megatron_runtime._STRICT_TE_RMS_NORM_PATCH_MARKER)
    restore_rms()
    restore_rms()
    assert FakeRMSNorm.forward is orig_rms_fwd
    assert not hasattr(FakeRMSNorm, megatron_runtime._STRICT_TE_RMS_NORM_PATCH_MARKER)

    # _patch_strict_logp_output_layer
    class FakeLCE:
        def forward(self, x):
            return x

    orig_lce_fwd = FakeLCE.forward
    restore_lce = megatron_runtime._patch_strict_logp_output_layer(FakeLCE)
    assert FakeLCE.forward is not orig_lce_fwd
    assert hasattr(FakeLCE, megatron_runtime._STRICT_LOGP_OUTPUT_PATCH_MARKER)
    assert hasattr(FakeLCE, megatron_runtime._STRICT_LOGP_REUSABLE_MARKER)
    restore_lce()
    restore_lce()
    assert FakeLCE.forward is orig_lce_fwd
    assert not hasattr(FakeLCE, megatron_runtime._STRICT_LOGP_OUTPUT_PATCH_MARKER)
    assert not hasattr(FakeLCE, megatron_runtime._STRICT_LOGP_REUSABLE_MARKER)

    # _patch_strict_rocm_rope
    fake = _install_full_fake_megatron_for_rollback(monkeypatch)
    orig_rope = fake.attention_module.apply_rotary_pos_emb
    fake_rocm_rope_mod = ModuleType("rl_engine.backends.rocm.rope.rope")
    fake_rocm_rope_mod.RocmDeterministicRoPEOp = lambda: SimpleNamespace()
    monkeypatch.setitem(sys.modules, "rl_engine.backends.rocm.rope.rope", fake_rocm_rope_mod)
    monkeypatch.setattr(torch.version, "hip", "6.3.0")
    restore_rope = megatron_runtime._patch_strict_rocm_rope()
    assert fake.attention_module.apply_rotary_pos_emb is not orig_rope
    assert hasattr(fake.attention_module, megatron_runtime._STRICT_ROCM_ROPE_PATCH_MARKER)
    restore_rope()
    restore_rope()
    assert fake.attention_module.apply_rotary_pos_emb is orig_rope
    assert not hasattr(fake.attention_module, megatron_runtime._STRICT_ROCM_ROPE_PATCH_MARKER)


def test_record_installed_hook_deduplicates_whitespace_and_empty_entries():
    from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
    from rl_engine.runtime.plan import IntegrationPlan

    plan = IntegrationPlan.from_case_ids(attention="R/P")
    integration = MegatronIntegration(plan, rl_kernel_operators={})

    # Seed existing hook with inconsistent whitespace.
    integration.record_installed_hook("attention", "a, b")
    restore_first = megatron_runtime._record_installed_hook(integration, "attention", "b")
    assert integration.readback()["installed_hooks"]["attention"] == "a,b"

    # Rollback restores previous value idempotently.
    restore_first()
    restore_first()
    assert integration.readback()["installed_hooks"]["attention"] == "a, b"

    # Empty and whitespace-padded entries in both existing and incoming values.
    integration.record_installed_hook("attention", "a, , b")
    restore_second = megatron_runtime._record_installed_hook(
        integration, "attention", " b, c , , a "
    )
    assert integration.readback()["installed_hooks"]["attention"] == "a,b,c"

    restore_second()
    assert integration.readback()["installed_hooks"]["attention"] == "a, , b"


def test_record_installed_hook_rollback_persistence_error_does_not_mask_original_exception():
    from contextlib import ExitStack

    from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
    from rl_engine.runtime.plan import IntegrationPlan

    plan = IntegrationPlan.from_case_ids(attention="R/P")
    integration = MegatronIntegration(plan, rl_kernel_operators={})
    integration.record_installed_hook("attention", "prior.hook")

    persist_calls = 0

    def fail_persist():
        nonlocal persist_calls
        persist_calls += 1
        raise RuntimeError("rollback persistence failed")

    restore_cb = megatron_runtime._record_installed_hook(integration, "attention", "new.hook")
    assert integration.readback()["installed_hooks"]["attention"] == "prior.hook,new.hook"
    integration._persist_readback = fail_persist

    with pytest.raises(ValueError, match="original installation failure") as exc_info:
        with ExitStack() as undo:
            undo.callback(restore_cb)
            raise ValueError("original installation failure")

    assert isinstance(exc_info.value, ValueError)
    assert str(exc_info.value) == "original installation failure"
    assert integration.readback()["installed_hooks"]["attention"] == "prior.hook"
    assert persist_calls == 1

    # Calling restore a second time is an idempotent no-op and does not re-persist.
    restore_cb()
    assert integration.readback()["installed_hooks"]["attention"] == "prior.hook"
    assert persist_calls == 1


def test_megatron_install_rollback_persistence_error_preserves_original_exception(monkeypatch):
    import rl_engine.backends.ascend.gemm.det_gemm as det_gemm
    import rl_engine.backends.ascend.logprob.logp as logp_mod
    from rl_engine.integrations.common.state import clear_active_integration, get_active_integration
    from rl_engine.runtime.plan import IntegrationPlan

    fake = _install_full_fake_megatron_for_rollback(monkeypatch)
    monkeypatch.setenv("RL_KERNEL_LAYER_ALIGNMENT_DIAGNOSTICS", "1")
    monkeypatch.setattr(megatron_runtime, "_npu_available", lambda: True)
    monkeypatch.setattr(det_gemm, "DetGemmAscendOp", lambda: SimpleNamespace())
    monkeypatch.setattr(logp_mod, "FusedLogpAscendOp", lambda: SimpleNamespace())
    monkeypatch.setattr(
        megatron_runtime, "_strict_attention_projection_op", lambda: SimpleNamespace()
    )

    class FakeAttention:
        def forward(self, value):
            return value

    class FakeFFN:
        def forward(self, value):
            return value

    orig_layer_fwd = fake.TransformerLayer.forward
    orig_gpt_init = fake.GPTModel.__init__
    orig_col_fwd = fake.ColumnParallelLinear.forward
    orig_col_impl = fake.ColumnParallelLinear._forward_impl
    orig_row_impl = fake.RowParallelLinear._forward_impl
    orig_tp_ce = fake.tensor_parallel.vocab_parallel_cross_entropy
    orig_ce_ce = fake.cross_entropy.vocab_parallel_cross_entropy
    orig_attn_init = fake.SelfAttention.__init__
    orig_block_init = fake.TransformerBlock.__init__
    orig_fake_attn_fwd = FakeAttention.forward
    orig_fake_ffn_fwd = FakeFFN.forward

    created_integrations = []
    real_integration_cls = megatron_runtime.MegatronIntegration
    fail_on_persist = {"armed": False, "calls": 0}

    def capture_integration(*args, **kwargs):
        inst = real_integration_cls(*args, **kwargs)
        orig_persist = inst._persist_readback

        def flaky_persist():
            if fail_on_persist["armed"]:
                fail_on_persist["calls"] += 1
                raise RuntimeError("rollback persistence failed")
            return orig_persist()

        inst._persist_readback = flaky_persist
        created_integrations.append(inst)
        return inst

    monkeypatch.setattr(megatron_runtime, "MegatronIntegration", capture_integration)

    real_set_active = megatron_runtime.set_active_integration

    def arm_and_fail_publish(*args, **kwargs):
        del args, kwargs
        fail_on_persist["armed"] = True
        raise ValueError("original installation failure")

    monkeypatch.setattr(megatron_runtime, "set_active_integration", arm_and_fail_publish)

    plan = IntegrationPlan.from_case_ids(attention="R/P", ffn="R/P", logp="R/P")
    clear_active_integration("megatron")
    try:
        with pytest.raises(ValueError, match="original installation failure") as exc_info:
            megatron_runtime.install_megatron_integration(
                plan,
                attention_classes=(FakeAttention,),
                ffn_classes=(FakeFFN,),
            )

        assert isinstance(exc_info.value, ValueError)
        assert fail_on_persist["calls"] > 0
        assert created_integrations[-1].readback()["installed_hooks"] == {}
        assert get_active_integration("megatron") is None
        assert fake.TransformerLayer.forward is orig_layer_fwd
        assert not hasattr(
            fake.TransformerLayer, megatron_runtime._STRICT_LAYER_DIAGNOSTIC_PATCH_MARKER
        )
        assert fake.GPTModel.__init__ is orig_gpt_init
        assert not hasattr(fake.GPTModel, megatron_runtime._NPU_LOGP_PATCH_MARKER)
        assert fake.ColumnParallelLinear.forward is orig_col_fwd
        assert fake.ColumnParallelLinear._forward_impl is orig_col_impl
        assert fake.RowParallelLinear._forward_impl is orig_row_impl
        assert fake.tensor_parallel.vocab_parallel_cross_entropy is orig_tp_ce
        assert fake.cross_entropy.vocab_parallel_cross_entropy is orig_ce_ce
        assert fake.SelfAttention.__init__ is orig_attn_init
        assert not hasattr(fake.SelfAttention, megatron_runtime._STRICT_ATTENTION_PATCH_MARKER)
        assert fake.TransformerBlock.__init__ is orig_block_init
        assert FakeAttention.forward is orig_fake_attn_fwd
        assert not hasattr(FakeAttention, megatron_runtime._PATCH_MARKER)
        assert FakeFFN.forward is orig_fake_ffn_fwd
        assert not hasattr(FakeFFN, megatron_runtime._PATCH_MARKER)

        # Clean retry succeeds once failures are cleared.
        fail_on_persist["armed"] = False
        monkeypatch.setattr(megatron_runtime, "set_active_integration", real_set_active)
        integration = megatron_runtime.install_megatron_integration(
            plan,
            attention_classes=(FakeAttention,),
            ffn_classes=(FakeFFN,),
        )
        assert get_active_integration("megatron") is integration
    finally:
        clear_active_integration("megatron")
