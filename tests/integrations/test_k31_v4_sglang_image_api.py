# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""ARITH v4 rollout seams against the real SGLang of the run image (skipped without it).

The CPU seam tests use fakes; this file pins the SGLang API the seams read to the image's
classes: ``ForwardBatch`` (no ``req_to_token_pool``: the request table comes from the forward
context's attention backend), ``LoRABatchInfo`` / ``MoELoRABatchInfo`` fields,
``forward_with_base``'s signature, ``FusedMoEWithLoRA.forward`` routing to the strict MoE,
and the raw-MXFP4 keep through the real ``Mxfp4MoEMethod`` load path (K3's routed experts).
"""

from __future__ import annotations

import dataclasses
import inspect
import types

import pytest
import torch

fbi = pytest.importorskip("sglang.srt.model_executor.forward_batch_info")
fc = pytest.importorskip("sglang.srt.model_executor.forward_context")

from rl_engine.integrations.engines.rollout.sglang.kimi_k31_strict import full_seams  # noqa: E402


def _real_batch(mode, lens, slots):
    fb = fbi.ForwardBatch.__new__(fbi.ForwardBatch)
    fb.forward_mode = mode
    fb.extend_seq_lens_cpu = lens
    fb.req_pool_indices = torch.tensor(slots)
    return fb


def test_forward_batch_fields_the_mla_seam_reads():
    fields = {f.name for f in dataclasses.fields(fbi.ForwardBatch)}
    for name in ("forward_mode", "extend_seq_lens_cpu", "req_pool_indices"):
        assert name in fields, name
    assert hasattr(fc, "get_req_to_token_pool") and hasattr(fc, "has_forward_context")


def test_req_to_token_from_forward_context_with_real_forward_batch():
    table = torch.arange(12, dtype=torch.int32).view(3, 4)
    backend = types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_to_token=table))
    fb = _real_batch(fbi.ForwardMode.EXTEND, [3, 2], [2, 0])
    assert not hasattr(fb, "req_to_token_pool")  # the 13L v4 crash: read from the batch
    with fc.forward_context(fc.ForwardContext(attn_backend=backend)):
        assert full_seams._req_to_token(fb) is table
    assert full_seams._token_requests(fb, 5) == [(0, 0, 3), (1, 3, 2)]
    dec = _real_batch(fbi.ForwardMode.DECODE, None, [1, 2])
    assert full_seams._token_requests(dec, 2) == [(0, 0, 1), (1, 1, 1)]


def test_lora_batch_info_fields():
    utils = pytest.importorskip("sglang.srt.lora.utils")
    fields = {f.name for f in dataclasses.fields(utils.LoRABatchInfo)}
    for name in ("num_segments", "seg_indptr", "weight_indices", "lora_ranks", "scalings",
                 "permutation", "moe_lora_info"):  # fmt: skip
        assert name in fields, name
    assert "token_lora_mapping" in {f.name for f in dataclasses.fields(utils.MoELoRABatchInfo)}


def test_forward_with_base_signature():
    base = pytest.importorskip("sglang.srt.lora.backend.base_backend")
    params = list(inspect.signature(base.BaseLoRABackend.forward_with_base).parameters)
    assert params[:8] == ["self", "layer", "x", "base_fn", "lora_a", "lora_b",
                          "output_offset", "offsets"]  # fmt: skip
    for kw in ("all_reduce", "kind", "pruned_batch_info"):
        assert kw in params, kw


def test_fused_moe_lora_wrapper_routes_to_strict_experts(monkeypatch):
    layers = pytest.importorskip("sglang.srt.lora.layers")
    cls = layers.FusedMoEWithLoRA
    native = cls.forward
    monkeypatch.setattr(cls, "forward", native)  # restore the class after the test
    full_seams._install_moe_lora_wrapper()
    seen = {}

    def fake_strict(moe, experts, native_fwd):
        def fwd(hidden_states, topk_output, **kwargs):
            seen.update(moe=moe, experts=experts)
            return "strict"

        return fwd

    monkeypatch.setattr(full_seams, "_moe_experts_forward", fake_strict)
    monkeypatch.setattr(full_seams, "_on", lambda seam: True)
    wrapper = cls.__new__(cls)
    torch.nn.Module.__init__(wrapper)
    owner = object()
    wrapper.base_layer = types.SimpleNamespace(_rlk_moe_owner=owner)
    assert wrapper.forward(torch.zeros(1), None) == "strict"
    assert seen == {"moe": owner, "experts": wrapper}


def test_real_mxfp4_moe_method_load_keeps_the_raw_bytes(monkeypatch):
    """K3 builds ``Mxfp4Config`` for its routed experts, so ``Mxfp4MoEMethod`` (not the
    compressed-tensors scheme) loads them: its real ``create_weights`` and
    ``process_weights_after_loading`` (Marlin repack on the GPU) must leave the checkpoint
    bytes where the strict MoE reads them."""
    if not torch.cuda.is_available():
        pytest.skip("the Marlin repack needs a GPU")
    mx = pytest.importorskip("sglang.srt.layers.quantization.mxfp4")
    mfp4 = pytest.importorskip("sglang.srt.layers.quantization.marlin_utils_fp4")
    native = mfp4.prepare_moe_mxfp4_layer_for_marlin
    monkeypatch.setattr(mfp4, "prepare_moe_mxfp4_layer_for_marlin", native)  # restored after
    monkeypatch.setattr(full_seams, "_on", lambda seam: seam == "moe")
    full_seams._install_mxfp4_raw_keep()
    # the a2a flag registry is unset outside a server; plain all-gather MoE, as in the run
    no_a2a = types.SimpleNamespace(is_mori=lambda: False, is_megamoe=lambda: False)
    monkeypatch.setattr(mx, "get_moe_a2a_backend", lambda: no_a2a)

    e, h, inter = 2, 256, 128  # no Marlin padding, like K3.1 at TP8 (latent 3584, I 384)
    cfg = types.SimpleNamespace(
        activation="situ", is_gated=True, apply_router_weight_on_input=False,
        gemm1_alpha=4.0, gate_up_interleaved=False,
    )  # fmt: skip
    method = mx.Mxfp4MoEMethod.__new__(mx.Mxfp4MoEMethod)  # __init__ reads server flags
    method.__dict__.update(
        prefix="experts", use_marlin=True, use_mega_moe=False, use_deep_gemm=False,
        use_flashinfer=False, use_triton_kernels=False, with_bias=False, _fi_kernel=None,
        _use_sm90_humming=False, topk_indices_dtype=None, moe_runner_config=cfg,
    )  # fmt: skip
    layer = torch.nn.Module()
    layer.hidden_size, layer.intermediate_size_per_partition = h, inter
    layer.num_local_experts, layer.moe_runner_config = e, cfg
    with torch.device("cuda"):
        method.create_weights(layer, e, h, inter, torch.bfloat16)
    g = torch.Generator(device="cuda").manual_seed(0)
    for name in ("w13_weight", "w2_weight"):
        p = getattr(layer, name)
        p.data.copy_(torch.randint(0, 256, p.shape, generator=g, device="cuda", dtype=torch.uint8))
    for name in ("w13_weight_scale", "w2_weight_scale"):
        p = getattr(layer, name)
        p.data.copy_(
            torch.randint(120, 131, p.shape, generator=g, device="cuda", dtype=torch.uint8)
        )
    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    want = [getattr(layer, n).data.clone() for n in names]

    method.process_weights_after_loading(layer)

    assert getattr(layer, "_mxfp4_backend", None) == "marlin"  # the real repack ran
    raw = full_seams._raw_bytes(layer)  # fingerprint checked too
    assert [tuple(r.shape) for r in raw] == [tuple(w.shape) for w in want]
    assert all(torch.equal(r, w) for r, w in zip(raw, want))
    live = {t.data_ptr() for t in layer.parameters()}
    assert not any(r.data_ptr() in live for r in raw)


def test_attributes_the_layout_paths_read():
    """The rank layout comes from these attributes; fakes hid a missing one."""
    linear = pytest.importorskip("sglang.srt.layers.linear")
    src = inspect.getsource(linear.RowParallelLinear.__init__)
    assert "self.tp_group = " in src and "self.tp_size" not in src
    moe = pytest.importorskip("sglang.srt.layers.moe.fused_moe_triton.layer")
    src = inspect.getsource(moe.FusedMoE.__init__)
    for name in ("num_experts", "moe_ep_size", "moe_ep_rank", "moe_tp_size"):
        assert f"self.{name} = " in src, name


def test_graph_memory_saver_api_the_scratch_region_uses():
    """The scratch must be released with the graph memory of the full decode backend."""
    from sglang.srt.constants import GPU_MEMORY_ALL_TYPES, GPU_MEMORY_TYPE_CUDA_GRAPH
    from sglang.srt.model_executor.runner_backend import full_cuda_graph_backend as full
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

    source = inspect.getsource(full.FullCudaGraphBackend)
    assert "self._memory_saver_adapter" in source and "tag=GPU_MEMORY_TYPE_CUDA_GRAPH" in source
    assert GPU_MEMORY_TYPE_CUDA_GRAPH in GPU_MEMORY_ALL_TYPES
    assert "enable_cpu_backup" in inspect.signature(TorchMemorySaverAdapter.region).parameters
