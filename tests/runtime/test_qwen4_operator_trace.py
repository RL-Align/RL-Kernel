# SPDX-License-Identifier: Apache-2.0
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from setuptools import find_packages

from rl_engine.runtime.provenance.qwen4_trace import (
    OperatorTrace,
    OperatorTraceRecord,
    RuntimeProvenance,
    Topology,
    assert_strict_provenance,
    compare_traces,
    hash_tensor,
    resolve_kernel_id,
)

DIGEST = "0" * 64
HEADER = RuntimeProvenance(
    "revision",
    DIGEST,
    "cuda",
    "cuda",
    "schedule",
    "float32",
    "per16/rne",
    "float32",
    "bfloat16",
    "device",
    "bfloat16",
    "fixed",
    Topology(1, 2, 1, 1, 1),
    False,
)


def row(layer, kind, sublayer, **states):
    return OperatorTraceRecord(
        layer,
        kind,
        sublayer,
        None,
        "output",
        "cuda",
        "cuda",
        "kernel",
        False,
        "float32",
        "schedule",
        "fixed",
        DIGEST,
        DIGEST,
        **states,
    )


def backbone(count):
    rows = [
        row(0, "embedding", "token_embedding"),
        replace(row(0, "embedding", "hc_expand"), hc_stream=0),
    ]
    for layer in range(count):
        kind = "qsa" if layer % 4 == 3 else "gdn"
        rows.append(row(layer, kind, "hc_combine"))
        if layer == 2:
            rows.append(row(layer, "ple", "ple_conv", ple_conv_state_hash=DIGEST))
        if kind == "qsa":
            rows.extend(
                [
                    row(layer, kind, "qsa_block_select", qsa_selected_block_hash=DIGEST),
                    row(layer, kind, "qsa_kv_fp4", kv_fp4_scale_hash=DIGEST),
                    row(layer, kind, "qsa_out_proj"),
                ]
            )
        else:
            rows.extend(
                [
                    row(layer, kind, "gdn_scan", gdn_state_hash=DIGEST),
                    row(layer, kind, "gdn_out_norm"),
                    row(layer, kind, "gdn_out_proj"),
                ]
            )
        rows.extend(
            [
                row(layer, kind, "moe_router", route_replay_hash=DIGEST),
                row(layer, kind, "moe_shared_expert"),
            ]
        )
    rows.extend(
        [
            replace(row(count - 1, "output", "hc_reduce"), hc_stream=0),
            row(count - 1, "output", "final_rms_norm"),
            row(count - 1, "output", "lm_head"),
            row(count - 1, "output", "selected_token_logprob"),
        ]
    )
    return OperatorTrace(HEADER, tuple(rows))


@pytest.mark.parametrize("count", [4, 40])
def test_ordered_backbone(count):
    trace = backbone(count)
    assert sum(r.sublayer == "gdn_scan" for r in trace.records) == count * 3 // 4
    assert sum(r.sublayer == "qsa_block_select" for r in trace.records) == count // 4
    assert_strict_provenance(trace)
    assert compare_traces(trace, OperatorTrace.from_json(trace.to_json())).aligned


@pytest.mark.parametrize(
    ("layer", "kind", "sublayer"),
    [
        (0, "qsa", "qsa_qkv"),
        (3, "gdn", "gdn_scan"),
        (1, "ple", "ple_proj"),
        (True, "gdn", "hc_norm"),
        (40, "gdn", "hc_norm"),
        (-1, "qsa", "hc_norm"),
        (1, "mtp", "mtp_proj"),
        (27, "vit", "vit_norm"),
        (1, "embedding", "token_embedding"),
        (2, "output", "lm_head"),
        (3, "qsa", "lm_head"),
        (0, "gdn", "unknown"),
    ],
)
def test_invalid_layers(layer, kind, sublayer):
    with pytest.raises(ValueError):
        row(layer, kind, sublayer)


@pytest.mark.parametrize(
    ("layer", "kind", "sublayer"),
    [
        (0, "mtp", "mtp_attention"),
        (26, "vit", "vit_mlp"),
        (39, "qsa", "lm_head"),
    ],
)
def test_stack_boundaries(layer, kind, sublayer):
    assert row(layer, kind, sublayer).layer_id == layer


@pytest.mark.parametrize("stream", [True, -1, 4])
def test_invalid_stream(stream):
    with pytest.raises(ValueError, match="hc_stream"):
        replace(row(0, "gdn", "hc_norm"), hc_stream=stream)


def test_stream_only_on_hc():
    assert replace(row(0, "gdn", "hc_norm"), hc_stream=3).hc_stream == 3
    with pytest.raises(ValueError, match="hc_stream"):
        replace(row(0, "gdn", "gdn_proj"), hc_stream=0)


@pytest.mark.parametrize(
    ("layer", "kind", "sub", "changes", "field"),
    [
        (0, "gdn", "gdn_conv", {"qsa_selected_block_hash": DIGEST}, "qsa_selected_block_hash"),
        (3, "qsa", "qsa_qkv", {"gdn_state_hash": DIGEST}, "gdn_state_hash"),
        (3, "qsa", "qsa_indexer", {"ple_conv_state_hash": DIGEST}, "ple_conv_state_hash"),
        (2, "ple", "ple_conv", {}, "ple_conv_state_hash"),
        (0, "gdn", "gdn_scan", {}, "gdn_state_hash"),
        (3, "qsa", "qsa_block_select", {}, "qsa_selected_block_hash"),
        (3, "qsa", "qsa_kv_fp4", {}, "kv_fp4_scale_hash"),
        (0, "gdn", "moe_router", {"route_replay_hash": "bad"}, "route_replay_hash"),
    ],
)
def test_state_contract(layer, kind, sub, changes, field):
    with pytest.raises(ValueError, match=field):
        row(layer, kind, sub, **changes)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.int64, torch.uint8])
def test_hash_logical_values(dtype):
    view = torch.arange(12).to(dtype).reshape(3, 4)[:, ::2]
    singleton = torch.arange(4).to(dtype)[1:2:2]
    empty_slice = torch.arange(4).to(dtype)[0:0:2]
    assert hash_tensor(singleton) == hash_tensor(torch.tensor([1], dtype=dtype))
    assert hash_tensor(empty_slice) == hash_tensor(torch.empty(0, dtype=dtype))
    assert hash_tensor(empty_slice) != hash_tensor(torch.empty((0, 2), dtype=dtype))
    assert not view.is_contiguous()
    assert hash_tensor(view) == hash_tensor(view.contiguous())
    assert hash_tensor(view) != hash_tensor(view.flatten())


def test_scalar_bits_and_grad():
    x = torch.tensor(-0.0, requires_grad=True)
    assert hash_tensor(x) != hash_tensor(torch.tensor(+0.0))
    assert hash_tensor(x) != hash_tensor(x.detach().view(torch.int32))
    assert x.requires_grad and x.is_leaf and x.grad is None and x.device.type == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA/ROCm device required")
def test_gpu_matches_cpu():
    x = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)
    assert hash_tensor(x.cuda().T) == hash_tensor(x.T)


@pytest.mark.parametrize("axis", ["fsdp", "ep", "sp", "ple_parallel", "tp"])
@pytest.mark.parametrize("bad", [False, 0, -1])
def test_topology(axis, bad):
    with pytest.raises(ValueError, match=axis):
        replace(HEADER.topology, **{axis: bad})


def test_strict_gate_reports_each_violation():
    record = replace(row(0, "gdn", "hc_norm"), actual_backend="cpu", fallback_used=True)
    trace = OperatorTrace(replace(HEADER, fallback_state=True, actual_backend="cpu"), (record,))
    with pytest.raises(ValueError) as exc:
        assert_strict_provenance(trace)
    for message in (
        "header.fallback_state",
        "header backend",
        "record[0].fallback_used",
        "record[0] backend",
    ):
        assert message in str(exc.value)


@pytest.mark.parametrize(
    ("stage", "field"),
    [
        ("gdn_scan", "tensor_hash"),
        ("moe_router", "route_replay_hash"),
        ("qsa_block_select", "qsa_selected_block_hash"),
    ],
)
def test_first_drift(stage, field):
    trace = backbone(40)
    rows = list(trace.records)
    index = next(i for i, r in enumerate(rows) if r.layer_id >= 2 and r.sublayer == stage)
    x = torch.tensor(1.0)
    rows[index] = replace(rows[index], **{field: hash_tensor(x)})
    train = replace(trace, records=tuple(rows))
    rows[index] = replace(rows[index], **{field: hash_tensor(torch.nextafter(x, x + 1))})
    rows[-1] = replace(rows[-1], weight_hash="a" * 64)
    drift = compare_traces(train, replace(trace, records=tuple(rows)))
    assert not drift.aligned and drift.index == index
    assert drift.train_key == drift.rollout_key == rows[index].key
    assert drift.differences == (field,)


def test_order_length_and_header_drift():
    trace = backbone(4)
    shifted = replace(trace, records=trace.records[1:])
    drift = compare_traces(trace, shifted)
    assert drift.index == 0 and drift.train_key != drift.rollout_key
    short = replace(trace, records=trace.records[:-1])
    assert compare_traces(trace, short).rollout_key is None
    changed = replace(trace, header=replace(HEADER, gdn_state_dtype="bfloat16"))
    assert compare_traces(trace, changed).differences == ("header.gdn_state_dtype",)


def test_envelope_tampering():
    trace = backbone(4)
    envelope = json.loads(trace.to_json())
    envelope["payload"]["records"][0]["layer_id"] = 1
    with pytest.raises(ValueError, match="SHA256"):
        OperatorTrace.from_json(json.dumps(envelope))
    with pytest.raises(ValueError, match="SHA256"):
        OperatorTrace.from_json(trace.to_json(), expected_sha256="f" * 64)


def test_package_discovery():
    root = Path(__file__).resolve().parents[2]
    assert "rl_engine.runtime.provenance" in find_packages(where=str(root), include=["rl_engine*"])


def test_resolve_kernel_id_uses_provenance_identity():
    from rl_engine.reference.gemm.det_gemm import NativeGemmOp

    assert (
        resolve_kernel_id(NativeGemmOp())
        == "rl_engine.kernels.ops.pytorch.matmul.det_gemm.NativeGemmOp"
    )
    assert resolve_kernel_id("custom.kernel.v1") == "custom.kernel.v1"
    for bad in ("", "   ", None, 1, NativeGemmOp):
        with pytest.raises(ValueError, match="kernel_id"):
            resolve_kernel_id(bad)
