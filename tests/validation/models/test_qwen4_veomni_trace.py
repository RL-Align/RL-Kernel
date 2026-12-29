# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Exercise the eager module interfaces without installing VeOmni or QW4-02."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.contracts.operators.qsa_block_select import QSABlockSelectContract
from rl_engine.ops.attention.qsa_block_select import expand_qsa_selected_tokens, qsa_select_blocks
from rl_engine.reference.linear_attn import gated_delta_rule_sequence
from rl_engine.reference.quant.nvfp4_kv_quant import nvfp4_kv_dequantize, nvfp4_kv_quantize
from rl_engine.validation.models.qwen4_veomni_trace import (
    _veomni_blocks,
    capture_repeatable_forward,
    trace_veomni_forward,
)
from rl_engine.validation.models.qwen4_ws1_forward_chain import compare_forward_chains


class HC(nn.Module):
    def forward(self, residual):
        return residual.unflatten(-1, (4, 2)).mean(-2), residual, None


class GDN(nn.Module):
    """One request, one FP32 state slot, and a two-channel value head."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(2, 8, bias=False)

    def forward(self, x):
        qkv, a, b = self.proj(x[0]).split((6, 1, 1), dim=-1)
        y, bank = gated_delta_rule_sequence(
            qkv,
            a,
            b,
            torch.zeros(1),
            torch.zeros(1),
            torch.zeros(1, 1, 2, 2),
            torch.tensor([0]),
            torch.tensor([0, len(qkv)]),
            contract=GDNContract(1, 1, 2, 2, scale=2**-0.5),
        )
        self.state = bank[0]
        return y.transpose(0, 1)


class QSA(nn.Module):
    """A reduced budget forces a choice between two complete blocks at 11 tokens."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(2, 48, bias=False)
        self.out = nn.Linear(16, 2, bias=False)

    def forward(self, x):
        q, k, v = self.qkv(x[0]).chunk(3, dim=-1)
        packed, scales = nvfp4_kv_quantize(torch.stack((k, v)))
        self.scale_bytes = scales.view(torch.uint8)
        k, v = nvfp4_kv_dequantize(packed, scales, out_dtype=x.dtype)

        # Mean keys stand in for a learned indexer. The actual selected
        # blocks and partial tail determine which tokens attention reads.
        contract = QSABlockSelectContract(block_topk=1, compress_ratio=4)
        pos = torch.arange(len(q))
        ratio = contract.compress_ratio
        keys = k[: len(k) // ratio * ratio].reshape(-1, ratio, k.size(-1)).mean(1)
        scores = q.float() @ keys.float().T
        self.blocks = qsa_select_blocks(scores, pos, contract=contract, impl="golden")
        tokens = expand_qsa_selected_tokens(self.blocks, pos, contract=contract)
        mask = (tokens[..., None] == pos).any(dim=1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y).unsqueeze(0), None


def provider_state(module, stage, digest):
    if stage == "gdn_out_proj":
        return {"gdn_state_hash": digest(module.state)}
    if stage == "qsa_out_proj":
        return {
            "kv_fp4_scale_hash": digest(module.scale_bytes),
            "qsa_selected_block_hash": digest(module.blocks),
        }
    return {}


class Text(nn.Module):
    """Minimal VeOmni shape and call order, with an actual dilated convolution."""

    def __init__(self, depth=4):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=2,
            hc_count=4,
            vocab_size=8,
            num_hidden_layers=depth,
            layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (depth // 4),
        )
        self.embed_tokens = nn.Embedding(8, 2)
        self.layers = nn.ModuleList()
        for i in range(depth):
            layer = nn.Module()
            layer.ple = None
            if i == 1:
                layer.ple = nn.Module()
                layer.ple.conv1d = nn.Conv1d(8, 8, 4, groups=8, dilation=3, bias=False)
            layer.attn_hyper_connection = HC()
            layer.mlp_hyper_connection = HC()
            if i % 4 < 3:
                layer.linear_attn = GDN()
            else:
                layer.self_attn = QSA()
            layer.mlp = nn.Identity()
            self.layers.append(layer)

    def forward(self, input_ids, use_cache):
        assert not use_cache
        x = self.embed_tokens(input_ids).repeat(1, 1, 4)
        for i, layer in enumerate(self.layers):
            if layer.ple is not None:
                padded = F.pad(x.transpose(1, 2), (9, 0))
                x = x + layer.ple.conv1d(padded).transpose(1, 2)
                self.history = padded[0, :, -9:].clone()
                self.residual = x[0].unflatten(-1, (4, 2)).clone()
            y = layer.attn_hyper_connection(x)[0]
            y = layer.linear_attn(y) if i % 4 < 3 else layer.self_attn(y)[0]
            x = x + y.repeat(1, 1, 4) * 0.125
            x = x + layer.mlp(layer.mlp_hyper_connection(x)[0]).repeat(1, 1, 4) * 0.125
        return SimpleNamespace(last_hidden_state=x.unflatten(-1, (4, 2)).mean(-2))


def snapshot(**fields):
    return SimpleNamespace(
        key=(fields["layer_id"], fields["layer_type"], fields["sublayer"]), **fields
    )


@pytest.fixture
def case(request):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(923)
        text = Text(getattr(request, "param", 4)).bfloat16().eval()
        head = nn.Linear(2, 8, bias=False).bfloat16().eval()
    api = SimpleNamespace(
        hash_tensor=lambda x: x.detach().clone(),
        OperatorTraceRecord=snapshot,
        OperatorTrace=lambda header, records: records,
        assert_strict_provenance=lambda trace: None,
    )
    header = SimpleNamespace(
        fallback_state=False,
        actual_backend="cpu",
        requested_backend="cpu",
        topology=SimpleNamespace(tp=1, sp=1, ep=1, fsdp=1, ple_parallel=1),
    )
    return dict(
        api=api,
        text_model=text,
        lm_head=head,
        token_ids=torch.tensor([2, 3, 5, 1, 7, 0, 2, 6, 3, 5, 4]),
        header=header,
        metadata=lambda module, i, stage: provider_state(module, stage, api.hash_tensor),
    )


@pytest.mark.parametrize("tokens", [3, 11])
def test_residual_history_and_next_token_alignment(case, tokens):
    case["token_ids"] = case["token_ids"][:tokens]
    text, ids = case["text_model"], case["token_ids"]
    rows, selected = trace_veomni_forward(**case)
    assert len(rows) == 21
    assert rows[0].tensor_role == "input_ids"
    assert torch.equal(rows[0].tensor_hash, ids)
    assert rows[6].key == (2, "ple", "ple_conv")
    assert torch.equal(rows[6].tensor_hash, text.residual)
    assert torch.equal(rows[6].ple_conv_state_hash, text.history)
    assert rows[-1].sublayer == "selected_token_logprob"
    logits = case["lm_head"](text(input_ids=ids[None], use_cache=False).last_hidden_state)
    expected = logits.float().log_softmax(-1)[0, torch.arange(len(ids) - 1), ids[1:]]
    assert torch.equal(selected.view(torch.int32), expected.view(torch.int32))
    assert not selected.requires_grad


def test_reduced_provider_state_matches_the_producing_layer(case):
    rows, _ = trace_veomni_forward(**case)
    layers = case["text_model"].layers
    gdn_rows = [r for r in rows if r.sublayer == "gdn_out_proj"]
    assert [r.layer_id for r in gdn_rows] == [0, 1, 2]
    for row in gdn_rows:
        assert row.gdn_state_hash.dtype == torch.float32
        assert torch.equal(row.gdn_state_hash, layers[row.layer_id].linear_attn.state)
    qsa = layers[3].self_attn
    row = next(r for r in rows if r.sublayer == "qsa_out_proj")
    assert torch.equal(row.kv_fp4_scale_hash, qsa.scale_bytes)
    assert torch.equal(row.qsa_selected_block_hash, qsa.blocks)
    assert qsa.blocks[-1].item() in (0, 1)
    assert qsa.scale_bytes.shape == (2, 11, 1)


def test_exception_removes_temporary_hooks_only(case):
    text = case["text_model"]
    calls = []
    original = text.embed_tokens.register_forward_hook(lambda *args: calls.append(1))

    def fail(module, i, stage):
        if stage == "qsa_out_proj":
            raise RuntimeError("provider interrupted")
        return {}

    with pytest.raises(RuntimeError, match="interrupted"):
        trace_veomni_forward(**{**case, "metadata": fail})
    trace_veomni_forward(**case)
    assert calls == [1, 1]
    original.remove()
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in text.modules())


@pytest.mark.parametrize("value", [torch.tensor([2]), torch.ones(1, 3), torch.zeros(3)])
def test_invalid_request(case, value):
    with pytest.raises(ValueError, match="int64"):
        trace_veomni_forward(**{**case, "token_ids": value})


def test_refuse_unsafe_profiles(case):
    case["header"].topology.tp = 2
    with pytest.raises(ValueError, match="unsharded"):
        trace_veomni_forward(**case)
    case["header"].topology.tp = 1
    case["header"].fallback_state = True
    with pytest.raises(ValueError, match="backend"):
        trace_veomni_forward(**case)


def test_refuse_disallowed_auto_backend_before_running_decoder(case):
    case["api"].AUTO_BACKEND_REQUESTS = {"auto"}
    case["api"].DISALLOWED_ACTUAL_BACKENDS = {"fallback"}
    case["header"].requested_backend = "auto"
    case["header"].actual_backend = "fallback"
    with pytest.raises(ValueError, match="backend"):
        trace_veomni_forward(**case)
    assert not hasattr(case["text_model"], "history")


def test_check_declared_depth_before_running_decoder(case):
    case["header"].num_layers = 40
    with pytest.raises(ValueError, match="num_layers"):
        trace_veomni_forward(**case)
    assert not hasattr(case["text_model"], "history")


def test_reject_changed_ple_dilation_and_placement(case):
    ple_layer = case["text_model"].layers[1]
    ple_layer.ple.conv1d.dilation = (1,)
    with pytest.raises(ValueError, match="dilation"):
        trace_veomni_forward(**case)
    ple_layer.ple = None
    with pytest.raises(ValueError, match="placement"):
        trace_veomni_forward(**case)


@pytest.fixture
def upstream_case(case):
    api = pytest.importorskip("rl_engine.runtime.provenance.qwen4_trace")
    depth = len(case["text_model"].layers)
    profile = {}
    if hasattr(api.RuntimeProvenance, "num_layers"):
        profile = dict(num_layers=depth, weight_version=7)
    weights = [
        p.detach().flatten() for name in ("text_model", "lm_head") for p in case[name].parameters()
    ]
    header = api.RuntimeProvenance(
        checkpoint_revision="fixture",
        weight_hash=api.hash_tensor(torch.cat(weights)),
        requested_backend="cpu",
        actual_backend="cpu",
        kernel_schedule_id="eager",
        accumulator_dtype="float32",
        quant_scale_rounding_id="per16-e4m3fn",
        gdn_state_dtype="float32",
        qsa_indexer_dtype="bfloat16",
        ple_placement="cpu",
        ple_dtype="bfloat16",
        split_policy="single",
        topology=api.Topology(1, 1, 1, 1, 1),
        fallback_state=False,
        **profile,
    )

    def metadata(module, index, stage):
        return dict(
            kernel_id=type(module).__name__,
            requested_backend="cpu",
            actual_backend="cpu",
            schedule_id="eager",
            split_policy="single",
            accumulation_dtype="float32",
            weight_hash=header.weight_hash,
            fallback_used=False,
            **provider_state(module, stage, api.hash_tensor),
        )

    case.update(api=api, header=header, metadata=metadata)
    original, _ = trace_veomni_forward(**case)
    return case, api.OperatorTrace.from_json(original.to_json())


@pytest.mark.parametrize("case", [4, 40], indirect=True)
def test_qw4_02_one_bit_after_implementation_change(upstream_case):
    case, reference = upstream_case
    depth = len(case["text_model"].layers)
    assert len(reference.records) == 4 * depth + 5

    def relabel(trace):
        # Change only deployment metadata on a copy of the CPU observations.
        header = replace(trace.header, topology=replace(trace.header.topology, tp=2))
        rows = tuple(
            replace(r, requested_backend="other", actual_backend="other", kernel_id="other")
            for r in trace.records
        )
        return replace(trace, header=header, records=rows)

    assert compare_forward_chains(reference, relabel(reference), depth=depth) is None

    def flip_one_bit(module, args, output):
        value, *rest = output
        changed = value.contiguous().clone()
        changed.view(torch.int16)[0, 1, 0].bitwise_xor_(1)
        return changed, *rest

    # Flip a bit only at the pre-MoE HC visit.
    hc = case["text_model"].layers[0].mlp_hyper_connection
    with hc.register_forward_hook(flip_one_bit):
        changed, _ = trace_veomni_forward(**case)
    first, second = reference.records[2], reference.records[4]
    if hasattr(first, "alignment_key"):
        assert first.alignment_key[:2] == second.alignment_key[:2]
        assert (first.tensor_role, second.tensor_role) == ("output", "hc_hidden")
        assert first.hc_stream is second.hc_stream is None
    else:
        assert first.key == second.key
    diff = compare_forward_chains(reference, relabel(changed), depth=depth)
    assert (diff.category, diff.index, diff.key) == ("tensor", 4, reference.records[4].key)


def test_qw4_02_policy_rejects_invalid_runs_before_drift(upstream_case):
    _, ref = upstream_case
    last = ref.records[-1]
    for bad in (
        replace(ref, header=replace(ref.header, fallback_state=True)),
        replace(ref, header=replace(ref.header, actual_backend="other")),
        replace(ref, records=(*ref.records[:-1], replace(last, fallback_used=True))),
        replace(ref, records=(*ref.records[:-1], replace(last, actual_backend="other"))),
    ):
        for left, right in ((bad, bad), (ref, bad), (bad, ref)):
            with pytest.raises(ValueError, match="fallback|backend"):
                compare_forward_chains(left, right, depth=4)


def test_qw4_02_qsa_state_is_compared_at_its_own_site(upstream_case):
    _, ref = upstream_case
    proj = ref.records[16]
    scale = replace(proj, sublayer="qsa_kv_fp4", qsa_selected_block_hash=None)
    select = replace(proj, sublayer="qsa_block_select", kv_fp4_scale_hash=None)

    def insert(selection):
        return replace(ref, records=(*ref.records[:16], scale, selection, *ref.records[16:]))

    changed = replace(select, qsa_selected_block_hash="d" * 64)
    diff = compare_forward_chains(insert(select), insert(changed), depth=4)
    assert (diff.category, diff.index, diff.key) == ("state", 17, select.key)


@pytest.mark.parametrize(
    "layer,buffer,field",
    [
        (0, "state", "gdn_state_hash"),
        (3, "blocks", "qsa_selected_block_hash"),
        (3, "scale_bytes", "kv_fp4_scale_hash"),
    ],
)
def test_qw4_02_state_drift_with_unchanged_activations(upstream_case, layer, buffer, field):
    case, ref = upstream_case
    block = case["text_model"].layers[layer]
    provider = block.linear_attn if layer == 0 else block.self_attn

    def corrupt_readback(module, args, output):
        # Corrupt the completed state before the observer sees it. The
        # operator has already computed this pass's output.
        value = getattr(module, buffer)
        if buffer == "blocks":
            value[-1, 0].bitwise_xor_(1)  # Both block IDs are valid for the last query.
        else:
            value.view(torch.uint8).view(-1)[0].bitwise_xor_(1)

    with provider.register_forward_hook(corrupt_readback):
        other, _ = trace_veomni_forward(**case)
    assert [r.tensor_hash for r in ref.records] == [r.tensor_hash for r in other.records]
    diff = compare_forward_chains(ref, other, depth=4)
    site = "gdn_out_proj" if layer == 0 else "qsa_out_proj"
    assert (diff.category, diff.field, diff.key[0], diff.key[2]) == ("state", field, layer, site)


def test_qw4_02_prompt_mismatch_survives_round_trip(upstream_case):
    case, ref = upstream_case
    ids = case["token_ids"].clone()
    ids[0] += 1
    other, _ = trace_veomni_forward(**{**case, "token_ids": ids})
    diff = compare_forward_chains(ref, other, depth=4)
    assert (diff.category, diff.index) == ("input", 0)


@pytest.fixture
def aligned_case(upstream_case):
    if not hasattr(upstream_case[1].records[0], "alignment_key"):
        pytest.skip("requires QW4-02 with canonical alignment keys")
    return upstream_case


def test_qw4_02_header_contract_and_annotations(aligned_case):
    case, ref = aligned_case
    header = replace(ref.header, requested_backend="auto", accumulator_dtype="bfloat16")
    other, _ = trace_veomni_forward(**{**case, "header": header})
    rows = tuple(replace(r, accumulation_dtype="bfloat16") for r in other.records)
    other = replace(other, records=rows)
    assert compare_forward_chains(ref, other, depth=4) is None
    other = replace(other, header=replace(header, weight_version=8))
    diff = compare_forward_chains(ref, other, depth=4)
    assert (diff.category, diff.field) == ("provenance", "weight_version")


@pytest.mark.parametrize(
    "field", ["gdn_state_hash", "qsa_selected_block_hash", "kv_fp4_scale_hash"]
)
def test_qw4_02_missing_provider_state_is_rejected(aligned_case, field):
    case, _ = aligned_case

    def incomplete(*args):
        values = case["metadata"](*args)
        values.pop(field, None)
        return values

    with pytest.raises(ValueError, match=field):
        trace_veomni_forward(**{**case, "metadata": incomplete})


def test_qw4_02_swapped_hc_roles_cannot_pass_together(aligned_case):
    _, ref = aligned_case
    rows = list(ref.records)
    rows[2], rows[4] = rows[4], rows[2]
    wrong = replace(ref, records=tuple(rows))
    diff = compare_forward_chains(wrong, wrong, depth=4)
    assert (diff.category, diff.index, diff.field) == ("interface", 2, "reference.hc_role")


def test_qw4_02_reject_mixed_requests_at_capture(aligned_case):
    case, _ = aligned_case

    def mixed(module, index, stage):
        values = case["metadata"](module, index, stage)
        if stage == "lm_head":
            values["request_id"] = "another"
        return values

    with pytest.raises(ValueError, match="capture.coordinates"):
        trace_veomni_forward(**{**case, "metadata": mixed})


@pytest.mark.parametrize("change", [{"request_id": "other"}, {"logical_position": 1}])
def test_qw4_02_matching_site_keys_require_matching_coordinates(aligned_case, change):
    _, ref = aligned_case
    other = replace(ref, records=tuple(replace(r, **change) for r in ref.records))
    diff = compare_forward_chains(ref, other, depth=4)
    assert (diff.category, diff.index, diff.field) == ("interface", 0, "coordinates")
    mixed = replace(ref, records=(*ref.records[:-1], other.records[-1]))
    diff = compare_forward_chains(mixed, mixed, depth=4)
    assert (diff.category, diff.index) == ("interface", len(ref.records) - 1)


@pytest.fixture
def short_selection():
    # Two complete blocks fit this prompt. Even the earliest queries have
    # two block slots, followed by a partial block and then unused capacity.
    rows = torch.full((1, 11, 2051), -1, dtype=torch.int32)
    rows[0, 3:7, :4] = torch.arange(4)
    rows[0, 7:, :8] = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3])
    for end in range(1, 12):
        start = end // 4 * 4
        rows[0, end - 1, 8 : 8 + end - start] = torch.arange(start, end)
    return rows


def test_veomni_selection_preserves_order_and_excludes_tail(short_selection):
    blocks = _veomni_blocks(short_selection, 11, QSABlockSelectContract(512, 4))
    assert blocks.shape == (11, 512) and blocks.dtype == torch.int32
    assert blocks[:, :2].tolist() == [[-1, -1]] * 3 + [[0, -1]] * 4 + [[1, 0]] * 4
    assert (blocks[:, 2:] == -1).all()
    # With a single slot only the higher-ranked block survives at the end.
    limited = short_selection[:, :, [0, 1, 2, 3, 8, 9, 10]]
    small = _veomni_blocks(limited, 11, QSABlockSelectContract(1, 4))
    assert torch.equal(small, blocks[:, :1])


@pytest.mark.parametrize(
    "row,col,value,reason",
    [
        (3, 0, 4, "non-causal"),
        (7, 4, 4, "duplicate"),
        (7, 2, 5, "malformed"),
        (0, 8, -1, "partial"),
        (8, 11, 8, "after QSA tail"),
    ],
)
def test_reject_malformed_veomni_selection(short_selection, row, col, value, reason):
    short_selection[0, row, col] = value
    with pytest.raises(ValueError, match=reason):
        _veomni_blocks(short_selection, 11, QSABlockSelectContract(512, 4))


@pytest.fixture
def hooked_case(case, short_selection):
    # Isolate the producer protocol without requiring the separate QW4-07 PR.
    attention = case["text_model"].layers[3].self_attn
    attention.indexer = nn.Identity()
    attention.indexer.block_topk = 512
    attention.indexer.compress_ratio = 4
    info = SimpleNamespace(
        backend="qw4_21_pytorch",
        stage="post_qk_norm_post_rope",
        kv_fp4_enabled=True,
        kv_recipe_id="e4m3-per16/test",
        k_shape=(1, 1, 11, 16),
        v_shape=(1, 1, 11, 16),
        kv_fp4_scale_hash="e" * 64,
    )
    quant = SimpleNamespace(call_count=7, last_provenance=info)
    attention.kv_fp4_fake_quant = quant
    case["header"].quant_scale_rounding_id = info.kv_recipe_id
    case["metadata"] = lambda *args: {}
    case["qsa_kv_backend"] = info.backend

    def select(module, args):
        module.indexer(short_selection)

    def update(module, args, output):
        quant.call_count += 1

    with attention.register_forward_pre_hook(select), attention.register_forward_hook(update) as h:
        yield case, attention, h


def test_capture_qw4_07_observes_this_pass_only(hooked_case):
    case, attention, update = hooked_case
    for digest in ("e" * 64, "f" * 64):
        attention.kv_fp4_fake_quant.last_provenance.kv_fp4_scale_hash = digest
        rows, _ = trace_veomni_forward(**case)
        row = next(r for r in rows if r.sublayer == "qsa_out_proj")
        assert row.kv_fp4_scale_hash == digest
        assert row.qsa_selected_block_hash[-1, :2].tolist() == [1, 0]
        assert not attention.indexer._forward_hooks
    update.remove()
    with pytest.raises(ValueError, match="fresh QSA"):
        trace_veomni_forward(**case)
    assert not attention.indexer._forward_hooks


@pytest.mark.parametrize(
    "field,value",
    [
        ("backend", "standalone_pytorch"),
        ("stage", "pre_rope"),
        ("kv_recipe_id", "another"),
        ("kv_fp4_enabled", False),
        ("kv_fp4_scale_hash", None),
        ("v_shape", (1, 1, 10, 16)),
    ],
)
def test_capture_qw4_07_rejects_invalid_provenance(hooked_case, field, value):
    case, attention, _ = hooked_case
    setattr(attention.kv_fp4_fake_quant.last_provenance, field, value)
    with pytest.raises(ValueError, match="QW4-07"):
        trace_veomni_forward(**case)
    assert not attention.indexer._forward_hooks


def test_capture_qw4_07_rejects_duplicate_state(hooked_case):
    case, _, _ = hooked_case
    case["metadata"] = lambda m, i, s: (
        {"kv_fp4_scale_hash": "0" * 64} if s == "qsa_out_proj" else {}
    )
    with pytest.raises(ValueError, match="duplicate provider state"):
        trace_veomni_forward(**case)


class ChunkHandle:
    op = "chunk_gated_delta_rule"
    variant = "standard"
    impl = "eager"

    def __init__(self):
        self.requests = []
        self.state = torch.arange(6, dtype=torch.float32).reshape(1, 1, 2, 3)

    def __call__(self, x, *, output_final_state):
        self.requests.append(output_final_state)
        return x, self.state if output_final_state else None


class ChunkLayer(nn.Module):
    num_v_heads, head_k_dim, head_v_dim = 1, 2, 3
    calls = 1

    def __init__(self, handle):
        super().__init__()
        self.veomni_chunk_gated_delta_rule = handle

    def forward(self, x):
        op = self.veomni_chunk_gated_delta_rule
        assert op.impl == "eager"
        for _ in range(self.calls):
            x, state = op(x, output_final_state=False)
            assert state is None
        return x


def install_chunk(case):
    handle = ChunkHandle()
    layers = case["text_model"].layers[:3]
    for layer in layers:
        layer.linear_attn = ChunkLayer(handle).eval()
    provider = case["metadata"]

    def metadata(module, i, stage):
        # Supply execution metadata only at GDN sites.
        return provider(module, i, "kernel" if stage == "gdn_out_proj" else stage)

    case["metadata"] = metadata
    return handle, [layer.linear_attn for layer in layers]


def test_eager_gdn_capture_is_local_and_v_major(case):
    case["header"].gdn_state_dtype = "float32"
    handle, layers = install_chunk(case)
    _, before = trace_veomni_forward(**case)
    rows, after = trace_veomni_forward(**case, capture_eager_gdn=True)
    assert torch.equal(before, after)
    assert handle.requests == [False] * 3 + [True] * 3
    assert all(m.veomni_chunk_gated_delta_rule is handle for m in layers)
    states = [r.gdn_state_hash for r in rows if r.sublayer == "gdn_out_proj"]
    assert len(states) == 3
    assert all(torch.equal(s, handle.state[0].transpose(-1, -2)) for s in states)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("dtype", "finite FP32"),
        ("shape", "finite FP32"),
        ("nan", "finite FP32"),
        ("missing", "missing eager"),
        ("repeat", "one uncached"),
        ("fused", "standard eager"),
        ("profile", "state profile"),
    ],
)
def test_eager_gdn_failure_restores_shared_handle(case, fault, reason):
    case["header"].gdn_state_dtype = "bfloat16" if fault == "profile" else "float32"
    handle, layers = install_chunk(case)
    if fault == "dtype":
        handle.state = handle.state.half()
    elif fault == "shape":
        handle.state = handle.state.transpose(-1, -2)
    elif fault == "nan":
        handle.state.fill_(float("nan"))
    elif fault == "fused":
        handle.impl = "fused"
    elif fault in ("missing", "repeat"):
        layers[1].calls = 0 if fault == "missing" else 2
    with pytest.raises(ValueError, match=reason):
        trace_veomni_forward(**case, capture_eager_gdn=True)
    assert all(m.veomni_chunk_gated_delta_rule is handle for m in layers)
    assert all(
        not m._forward_hooks and not m._forward_pre_hooks for m in case["text_model"].modules()
    )


def test_eager_gdn_state_only_difference(upstream_case):
    case, _ = upstream_case
    api = case["api"]
    handle, _ = install_chunk(case)

    def capture():
        trace, scores = trace_veomni_forward(**case, capture_eager_gdn=True)
        return api.OperatorTrace.from_json(trace.to_json()), scores

    ref, before = capture()
    handle.state[0, 0, 1, 0] += 1
    actual, after = capture()
    assert torch.equal(before, after)
    diff = compare_forward_chains(ref, actual, depth=4, api=api)
    assert (diff.key[0], diff.field) == (0, "gdn_state_hash")


class Experts(nn.Module):
    def forward(self, x, ids, weights):
        # Equal expert outputs isolate routing changes from activation changes.
        return x


class ReplayMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = Experts()
        self.replay = None
        self.calls = 1

    def forward(self, x):
        flat = x.flatten(0, 1)
        ids = torch.tensor([0, 1]).repeat(len(flat), 1)
        weights = x.new_full(ids.shape, 0.5)
        if self.replay is not None:
            self.replay(ids, weights)
        for _ in range(self.calls):
            flat = self.experts(flat, ids, weights)
        return flat.view_as(x)


@pytest.fixture
def routed(case):
    model = case["text_model"]
    model.config.num_experts = 4
    model.config.num_experts_per_tok = 2
    for layer in model.layers:
        layer.mlp = ReplayMoE().eval()
    return model.layers[-1].mlp


def test_post_replay_capture_and_cleanup(case, routed):
    calls = []

    def digest(layer, ids):
        calls.append(layer)
        assert ids.dtype == torch.int32
        ids.zero_()  # The callback must never alias the model or the observed IDs.
        return "a" * 64

    routed.replay = lambda ids, w: ids[0].copy_(torch.tensor([2, 0]))
    original, scores = trace_veomni_forward(**case)
    rows, actual = trace_veomni_forward(**case, route_digest=digest)
    assert len(rows) == len(original) + 12 and calls == [0, 1, 2, 3]
    assert torch.equal(scores, actual)
    ids, weights, output = rows[-6:-3]
    assert ids.tensor_hash[0].tolist() == [2, 0]
    assert weights.tensor_hash.dtype == torch.bfloat16
    assert output.sublayer == "moe_routed_experts"
    assert output.route_replay_hash == "a" * 64
    assert not routed.experts._forward_pre_hooks and not routed.experts._forward_hooks


@pytest.mark.parametrize(
    "mutation,reason",
    [
        (lambda ids, w: ids[0].fill_(1), "duplicate"),
        (lambda ids, w: ids[0, 0].fill_(2**32), "range"),
        (lambda ids, w: w[0, 0].fill_(float("nan")), "weights"),
        (lambda ids, w: w[0, 0].fill_(-0.5), "weights"),
    ],
)
def test_reject_invalid_dispatch_before_narrowing(case, routed, mutation, reason):
    routed.replay = mutation
    with pytest.raises(ValueError, match=reason):
        trace_veomni_forward(**case, route_digest=lambda i, ids: "a" * 64)
    assert all(
        not m._forward_hooks and not m._forward_pre_hooks for m in case["text_model"].modules()
    )


@pytest.mark.parametrize("calls", [0, 2])
def test_require_one_dispatch_per_layer(case, routed, calls):
    routed.calls = calls
    with pytest.raises(ValueError, match="expert dispatch at layer 3"):
        trace_veomni_forward(**case, route_digest=lambda i, ids: "a" * 64)


@pytest.mark.parametrize(
    "mutation,category,field,role",
    [
        (lambda ids, w: ids[0, 0].fill_(2), "state", "route_replay_hash", "routed"),
        (lambda ids, w: ids[0].copy_(torch.tensor([1, 0])), "tensor", "tensor_hash", "routed"),
        (lambda ids, w: w[0].copy_(w.new_tensor([0.25, 0.75])), "tensor", "tensor_hash", "weights"),
    ],
)
def test_effective_route_difference_with_equal_outputs(
    routed, upstream_case, mutation, category, field, role
):
    case, _ = upstream_case
    api = case["api"]

    def capture():
        # Model the slot-insensitive expert set digest used by QW4-27.
        def digest(layer, ids):
            return api.hash_tensor(ids.sort(dim=1).values)

        trace, scores = trace_veomni_forward(**case, route_digest=digest)
        return api.OperatorTrace.from_json(trace.to_json()), scores

    ref, before = capture()
    routed.replay = mutation
    actual, after = capture()
    assert torch.equal(before, after)
    assert ref.records[-2].tensor_hash == actual.records[-2].tensor_hash
    diff = compare_forward_chains(ref, actual, depth=4, api=api)
    assert (diff.category, diff.field, diff.key) == (
        category,
        field,
        (3, "qsa", "moe_router", None, role),
    )


@pytest.mark.parametrize("case", [4, 40], indirect=True)
def test_offline_dispatch_comparison(routed, aligned_case, tmp_path, capsys):
    import json

    from tools.validation.models.qwen4_compare_forward import main

    case, _ = aligned_case
    depth = case["header"].num_layers
    ref, _ = trace_veomni_forward(**case, route_digest=lambda i, ids: "a" * 64)
    path = tmp_path / "ref.json"
    other = tmp_path / "candidate.json"
    path.write_text(ref.to_json())
    other.write_text(ref.to_json())
    pin = json.loads(ref.to_json())["sha256"]
    args = [str(path), str(other), "--depth", str(depth), "--reference-sha256", pin]
    capsys.readouterr()
    assert main([*args, "--backend", "cpu"]) == 0
    assert json.loads(capsys.readouterr().out)["first_difference"] is None

    routed.replay = lambda ids, w: w[0].copy_(w.new_tensor([0.25, 0.75]))
    changed, _ = trace_veomni_forward(**case, route_digest=lambda i, ids: "a" * 64)
    other.write_text(changed.to_json())
    assert main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["selected_token_logprob_equal"]
    assert report["first_difference"]["key"] == [depth - 1, "qsa", "moe_router", None, "weights"]

    def invalid(reason, options):
        with pytest.raises(SystemExit) as error:
            main(options)
        assert error.value.code == 2
        assert reason in capsys.readouterr().err

    invalid("SHA256", [*args[:-1], "0" * 64])
    invalid("expected backend", [*args, "--backend", "cuda"])
    invalid("num_layers", [*args[:3], "40" if depth == 4 else "4"])
    rows = ref.records
    gpu = replace(rows[-1], requested_backend="cuda", actual_backend="cuda")
    other.write_text(replace(ref, records=(*rows[:-1], gpu)).to_json())
    invalid("expected backend", [*args, "--backend", "cpu"])
    for broken, reason in (
        (rows[1:], "prompt"),
        (rows[:-1], "selected_token_logprob"),
        (rows[:5] + rows[6:], "records"),
        ((*rows[:5], rows[6], rows[5], *rows[7:]), "reordered dispatch"),
        ((*rows[:5], replace(rows[5], route_replay_hash="b" * 64), *rows[6:]), "route digest"),
        ((*changed.records[:-1], replace(rows[-1], fallback_used=True)), "fallback"),
    ):
        other.write_text(replace(ref, records=broken).to_json())
        invalid(reason, args)


@pytest.mark.parametrize("case", [4, 40], indirect=True)
def test_repeatable_capture_matches_plain_pass(routed, aligned_case):
    case, _ = aligned_case
    api = case["api"]
    calls = []
    with case["lm_head"].register_forward_hook(lambda *args: calls.append(1)):
        trace, scores = capture_repeatable_forward(
            **case, route_digest=lambda i, ids: api.hash_tensor(ids)
        )
    assert len(calls) == 3
    assert len(trace.records) == 7 * case["header"].num_layers + 5
    assert api.hash_tensor(scores) == trace.records[-1].tensor_hash
    assert not routed.experts._forward_hooks


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("plain", "untraced logits"),
        ("dispatch", "moe_router"),
        ("annotation", "annotations"),
        ("fallback", "fallback"),
    ],
)
def test_repeatable_capture_rejects_drift(routed, aligned_case, fault, reason):
    case, _ = aligned_case
    api = case["api"]
    calls = 0
    original = case["metadata"]

    def change_head(module, args, output):
        nonlocal calls
        calls += 1
        if calls == 2 and fault == "plain":
            return output + 1

    def metadata(module, index, stage):
        fields = original(module, index, stage)
        if calls == 3:
            if fault == "annotation":
                fields["kernel_id"] = "other"
            if fault == "fallback":
                fields["fallback_used"] = True
        return fields

    def change_route(ids, weights):
        if calls == 2 and fault == "dispatch":
            ids[0].copy_(torch.tensor([1, 0]))

    routed.replay = change_route
    case["metadata"] = metadata
    with (
        case["lm_head"].register_forward_hook(change_head),
        pytest.raises(ValueError, match=reason),
    ):
        capture_repeatable_forward(**case, route_digest=lambda i, ids: api.hash_tensor(ids))
    assert not routed.experts._forward_hooks


def test_repeatable_capture_checks_next_token_scores(routed, aligned_case, monkeypatch):
    from rl_engine.reference.logprob.logp import NativeLogpOp

    case, _ = aligned_case
    original = NativeLogpOp.forward_fp32

    def wrong_target(self, logits, ids):
        return original(self, logits, ids) + 1

    monkeypatch.setattr(NativeLogpOp, "forward_fp32", wrong_target)
    with pytest.raises(ValueError, match="selected-token"):
        capture_repeatable_forward(**case, route_digest=lambda i, ids: case["api"].hash_tensor(ids))
