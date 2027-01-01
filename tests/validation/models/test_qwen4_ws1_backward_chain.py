# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from rl_engine.validation.models import qwen4_ws1_backward_chain as chain
from rl_engine.validation.models._qwen4_gradient_stream import ReferenceGradients, logical_blocks
from rl_engine.validation.models.qwen4_ws1_backward_chain import (
    backward_boundaries,
    check_backward_chain,
)
from tests.validation.models.qwen4_chain_fixture import (
    IDS,
    SEED,
    TABLE,
    check,
    models,
    roundtrip,
    write_back,
)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_four_layer_accuracy(dtype):
    golden, candidate = models(dtype)
    p = candidate.embedding.weight
    p.grad = torch.ones_like(p)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        report = check(golden, candidate)
    assert report.passed, report.first_mismatch
    assert torch.equal(p.grad, torch.ones_like(p))
    assert candidate.get_parameter(TABLE).grad is None
    expected = {f"param.{name}" for name, _ in candidate.named_parameters() if name != TABLE}
    assert {c.tensor_name for c in report.comparisons} == {
        "selected_logp",
        *backward_boundaries(4),
        *expected,
    }
    assert len(backward_boundaries(4)) == 21
    assert report.comparisons[0].judgment == "forward_accuracy"
    assert all(c.judgment == "gradient_accuracy" for c in report.comparisons[1:])


@pytest.mark.parametrize("exact", [False, True])
def test_bf16_33_token_gdn_regression(tmp_path, exact):
    # Rounding the GDN convolution before SiLU broke the third QKV projection VJP.
    golden, candidate = models(torch.bfloat16, exact=exact)
    args = dict(ids=IDS.repeat(3), seed=SEED.repeat(3), exact=exact)
    dense = check(golden, candidate, **args)
    assert dense.passed, dense.first_mismatch
    streamed = check(candidate if exact else golden, candidate, scratch_dir=tmp_path, **args)
    assert streamed == dense


def test_hc_write_back_single_rounding_and_vjp():
    # Cancellation case from a 33-token, four-stream, width-2048 CPU probe.
    x = torch.tensor([[[-0.28125]]], dtype=torch.bfloat16, requires_grad=True)
    gain = torch.tensor([[[0.6605103015899658]]], requires_grad=True)
    update = torch.tensor([[0.42578125]], dtype=torch.bfloat16, requires_grad=True)
    y = write_back(x, gain, update)
    assert y.item() == -1.704692840576172e-5
    dx, dg, du = torch.autograd.grad(y.sum(), (x, gain, update))
    assert dx.item() == 1
    assert dg.item() == update.item()
    assert du.item() == gain.bfloat16().item()


def test_reduced_width_40_layer_chain():
    report = check(*models(depth=40))
    assert report.passed, report.first_mismatch
    names = backward_boundaries(40)
    assert sum(n.endswith(".gdn") for n in names) == 30
    assert sum(n.endswith(".qsa") for n in names) == 10
    assert [n for n in names if n.endswith(".ple")] == ["layers.1.ple"]


def test_bf16_replay_checks_native_bits():
    golden, candidate = models(torch.bfloat16, exact=True)
    report = check(golden, candidate, exact=True)
    assert report.passed and all(c.max_abs_error == 0 for c in report.comparisons)

    def negative_zero(grad):
        grad = grad.clone()
        grad[0, 0] = -0.0  # token 0 never occurs
        return grad

    candidate.embedding.weight.register_hook(negative_zero)
    report = check(golden, candidate, exact=True)
    assert report.first_mismatch == "param.embedding.weight"
    assert sum(report.violations.values()) == 1


@pytest.mark.parametrize(
    "name",
    [
        "layers.1.attention.conv1d.weight",
        "layers.1.ple.key.weight",
        "layers.1.ple.norm_conv.weight",
        "layers.1.ple.conv.weight",
        "layers.3.hc_moe.down.weight",
        "layers.3.attention.qkvg.weight",
        "layers.0.moe.router.weight",
    ],
)
def test_backward_only_drift_is_named(name):
    golden, candidate = models()
    candidate.get_parameter(name).register_hook(lambda grad: grad + 1)
    report = check(golden, candidate)
    assert report.first_mismatch == f"param.{name}"
    assert report.violations[f"param.{name}"] == candidate.get_parameter(name).numel()
    assert report.comparisons[0].passed


@pytest.mark.parametrize("side", ["k", "v"])
def test_wrong_ste_fails_even_if_both_models_agree(side):
    golden, candidate = models()
    name = f"layers.3.qsa.{side}_in"

    def half_ste(x):
        return roundtrip(x).detach() - 0.5 * (x.detach() - x)

    for model in (golden, candidate):
        setattr(model.layers[3].attention, f"quantize_{side}", half_ste)
    with pytest.raises(ValueError, match=f"{name}: identity STE"):
        check(golden, candidate)


def test_identity_without_quantization_is_not_coverage():
    golden, candidate = models()
    for model in (golden, candidate):
        model.layers[3].attention.quantize_k = torch.clone
    with pytest.raises(ValueError, match="unexercised QSA STE"):
        check(golden, candidate)


def test_wrong_rounding_with_correct_ste():
    golden, candidate = models()
    for model in (golden, candidate):
        model.layers[3].attention.quantize_k = lambda x: x + 1
    with pytest.raises(ValueError, match="NVFP4 round-trip"):
        check(golden, candidate)


def test_nvfp4_ties_saturation_and_scale_floor():
    # Exact E2M1 half-way cases with unit scale. Ties go to even codes.
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    want = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0])
    x = torch.cat((ties, -ties))
    out = roundtrip(x)
    assert torch.equal(out.view(torch.int32), torch.cat((want, -want)).view(torch.int32))
    limits = torch.tensor([2**-13, 3000.0])[:, None].expand(-1, 16)
    assert torch.equal(roundtrip(limits)[:, 0], torch.tensor([0.0, 2688.0]))


def test_detached_kv():
    golden, candidate = models()
    candidate.layers[3].attention.quantize_v = lambda x: roundtrip(x).detach()
    with pytest.raises(ValueError, match="detached"):
        check(golden, candidate)


def test_missing_activation_on_both_sides():
    golden, candidate = models()

    def omit(module, args, result):
        result[1].pop("layers.1.ple")

    for model in (golden, candidate):
        model.register_forward_hook(omit)
    with pytest.raises(ValueError, match="layers.1.ple"):
        check(golden, candidate)


@pytest.mark.parametrize("issue", ["duplicate activation", "non-finite raw", "vocabulary size"])
def test_invalid_forward_contract(issue):
    golden, candidate = models()

    def corrupt(module, args, result):
        logits, trace = result
        if issue == "duplicate activation":
            trace["layers.1.gdn"] = trace["layers.1.hc_moe"]
        elif issue == "non-finite raw":
            logits[:, 0] = -torch.inf  # unselected token
        else:
            logits = torch.nn.functional.pad(logits, (0, 1), value=-1e6)
        return logits, trace

    candidate.register_forward_hook(corrupt)
    with pytest.raises(ValueError, match=issue):
        check(golden, candidate)


def test_bf16_tolerance_cannot_hide_a_lost_router_gradient():
    golden, candidate = models(torch.bfloat16)
    candidate.layers[0].moe.router.weight.register_hook(torch.zeros_like)
    with pytest.raises(ValueError, match="router.weight: entire gradient collapsed"):
        check(golden, candidate)


def test_frozen_table_mutation_outside_selected_rows():
    golden, candidate = models()

    def mutate(module, args, result):
        module.get_parameter(TABLE)[31].add_(1)

    candidate.register_forward_hook(mutate)
    with pytest.raises(ValueError, match="frozen PLE table changed"):
        check(golden, candidate)


def test_frozen_table_and_live_projection_required():
    golden, candidate = models()
    table = candidate.get_parameter(TABLE)
    table.requires_grad_(True)
    with pytest.raises(ValueError, match="PLE table must be frozen"):
        check(golden, candidate)
    table.requires_grad_(False)
    candidate.layers[1].ple.value.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="unexpectedly frozen"):
        check(golden, candidate)


def test_nonfinite_and_missing_gradients():
    golden, candidate = models()
    candidate.norm.weight.register_hook(lambda g: g * torch.nan)
    with pytest.raises(ValueError, match="norm.weight: non-finite"):
        check(golden, candidate)
    golden, candidate = models()
    for model in (golden, candidate):
        model.unused = nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match="unused: missing gradient"):
        check(golden, candidate)


def test_same_source_and_independent_models():
    golden, candidate = models()
    with torch.no_grad():
        candidate.get_parameter(TABLE)[0, 0] += 1
    with pytest.raises(ValueError, match="same source"):
        check(golden, candidate)
    golden, candidate = models()
    candidate.embedding.weight = nn.Parameter(golden.embedding.weight.detach())
    with pytest.raises(ValueError, match="shared"):
        check(golden, candidate)


def test_frozen_host_table_can_be_a_shared_buffer():
    golden, candidate = models(torch.bfloat16)
    table = candidate.get_parameter(TABLE).detach()
    for model in (golden, candidate):
        embedding = model.layers[1].ple.table
        del embedding.weight
        embedding.register_buffer("weight", table)
    assert check(golden, candidate).passed


def test_reject_vacuous_loss_and_incomplete_depth():
    with pytest.raises(ValueError, match="zero cotangent"):
        check(*models(), seed=torch.zeros_like(SEED))
    with pytest.raises(ValueError, match="four-layer"):
        backward_boundaries(3)


@pytest.mark.parametrize(
    "ids, targets, seed, message",
    [
        (IDS[:0], IDS[:0], SEED[:0], "nonempty"),
        (IDS, IDS[:-1], SEED, "matching"),
        (IDS.int(), IDS, SEED, "int64"),
        (IDS, IDS, SEED.double(), "finite FP32"),
        (IDS, IDS, SEED * torch.nan, "finite FP32"),
        (IDS, IDS - 2, SEED, "outside the vocabulary"),
        (IDS, IDS + 32, SEED, "outside the vocabulary"),
    ],
)
def test_invalid_requests(ids, targets, seed, message):
    with pytest.raises(ValueError, match=message):
        check_backward_chain(*models(), ids, targets, seed, num_layers=4, frozen_ple=(TABLE,))


def test_strided_request_and_reused_model():
    golden, candidate = models(torch.bfloat16, exact=True)
    assert check(golden, candidate, exact=True).passed
    # Run unrelated tokens, then replay the same request on the same instance.
    candidate(IDS.flip(0))
    arguments = [x.repeat_interleave(2)[::2] for x in (IDS, IDS.roll(-1), SEED)]
    assert all(not x.is_contiguous() for x in arguments)
    report = check_backward_chain(
        golden, candidate, *arguments, num_layers=4, frozen_ple=(TABLE,), exact=True
    )
    assert report.passed, report.first_mismatch


def test_masked_future_tokens_do_not_change_prefix_gradients():
    _, model = models(torch.bfloat16)

    def prefix(ids):
        logits, _ = model(ids)
        logp = logits.float().log_softmax(-1)[:7].gather(1, IDS[1:8, None])[:, 0]
        params = [p for p in model.parameters() if p.requires_grad]
        grads = torch.autograd.grad(logp, params, SEED[:7])
        return (logp, *grads)

    baseline = prefix(IDS)
    changed = prefix(torch.cat((IDS[:7], IDS[7:] + 11)))
    for a, b in zip(baseline, changed, strict=True):
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize(
    "dtype, exact", [(torch.float32, False), (torch.bfloat16, False), (torch.bfloat16, True)]
)
def test_streamed_matches_dense_report(tmp_path, dtype, exact):
    golden, candidate = models(dtype, exact=exact)
    dense = check(golden, candidate, exact=exact)
    if exact:
        golden = candidate  # Replay without a second device model.
    parameter = candidate.embedding.weight
    previous = torch.ones_like(parameter)
    parameter.grad = previous
    measured = check(golden, candidate, exact=exact, scratch_dir=tmp_path)
    assert measured == dense
    assert parameter.grad is previous and torch.all(previous == 1)
    assert all(p.grad is None for p in candidate.parameters() if p is not parameter)
    assert not list(tmp_path.iterdir())


def test_streamed_failure_restores_state_and_hooks(tmp_path, monkeypatch):
    golden, candidate = models()
    previous = torch.ones_like(candidate.lm_head.weight)
    candidate.lm_head.weight.grad = previous
    reads = 0
    read = ReferenceGradients.read

    def interrupt(self, name):
        nonlocal reads
        reads += 1
        if reads == 3:
            raise OSError("interrupted reference read")
        return read(self, name)

    with monkeypatch.context() as patch:
        patch.setattr(ReferenceGradients, "read", interrupt)
        with pytest.raises(OSError, match="interrupted reference read"):
            check(golden, candidate, scratch_dir=tmp_path)
    assert not list(tmp_path.iterdir())
    assert candidate.lm_head.weight.grad is previous
    assert candidate.embedding.weight.grad is None
    assert check(golden, candidate, scratch_dir=tmp_path).passed


def test_streamed_disk_full_before_forward(tmp_path, monkeypatch):
    monkeypatch.setattr(chain.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(OSError, match="insufficient space"):
        check(*models(), scratch_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_streamed_unused_parameter_and_post_hook(tmp_path):
    golden, candidate = models()
    hook = candidate.norm.weight.register_post_accumulate_grad_hook(lambda p: None)
    with pytest.raises(ValueError, match="post-accumulate"):
        check(golden, candidate, scratch_dir=tmp_path)
    hook.remove()
    for model in (golden, candidate):
        model.unused = nn.Parameter(torch.ones(()))
    with pytest.raises(ValueError, match="unused: missing gradient"):
        check(golden, candidate, scratch_dir=tmp_path)
    assert not list(tmp_path.iterdir())


def test_strided_blocks_preserve_logical_order_and_limit():
    tensor = torch.arange(3 * 11 * 17).reshape(3, 11, 17).transpose(1, 2)
    blocks = list(logical_blocks(tensor, 7))
    assert max(t.numel() for t in blocks) <= 7
    assert torch.equal(torch.cat(blocks), tensor.flatten())


def test_streamed_comparison_spans_blocks_in_report_order(tmp_path, monkeypatch):
    golden, candidate = models()

    def drift(grad):
        result = grad.clone()
        result[0, 0] += 2
        result[-1, -1] -= 1
        return result

    candidate.lm_head.weight.register_hook(drift)
    candidate.embedding.weight.register_hook(drift)
    dense = check(golden, candidate)
    monkeypatch.setattr(chain, "BLOCK_SIZE", 113)
    streamed = check(golden, candidate, scratch_dir=tmp_path)
    assert streamed.first_mismatch == dense.first_mismatch == "param.embedding.weight"
    assert streamed.violations == dense.violations
    assert sum(streamed.violations.values()) == 4
    for got, ref in zip(streamed.comparisons, dense.comparisons, strict=True):
        assert got.shape == ref.shape
        assert got.max_abs_error == ref.max_abs_error
        assert got.max_rel_error == ref.max_rel_error
        assert got.mean_abs_error == pytest.approx(ref.mean_abs_error)


def test_replay_rejects_modified_weights(tmp_path):
    _, model = models()

    def edit_weight(module, args, result):
        with torch.no_grad():
            module.embedding.weight[0].add_(1)

    model.register_forward_hook(edit_weight)
    with pytest.raises(ValueError, match="model tensor changed"):
        check(model, model, exact=True, scratch_dir=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stream", [False, True])
def test_replay_cannot_drop_a_gradient_by_freezing_a_leaf(tmp_path, stream):
    _, model = models()

    def freeze_head(grad):
        model.lm_head.weight.requires_grad_(False)

    model.embedding.weight.register_hook(freeze_head)
    with pytest.raises(ValueError, match="lm_head.weight: model tensor changed"):
        check(model, model, exact=True, scratch_dir=tmp_path if stream else None)


@pytest.mark.parametrize("stream", [False, True])
def test_trace_hooks_cannot_mask_broken_ste(tmp_path, stream):
    golden, candidate = models()

    def add_hook(module, args, result):
        result[1]["layers.3.qsa.k_in"].register_hook(lambda grad: grad / 2)

    candidate.register_forward_hook(add_hook)
    with pytest.raises(ValueError, match="qsa.k_in: pre-existing trace gradient hooks"):
        check(golden, candidate, scratch_dir=tmp_path if stream else None)


@pytest.mark.parametrize("stream", [False, True])
def test_replay_detects_drift_in_reused_gradient_buffer(tmp_path, stream):
    _, model = models()
    buffer = torch.zeros_like(model.embedding.weight)
    model.embedding.weight.register_hook(lambda grad: buffer.add_(1))
    result = check(model, model, exact=True, scratch_dir=tmp_path if stream else None)
    assert result.first_mismatch == "param.embedding.weight"
    assert result.violations["param.embedding.weight"] == buffer.numel()


def test_replay_rejects_new_model_buffer():
    _, model = models()

    def add_buffer(module, args, result):
        module.register_buffer("new_buffer", torch.zeros(()))

    model.register_forward_hook(add_buffer)
    with pytest.raises(ValueError, match="inventory changed"):
        check(model, model, exact=True)


@pytest.mark.ws1
@pytest.mark.cuda_only
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_bf16_against_cpu_golden(tmp_path):
    golden, candidate = models(torch.bfloat16)
    report = check(golden, candidate.cuda())
    assert report.passed, report.first_mismatch
    assert check(golden, candidate, scratch_dir=tmp_path).passed
    assert check(candidate, candidate, exact=True, scratch_dir=tmp_path).passed


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_large_streamed_leaf_at_nonpage_offset(tmp_path, monkeypatch, dtype):
    from rl_engine.validation.models import _qwen4_gradient_stream as stream

    monkeypatch.setattr(stream, "BLOCK_SIZE", 16)
    with (tmp_path / "scratch").open("w+b") as file:
        store = stream.ReferenceGradients(file)
        file.write(bytes(65548))
        x = torch.arange(63).view(7, 9).T.to(dtype)
        store.write("leaf", x)
        store.write("tail", torch.ones(2))
        mapped = store.read("leaf")
        assert torch.equal(mapped, x)
        mapped.zero_()
        del mapped
        assert torch.equal(store.read("leaf"), x)
        assert torch.equal(store.read("tail"), torch.ones(2))
        file.truncate(65549)
        with pytest.raises(OSError, match="incomplete gradient read"):
            store.read("leaf")


def test_ste_signed_zero_drift():
    class FlipZero(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return roundtrip(x)

        @staticmethod
        def backward(ctx, grad):
            assert (grad == 0).any() and torch.count_nonzero(grad)
            return torch.where(grad == 0, -grad, grad)

    golden, candidate = models()
    golden.layers[3].attention.quantize_v = FlipZero.apply
    seed = SEED.clone()
    seed[-1] = 0
    with pytest.raises(ValueError, match="layers.3.qsa.v_in: identity STE"):
        check(golden, candidate, seed=seed)
