# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Action attention of LingBot-VLA 2.0 (RFC #1539 row 17)."""

from __future__ import annotations

from typing import NamedTuple

import pytest
import torch

from rl_engine.backends.cuda.attention import deterministic_attn
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.lingbot_vla2.action_attention import action_attention

QUERY_HEADS, KV_HEADS, WIDTH = 32, 8, 128
IMAGE, TEXT, QUERY_TOKENS, ACTION = 198, 72, 16, 51
PREFIX = IMAGE + TEXT + QUERY_TOKENS
SECOND_CAMERA = slice(66, 132)
FP32, BF16 = torch.float32, torch.bfloat16
CONTRACT = load_contract()

needs_kernel = pytest.mark.skipif(
    torch.version.cuda is None
    or not torch.cuda.is_available()
    or not hasattr(deterministic_attn._C, "deterministic_attention_forward"),
    reason="needs a CUDA GPU and the built rl_engine._C",
)


class Case(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    prefix_k: torch.Tensor
    prefix_v: torch.Tensor
    prefix_valid: torch.Tensor
    cotangent: torch.Tensor

    def samples(self, rows) -> Case:
        return Case(*(t[rows] for t in self))


def make_case(seed: int, batch: int, missing_camera: bool = False) -> Case:
    generator = torch.Generator("cuda").manual_seed(seed)

    def randn(heads, tokens, scale=1.0):
        shape = (batch, heads, tokens, WIDTH)
        return torch.randn(shape, device="cuda", generator=generator) * scale

    text_lengths = 10 + 3 * torch.arange(batch, device="cuda")[:, None]
    valid = torch.ones(batch, PREFIX, dtype=torch.bool, device="cuda")
    valid[:, IMAGE : IMAGE + TEXT] = torch.arange(TEXT, device="cuda") < text_lengths
    if missing_camera:
        valid[:, SECOND_CAMERA] = False
    return Case(
        randn(QUERY_HEADS, ACTION),
        randn(KV_HEADS, ACTION),
        randn(KV_HEADS, ACTION, 8),
        randn(KV_HEADS, PREFIX),
        randn(KV_HEADS, PREFIX, 8),
        valid,
        randn(QUERY_HEADS, ACTION, 3).to(BF16).to(FP32),
    )


def run(case: Case, output_dtype: torch.dtype = FP32) -> dict[str, torch.Tensor]:
    q, k, v = (t.detach().clone().requires_grad_() for t in case[:3])
    out = action_attention(q, k, v, *case[3:6], output_dtype=output_dtype)
    out.backward(case.cotangent.to(output_dtype))
    return {"out": out.detach(), "dq": q.grad, "dk": k.grad, "dv": v.grad}


def same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def names_that_differ(a: dict, b: dict) -> set[str]:
    return {name for name in a if not same_bytes(a[name], b[name])}


def upstream_mask(prefix_valid: torch.Tensor, blocks=(0, 1)) -> torch.Tensor:
    """``embed_suffix`` and ``make_att_2d_masks`` of RLinf/lingbot-vla-v2 at c1a56c5968d3."""
    batch = prefix_valid.shape[0]
    starts_block = torch.zeros(batch, ACTION, dtype=torch.int64, device=prefix_valid.device)
    starts_block[:, list(blocks)] = 1
    block = starts_block.cumsum(1)
    own = block[:, None, :] <= block[:, :, None]
    return torch.cat([prefix_valid[:, None, :].expand(batch, ACTION, -1), own], dim=2)


def fp64_reference(case: Case, mask: torch.Tensor, head_shift: int = 0) -> dict[str, torch.Tensor]:
    q, k, v = (t.double().requires_grad_() for t in case[:3])
    keys = torch.cat([case.prefix_k.detach().double(), k], dim=2).roll(head_shift, 1)
    values = torch.cat([case.prefix_v.detach().double(), v], dim=2).roll(head_shift, 1)
    keys, values = (t.repeat_interleave(QUERY_HEADS // KV_HEADS, 1) for t in (keys, values))
    scores = (q @ keys.transpose(-1, -2)) * WIDTH**-0.5
    out = scores.masked_fill(~mask[:, None], float("-inf")).softmax(-1) @ values
    out.backward(case.cotangent.double())
    return {"out": out.detach(), "dq": q.grad, "dk": k.grad, "dv": v.grad}


def within(actual: torch.Tensor, reference: torch.Tensor, name: str, dtype: torch.dtype) -> bool:
    judgment = "forward_accuracy" if name == "out" else "gradient_accuracy"
    limit = resolve_tolerance(CONTRACT, judgment=judgment, op_class="attention", dtype=dtype)
    return torch.allclose(actual.double(), reference, atol=limit.atol, rtol=limit.rtol)


@needs_kernel
@pytest.mark.parametrize("dtype", [FP32, BF16])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_fp64_reference(seed, dtype):
    case = make_case(seed, batch=3)
    case.prefix_k.requires_grad_()
    case.prefix_v.requires_grad_()

    def on_unit_scale(compute):
        larger = case._replace(cotangent=case.cotangent * 4)
        return compute(case) | {"dv": compute(larger)["dv"]}

    mask = upstream_mask(case.prefix_valid)
    reference = on_unit_scale(lambda c: fp64_reference(c, mask))
    actual = on_unit_scale(lambda c: run(c, dtype))

    assert actual["out"].dtype == dtype
    assert case.prefix_k.grad is None and case.prefix_v.grad is None
    for name in ("dq", "dk", "dv"):
        assert actual[name].isfinite().all() and actual[name].abs().amax((1, 3)).min() > 0
    state_sees_actions = upstream_mask(case.prefix_valid, blocks=(0,))
    wrong_mask = on_unit_scale(lambda c: fp64_reference(c, state_sees_actions))
    wrong_heads = on_unit_scale(lambda c: fp64_reference(c, mask, head_shift=1))
    for name, expected in reference.items():
        assert 0.5 < expected.square().mean().sqrt() < 4, name
        assert within(actual[name], expected, name, dtype), name
        for wrong in (wrong_mask[name], wrong_heads[name], *(expected * s for s in (0, 0.5, 1.1))):
            assert not within(wrong, expected, name, dtype), name


@needs_kernel
def test_repeats_modes_and_output_dtypes_have_equal_bytes():
    case = make_case(0, batch=4)
    first = run(case)
    for _ in range(4):
        assert not names_that_differ(first, run(case))
    with torch.no_grad():
        assert same_bytes(first["out"], action_attention(*case[:6], output_dtype=FP32))
    assert not names_that_differ(first | {"out": first["out"].to(BF16)}, run(case, BF16))

    flipped = case._replace(q=case.q.clone())
    flipped.q.view(torch.int32)[0, 0, 0, 0] ^= 1 << 20
    assert "out" in names_that_differ(first, run(flipped))


@needs_kernel
@pytest.mark.parametrize("chunk", [1, 5])
def test_batch_does_not_change_bytes(chunk):
    case = make_case(1, batch=16)
    whole = run(case)
    parts = [run(case.samples(slice(i, i + chunk))) for i in range(0, 16, chunk)]
    assert not names_that_differ(
        whole, {name: torch.cat([part[name] for part in parts]) for name in whole}
    )

    within_groups = torch.arange(QUERY_HEADS).view(KV_HEADS, -1).flip(1).flatten()
    permuted = run(
        case._replace(q=case.q[:, within_groups], cotangent=case.cotangent[:, within_groups])
    )
    assert {"dk", "dv"} <= names_that_differ(whole, permuted)


def with_other_padding(case: Case, slots: torch.Tensor, content: float) -> Case:
    hidden = ~case.prefix_valid[:, None, :, None]
    return case._replace(
        prefix_k=case.prefix_k.masked_fill(hidden, content)[:, :, slots],
        prefix_v=case.prefix_v.masked_fill(hidden, content)[:, :, slots],
        prefix_valid=case.prefix_valid[:, slots],
    )


def unpacked_output(case: Case) -> torch.Tensor:
    k, v = torch.cat([case.prefix_k, case.k], 2), torch.cat([case.prefix_v, case.v], 2)
    mask = upstream_mask(case.prefix_valid)
    return deterministic_attn._C.deterministic_attention_forward(
        case.q, k, v, False, WIDTH**-0.5, mask
    )[0]


@needs_kernel
@pytest.mark.parametrize("missing_camera", [False, True])
def test_padding_does_not_change_bytes(missing_camera):
    case = make_case(2, batch=16, missing_camera=missing_camera)
    slots = torch.ones(PREFIX, dtype=torch.bool, device="cuda")
    slots[IMAGE + 60 : IMAGE + TEXT] = False
    fewer_text_slots = slots.clone()
    if missing_camera:
        slots[SECOND_CAMERA] = False

    expected = run(case)
    for kept, content in ((slots, 0.0), (slots, float("nan")), (fewer_text_slots, -9.0)):
        assert not names_that_differ(expected, run(with_other_padding(case, kept, content)))
    assert not names_that_differ(
        expected, run(with_other_padding(case, torch.ones_like(slots), float("nan")))
    )

    assert not same_bytes(
        unpacked_output(case), unpacked_output(with_other_padding(case, slots, 0.0))
    )


@needs_kernel
@pytest.mark.parametrize(
    "restore",
    [
        pytest.param(lambda stored, row: stored[row], id="slice"),
        pytest.param(
            lambda stored, row: stored.transpose(1, 2).contiguous()[row].transpose(1, 2),
            id="non-contiguous",
        ),
        pytest.param(lambda stored, row: stored.cpu()[row].cuda(), id="cpu"),
    ],
)
def test_stored_prefix_gives_the_bytes_of_a_fresh_one(restore):
    stored, row = make_case(3, batch=16), slice(5, 6)
    fresh = Case(*(t.clone() for t in stored.samples(row)))
    restored = fresh._replace(
        prefix_k=restore(stored.prefix_k, row), prefix_v=restore(stored.prefix_v, row)
    )
    expected = run(fresh)
    assert not names_that_differ(expected, run(restored))

    key = restored.prefix_k.clone()
    largest = key[0, :, 0].abs().argmax()
    head, dim = divmod(int(largest), WIDTH)
    key[0, head, 0, dim] = key[0, head, 0, dim].nextafter(key.new_tensor(float("inf")))
    assert names_that_differ(expected, run(restored._replace(prefix_k=key)))


GOOD = {
    "q": torch.zeros(2, QUERY_HEADS, 3, WIDTH),
    "k": torch.zeros(2, KV_HEADS, 3, WIDTH),
    "v": torch.zeros(2, KV_HEADS, 3, WIDTH),
    "prefix_k": torch.zeros(2, KV_HEADS, 5, WIDTH),
    "prefix_v": torch.zeros(2, KV_HEADS, 5, WIDTH),
    "prefix_valid": torch.ones(2, 5, dtype=torch.bool),
    "output_dtype": FP32,
}


@pytest.mark.parametrize(
    "changed, message",
    [
        pytest.param({"q": GOOD["q"].transpose(1, 2)}, "q must be", id="upstream-layout"),
        pytest.param({"q": GOOD["q"][0]}, "q must be", id="no-batch"),
        pytest.param({"q": GOOD["q"][..., :64]}, "q must be", id="head-width"),
        pytest.param({n: GOOD[n][:, :, :1] for n in "qkv"}, "q must hold", id="state-only"),
        pytest.param(
            {n: GOOD[n][:0] for n in GOOD if n != "output_dtype"}, "q must be", id="empty"
        ),
        pytest.param({"k": GOOD["q"]}, "k must be", id="repeated-kv-heads"),
        pytest.param({"v": GOOD["v"][:, :, :2]}, "v must be", id="own-token-count"),
        pytest.param({"prefix_k": GOOD["prefix_k"][:1]}, "prefix_k must be", id="prefix-batch"),
        pytest.param({"prefix_v": GOOD["prefix_v"][:, :, :4]}, "prefix_v must be", id="prefix-v"),
        pytest.param({"q": GOOD["q"].to(BF16)}, "q must be", id="bf16-q"),
        pytest.param({"prefix_k": GOOD["prefix_k"].double()}, "prefix_k must be", id="fp64-prefix"),
        pytest.param({"prefix_v": GOOD["prefix_v"].to("meta")}, "prefix_v must be", id="device"),
        pytest.param({"prefix_valid": GOOD["prefix_valid"].long()}, "prefix_valid", id="int-mask"),
        pytest.param({"prefix_valid": GOOD["prefix_valid"][:, :4]}, "prefix_k", id="mask-length"),
        pytest.param({"prefix_valid": GOOD["prefix_valid"][:1]}, "prefix_valid", id="mask-batch"),
        pytest.param({"prefix_valid": torch.tensor(True)}, "prefix_valid", id="mask-scalar"),
        pytest.param(
            {n: GOOD[n][:, :, :0] for n in ("prefix_k", "prefix_v")}
            | {"prefix_valid": GOOD["prefix_valid"][:, :0]},
            "prefix_k must be a nonempty",
            id="no-prefix",
        ),
        pytest.param(
            {"prefix_valid": GOOD["prefix_valid"].to("meta")}, "prefix_valid", id="mask-device"
        ),
        pytest.param({"output_dtype": torch.float16}, "output_dtype", id="fp16-output"),
        pytest.param({}, "tensors must be on a CUDA device, got cpu", id="cpu"),
    ],
)
def test_rejects(changed, message):
    with pytest.raises(ValueError, match=f"^action_attention: {message}"):
        action_attention(**(GOOD | changed))
