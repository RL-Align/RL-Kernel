# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.lingbot_vla2.prefix_queries import (
    IMAGE_STARTS,
    _fp32_mean,
    add_vision_features,
    embed_prefix,
    prefix_queries,
)

BF16 = torch.bfloat16
GROUPS = ("current", "future")
TABLES = ("depth", "current_video", "future_depth", "future_video")
VOCAB = 151_656
CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or bool(torch.version.hip), reason="requires NVIDIA CUDA"
)


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=CUDA)])
def device(request):
    return request.param


def _random(rng, device, *shape):
    return torch.randn(shape, generator=rng).to(BF16).to(device)


def _same_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _pairwise(rows):
    half = rows.shape[1] // 2
    return _pairwise(rows[:, :half]) + _pairwise(rows[:, half:]) if half else rows[:, 0]


def _weights(tables, projection, biases):
    weights = {f"{name}_align_embs": table for name, table in zip(TABLES, tables, strict=True)}
    for group, bias in zip(GROUPS, biases, strict=True):
        weights[f"{group}_shared_task_proj.weight"] = projection
        weights[f"{group}_shared_task_proj.bias"] = bias
    return weights


@CUDA
def test_queries():
    width, rng = 2560, torch.Generator().manual_seed(18)

    def uniform(*shape):
        return (1 + torch.rand(shape, generator=rng)).to(BF16).cuda()

    # Values in [1, 2] and weights of I and 2I keep every sum exact in FP64 and FP32.
    eye = torch.eye(width, dtype=BF16, device="cuda")
    tables = [uniform(256, width) for _ in TABLES]
    biases = [uniform(width) for _ in GROUPS]
    weights = _weights(tables, torch.cat([eye, 2 * eye], 1), biases)
    weights["future_shared_task_proj.weight"] = torch.cat([2 * eye, eye], 1)

    def mean(table, rows=8):
        return table.view(rows, -1, width).double().mean(1 if rows == 8 else 0)

    def sums(means):
        return means[0] + 2 * means[1], 2 * means[2] + means[3]

    def project(means):
        return torch.cat([total + bias for total, bias in zip(sums(means), biases)])

    rounded = [mean(t).to(BF16).double() for t in tables]
    out = prefix_queries(weights)
    _same_bits(out, project(rounded).to(BF16))
    transposed = {k: v.t().contiguous().t() if v.ndim == 2 else v for k, v in weights.items()}
    _same_bits(prefix_queries(transposed), out)

    other_view = [t.view(32, 8, width).double().mean(0).to(BF16).double() for t in tables]
    late_bias = torch.cat([total.to(BF16) + bias for total, bias in zip(sums(rounded), biases)])
    swapped = {**weights, "depth_align_embs": tables[1], "current_video_align_embs": tables[0]}
    swapped = prefix_queries(swapped)
    for wrong in (
        project([mean(t) for t in tables]).to(BF16),
        project(other_view).to(BF16),
        late_bias,
        torch.cat([out[8:], out[:8]]),
        swapped,
    ):
        assert not torch.equal(wrong, out)

    def wide():
        exponent = torch.randint(-20, 21, (256, width), generator=rng)
        values = torch.randn(256, width, generator=rng) * torch.exp2(exponent.float())
        values[1::2] = -values[::2]
        values = values.view(8, 32, width)[:, torch.randperm(32, generator=rng)].reshape(256, width)
        return (values + 1e-3 * torch.randn(256, width, generator=rng)).to(BF16).cuda()

    cancelling = [wide() for _ in TABLES]
    identity = torch.cat([eye, 0 * eye], 1)
    out = prefix_queries(_weights(cancelling, identity, [0 * b for b in biases]))
    rows = [t.view(8, 32, width) for t in (cancelling[0], cancelling[2])]
    _same_bits(out, torch.cat([(_pairwise(r.float()) / 32).to(BF16) for r in rows]))
    ascending = rows[0][:, 0].float()
    for i in range(1, 32):
        ascending = ascending + rows[0][:, i].float()
    assert not torch.equal(out[:8], (ascending / 32).to(BF16))
    assert not torch.equal(out[:8], rows[0].mean(1))

    # Scaled so that the RMS of the means is near 1.
    table = (torch.randn(256, width, generator=rng) * 32**0.5).to(BF16).cuda()
    reference = table.view(8, 32, width).double().mean(1)
    limit = resolve_tolerance(
        load_contract(), judgment="forward_accuracy", op_class="reduction", dtype=torch.float32
    )

    def check(actual):
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual.double(), reference, atol=limit.atol, rtol=limit.rtol)

    actual = _fp32_mean(table)
    check(actual)
    for factor in (0.0, 0.5, 1.1):
        with pytest.raises(AssertionError):
            check(actual * factor)

    trained = {k: torch.randn(v.shape, generator=rng).cuda() for k, v in weights.items()}

    def cast_inside(trained):
        return prefix_queries({k: v.to(BF16) for k, v in trained.items()})

    torch.compiler.reset()
    try:
        _same_bits(torch.compile(cast_inside)(trained), cast_inside(trained))
    except torch._dynamo.exc.BackendCompilerFailed as error:
        pytest.skip(f"torch.compile cannot build here: {error}")


def test_compiled_mean():
    table = torch.randn(256, 64, generator=torch.Generator().manual_seed(18))

    def cast_inside(table):
        return _fp32_mean(table.to(BF16))

    assert not torch.equal(_fp32_mean(table), cast_inside(table))
    torch.compiler.reset()
    try:
        _same_bits(torch.compile(cast_inside)(table), cast_inside(table))
    except torch._dynamo.exc.BackendCompilerFailed as error:
        pytest.skip(f"torch.compile cannot build here: {error}")


def _upstream_prefix(image_states, camera_valid, text_ids, text_valid, table, queries):
    """``embed_prefix`` of RLinf/lingbot-vla-v2 c1a56c59, after the vision tower and the means."""
    batch, cameras, patches, width = image_states.shape

    def special(token):
        return table[token].view(1, 1, 1, width).expand(batch, cameras, 1, width)

    chunks = torch.cat([special(151652), image_states, special(151653)], dim=2)
    image_masks = camera_valid[:, :, None].expand(batch, cameras, patches + 2)
    current, future = queries[:8], queries[8:]
    ones = torch.ones(batch, 8, dtype=text_valid.dtype, device=text_valid.device)
    states = [chunks.flatten(1, 2), table[text_ids], current.repeat(batch, 1, 1)]
    states.append(future.repeat(batch, 1, 1))
    masks = [image_masks.flatten(1, 2), text_valid, ones, ones]
    return torch.cat(states, dim=1), torch.cat(masks, dim=1)


@pytest.mark.parametrize("length", [72, 60])
def test_sequence(device, length):
    width, batch = 2560 if device == "cuda" else 64, 16
    rng = torch.Generator().manual_seed(length)
    table = _random(rng, device, VOCAB, width)
    queries = _random(rng, device, 16, width)
    images = _random(rng, device, batch, 3, 64, width)
    cameras = torch.rand(batch, 3, generator=rng) < 0.6
    cameras[:3] = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 1, 1]], dtype=torch.bool)
    words = torch.randint(1, length + 1, (batch,), generator=rng)
    words[:2] = torch.tensor([min(69, length), 5])
    text_valid = torch.arange(length) < words[:, None]
    text_ids = torch.randint(0, 151_643, (batch, length), generator=rng)
    text_ids[~text_valid] = 151_643
    text_ids[1, -1] = 151_655  # a vision ID in a padded slot is accepted
    cameras, text_ids, text_valid = (t.to(device) for t in (cameras, text_ids, text_valid))
    inputs = (images, cameras, text_ids, text_valid, table, queries)

    out = embed_prefix(*inputs)
    states, valid = _upstream_prefix(*inputs)
    _same_bits(out.states, states)
    _same_bits(out.valid, valid)
    assert out.valid[0].sum() == (283 if length == 72 else 274)
    assert IMAGE_STARTS == (1, 67, 133)
    for camera, start in enumerate(IMAGE_STARTS):
        _same_bits(out.states[:, start : start + 64], images[:, camera])

    for chunk in (1, 2, 4, 8):
        parts = [
            embed_prefix(*(x[i : i + chunk] for x in inputs[:4]), table, queries)
            for i in range(0, batch, chunk)
        ]
        _same_bits(torch.cat([p.states for p in parts]), out.states)
        _same_bits(torch.cat([p.valid for p in parts]), out.valid)

    other = images.clone()
    other[~cameras] = _random(rng, device, int((~cameras).sum()), 64, width)
    changed = embed_prefix(other, *inputs[1:])
    _same_bits(changed.valid, out.valid)
    _same_bits(changed.states[out.valid], out.states[out.valid])
    assert not torch.equal(changed.states, out.states)

    one_word = (images, cameras, text_ids[:, :1], text_valid[:, :1], table, queries)
    _same_bits(embed_prefix(*one_word).states, _upstream_prefix(*one_word)[0])

    text_first = 198 + length
    queries_first = torch.cat(
        [states[:, :198], states[:, text_first:], states[:, 198:text_first]], 1
    )
    swapped_ends = table.clone()
    swapped_ends[[151652, 151653]] = table[[151653, 151652]]
    boundary_of_missing = out.valid.clone()
    boundary_of_missing[:, [0, 65, 66, 131, 132, 197]] = True
    for wrong in (
        queries_first,
        _upstream_prefix(images, cameras, text_ids, text_valid, swapped_ends, queries)[0],
        _upstream_prefix(*inputs[:5], queries.roll(8, 0))[0],
    ):
        assert not torch.equal(wrong, out.states)
    one_mask = _upstream_prefix(images, cameras[:1].expand(batch, 3), *inputs[2:])[1]
    for wrong in (boundary_of_missing, one_mask):
        assert not torch.equal(wrong, out.valid)


def _upstream_deepstack(states, camera_valid, level):
    """``_deepstack_process`` as ``embed_prefix`` and ``_apply_deepstack`` call it."""
    batch, slots, _ = states.shape
    mask = camera_valid.new_zeros(batch, slots)
    for camera in range(3):
        first = 66 * camera + 1
        mask[:, first : first + 64] = camera_valid[:, camera, None]
    present = level[camera_valid[:, :, None].expand(batch, 3, 64)]
    out = states.clone()
    out[mask, :] = out[mask, :].clone() + present
    return out


def test_vision_features(device):
    width, batch, slots = 2560 if device == "cuda" else 64, 4, 286
    rng = torch.Generator().manual_seed(3)
    states = _random(rng, device, batch, slots, width)
    states[..., 0] = -0.0
    levels = [_random(rng, device, batch, 3, 64, width) for _ in range(3)]
    cameras = torch.tensor([[1, 1, 1], [1, 0, 1], [0, 1, 1], [0, 0, 0]], dtype=torch.bool)
    cameras = cameras.to(device)
    before = states.clone()

    for layer in range(3):
        out = add_vision_features(states, layer, levels, cameras)
        _same_bits(out, _upstream_deepstack(states, cameras, levels[layer]))
        shifted = _upstream_deepstack(states.roll(-1, 1), cameras, levels[layer]).roll(1, 1)
        for wrong in (
            _upstream_deepstack(states, cameras, levels[(layer + 1) % 3]),
            shifted,
            _upstream_deepstack(states, torch.ones_like(cameras), levels[layer]),
        ):
            assert not torch.equal(wrong, out)
    for layer in (3, 35):
        assert add_vision_features(states, layer, levels, cameras) is states
    _same_bits(states, before)

    if device == "cuda":
        residual = _random(rng, device, batch, slots, width)

        def after_residual(hidden):
            return add_vision_features(hidden + residual, 0, levels, cameras)

        torch.compiler.reset()
        try:
            _same_bits(torch.compile(after_residual)(states), after_residual(states))
            _same_bits(
                torch.compile(add_vision_features)(states, 1, levels, cameras),
                add_vision_features(states, 1, levels, cameras),
            )
        except torch._dynamo.exc.BackendCompilerFailed as error:
            pytest.skip(f"torch.compile cannot build here: {error}")


def _arguments(function):
    def zeros(*shape, dtype=BF16):
        return torch.zeros(shape, dtype=dtype)

    if function is prefix_queries:
        tables = [zeros(256, 4) for _ in TABLES]
        return {"weights": _weights(tables, zeros(4, 8), [zeros(4), zeros(4)])}
    if function is embed_prefix:
        return {
            "image_states": zeros(2, 3, 64, 4),
            "camera_valid": zeros(2, 3, dtype=torch.bool),
            "text_ids": zeros(2, 5, dtype=torch.long),
            "text_valid": ~zeros(2, 5, dtype=torch.bool),
            "embed_weight": zeros(VOCAB, 4),
            "queries": zeros(16, 4),
        }
    return {
        "states": zeros(2, 214, 4),
        "layer": 0,
        "levels": [zeros(2, 3, 64, 4) for _ in range(3)],
        "camera_valid": zeros(2, 3, dtype=torch.bool),
    }


def _set(name, change, key=None):
    def apply(arguments):
        target = arguments if key is None else arguments[key]
        target[name] = change(target[name])

    return apply


def _to(**kwargs):
    return lambda x: x.to(**kwargs)


def _shaped(*shape):
    return lambda x: x.new_zeros(shape)


def _with_token(token):
    def change(x):
        x = x.clone()
        x[1, 2] = token
        return x

    return change


def _empty_batch(arguments):
    for name, x in arguments.items():
        if name not in ("embed_weight", "queries", "layer"):
            arguments[name] = [v[:0] for v in x] if name == "levels" else x[:0]


def _weight(name, change):
    return _set(name, change, key="weights")


def _last_level(change):
    return _set(2, change, key="levels")


REJECTED = {
    prefix_queries: {
        "missing name": lambda a: a["weights"].pop("future_video_align_embs"),
        "table rows": _weight("depth_align_embs", _shaped(255, 4)),
        "empty table": _weight("depth_align_embs", _shaped(256, 0)),
        "weight shape": _weight("future_shared_task_proj.weight", _shaped(4, 4)),
        "bias shape": _weight("current_shared_task_proj.bias", _shaped(8)),
        "table dtype": _weight("current_video_align_embs", _to(dtype=torch.float32)),
        "bias dtype": _weight("future_shared_task_proj.bias", _to(dtype=torch.float32)),
        "device": _weight("future_depth_align_embs", _to(device="meta")),
        "gradient": _weight("current_shared_task_proj.weight", torch.Tensor.requires_grad_),
    },
    embed_prefix: {
        "cameras": _set("image_states", _shaped(2, 2, 64, 4)),
        "image dtype": _set("image_states", _to(dtype=torch.float32)),
        "empty batch": _empty_batch,
        "camera dtype": _set("camera_valid", _to(dtype=torch.long)),
        "camera shape": _set("camera_valid", lambda x: x[:1]),
        "camera device": _set("camera_valid", _to(device="meta")),
        "ID dtype": _set("text_ids", _to(dtype=torch.int32)),
        "ID shape": _set("text_ids", lambda x: x[0]),
        "no text": lambda a: a.update(
            text_ids=a["text_ids"][:, :0], text_valid=a["text_valid"][:, :0]
        ),
        "text mask dtype": _set("text_valid", _to(dtype=torch.long)),
        "text mask length": _set("text_valid", lambda x: x[:, :4]),
        "table dtype": _set("embed_weight", _to(dtype=torch.float32)),
        "table width": _set("embed_weight", _shaped(VOCAB, 8)),
        "table without the boundary tokens": _set("embed_weight", _shaped(151_653, 4)),
        "query shape": _set("queries", lambda x: x[:8]),
        "negative ID": _set("text_ids", _with_token(-1)),
        "ID past the table": _set("text_ids", _with_token(VOCAB)),
        "vision start in text": _set("text_ids", _with_token(151_652)),
        "vision end in text": _set("text_ids", _with_token(151_653)),
        "image token in text": _set("text_ids", _with_token(151_655)),
        "image gradient": _set("image_states", torch.Tensor.requires_grad_),
        "table gradient": _set("embed_weight", torch.Tensor.requires_grad_),
        "query gradient": _set("queries", torch.Tensor.requires_grad_),
    },
    add_vision_features: {
        "layer -1": _set("layer", lambda _: -1),
        "layer 36": _set("layer", lambda _: 36),
        "layer True": _set("layer", lambda _: True),
        "two levels": _set("levels", lambda x: x[:2]),
        "four levels": _set("levels", lambda x: x + x[:1]),
        "level dtype": _last_level(_to(dtype=torch.float32)),
        "level shape": _last_level(lambda x: x[:, :2]),
        "level device": _last_level(_to(device="meta")),
        "state dtype": _set("states", _to(dtype=torch.float32)),
        "short sequence": _set("states", lambda x: x[:, :213]),
        "state width": _set("states", _shaped(2, 214, 8)),
        "empty batch": _empty_batch,
        "camera dtype": _set("camera_valid", _to(dtype=torch.long)),
        "state gradient": _set("states", torch.Tensor.requires_grad_),
        "level gradient": _last_level(torch.Tensor.requires_grad_),
    },
}


@pytest.mark.parametrize(
    "function, case", [(f, case) for f, cases in REJECTED.items() for case in cases]
)
def test_rejects(function, case):
    arguments = _arguments(function)
    REJECTED[function][case](arguments)
    with pytest.raises(ValueError, match=f"^{function.__name__}: "):
        function(**arguments)
    # The same call without the fault, or without gradients, passes every check of this module.
    if "gradient" in case:
        context = torch.no_grad()
    else:
        context, arguments = torch.enable_grad(), _arguments(function)
    with context:
        if function is prefix_queries:
            with pytest.raises(ValueError, match="^token_linear"):
                function(**arguments)
        else:
            function(**arguments)
