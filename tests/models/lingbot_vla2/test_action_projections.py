# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""LingBot-VLA 2.0 time features and projections against RLinf's lingbot-vla-v2 fork c1a56c59.

The two copied functions are Apache-2.0, from ``lingbotvla/models/vla/lingbot_vla/``. Set
``LINGBOT_VLA`` to a checkout of that commit to compare with its own code as well.
"""

import ast
import hashlib
import math
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.lingbot_vla2 import action_projections
from rl_engine.models.lingbot_vla2.action_projections import (
    action_projection,
    suffix_embeddings,
    time_embedding,
)
from rl_engine.ops.embedding.time_features import time_features
from rl_engine.reference.gemm.token_linear import token_linear_reference_fp32
from rl_engine.validation.common.batch_invariance import bits_equal

pytestmark = pytest.mark.unit
BF16 = torch.bfloat16
CONTRACT = load_contract()
# (in, out) of the fork's nn.Linear layers at widths 55 and 768, not the module's own table.
LAYERS = {
    "state_proj": (55, 768),
    "action_in_proj": (55, 768),
    "action_time_mlp_in": (1536, 768),
    "action_time_mlp_out": (768, 768),
    "action_out_proj": (768, 55),
}
SUFFIX = [name for name in LAYERS if name != "action_out_proj"]
CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None, reason="needs an NVIDIA GPU"
)
DEVICES = ["cpu", pytest.param("cuda", marks=CUDA)]
FORK = "lingbotvla/models/vla/lingbot_vla/"
FORK_SHA256 = {
    "utils.py": "aa8d55137c17a1efa78d3a8124a131ddacf8166b56a2d8802f68bc04b434e747",
    "modeling_lingbot_vla.py": "af6a365f05e4ccd7d2585368412be5d186a3afdabfc6e9eaf0c97e71a51037dc",
}


def create_sinusoidal_pos_embedding(time, dimension, min_period, max_period, device="cpu"):
    """Copy of the fork's function."""
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float32, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def suffix_body(
    layers, state, actions, time_emb, *, order=(0, 1), between=F.silu, after=lambda x: x
):
    """Copy of the body of the fork's ``embed_suffix``; the keywords make the wrong variants."""
    state_emb = layers["state_proj"](state)
    action_emb = layers["action_in_proj"](actions)
    # The fork uses einops.repeat here; einops is not a dependency of this repository.
    time_emb = time_emb[:, None].expand(-1, action_emb.shape[1], -1)
    parts = [action_emb, time_emb]
    joined = torch.cat([parts[i] for i in order], dim=-1)
    joined = between(layers["action_time_mlp_in"](joined))
    tokens = after(layers["action_time_mlp_out"](joined))
    return torch.cat([state_emb[:, None], tokens], dim=1)


def copied_embed_suffix(self, state, noisy_actions, timestep):
    time_emb = create_sinusoidal_pos_embedding(
        timestep, self.config.proj_width, 4e-3, 4.0, device=state.device
    ).type(dtype=state.dtype)
    layers = {name: getattr(self, name) for name in SUFFIX}
    return time_emb, suffix_body(layers, state, noisy_actions, time_emb)


@pytest.fixture(scope="module", params=["copy", "LINGBOT_VLA"])
def fork(request):
    """``(create_sinusoidal_pos_embedding, embed_suffix)`` of the fork."""
    if request.param == "copy":
        return create_sinusoidal_pos_embedding, copied_embed_suffix
    if "LINGBOT_VLA" not in os.environ:
        pytest.skip("LINGBOT_VLA is not set")
    namespace = {"torch": torch, "math": math, "F": F, "Tensor": Tensor}
    namespace["einops"] = pytest.importorskip("einops")
    # The files import much more than these two functions need, so only the functions run.
    for file, function in (
        ("utils.py", "create_sinusoidal_pos_embedding"),
        ("modeling_lingbot_vla.py", "embed_suffix"),
    ):
        source = Path(os.environ["LINGBOT_VLA"], FORK, file).read_bytes()
        assert hashlib.sha256(source).hexdigest() == FORK_SHA256[file], f"{file}: another commit"
        nodes = ast.walk(ast.parse(source))
        (node,) = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == function]
        exec(compile(ast.Module([node], []), file, "exec"), namespace)
    return namespace["create_sinusoidal_pos_embedding"], namespace["embed_suffix"]


class Strict(nn.Linear):
    def __init__(self, name, device):
        super().__init__(*LAYERS[name], device=device, dtype=BF16)
        self.name = name

    def forward(self, x):
        return action_projection(self.name, x, self.weight, self.bias)


def make_layers(device, names=SUFFIX):
    """BF16 layers, strict on CUDA and native on CPU, with the FP32 values they are cast from."""
    gen = torch.Generator(device).manual_seed(6)
    layers, masters = {}, {}
    for name in names:
        width, out = LAYERS[name]
        weight = torch.randn(out, width, device=device, generator=gen) / width**0.5
        bias = torch.randn(out, device=device, generator=gen) * 0.1
        if device == "cpu":
            layer = nn.Linear(width, out, dtype=BF16)
        else:
            layer = Strict(name, device)
        with torch.no_grad():
            layer.weight.copy_(weight)
            layer.bias.copy_(bias)
        layers[name], masters[name] = layer, (weight, bias)
    return layers, masters


def make_inputs(batch, device):
    """State, actions, one FP32 time for each sample, and the expert's hidden states."""
    gen = torch.Generator(device).manual_seed(1539)

    def draw(*shape):
        return torch.randn(*shape, device=device, generator=gen).to(BF16)

    time = torch.rand(batch, device=device, generator=gen) * 0.999 + 0.001
    return draw(batch, 55), draw(batch, 50, 55), time, draw(batch, 50, 768)


@pytest.fixture
def one_cpu_thread():
    # On torch 2.13 a process's first multi-thread sin or cos can be 1.5e-4 off in one thread.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.mark.usefixtures("one_cpu_thread")
@pytest.mark.parametrize("device", DEVICES)
def test_time_embedding(device, fork):
    grid = torch.linspace(1, 0, 11, device=device, dtype=torch.float32)
    times = torch.cat([grid, make_inputs(21, device)[2]])
    expected = fork[0](times, 768, 4e-3, 4.0, device=device)
    assert bits_equal(time_features(times, 768), expected)
    embedding = time_embedding(times)
    assert bits_equal(embedding, expected.to(BF16))
    assert not bits_equal(time_embedding(times.to(BF16).float()), embedding)
    assert not bits_equal(embedding[1], embedding[2])
    for i, time in enumerate(times.split(1)):
        alone = time_embedding(time)
        assert bits_equal(alone[0], embedding[i])
        assert bits_equal(time_embedding(time.expand(4)), alone.expand(4, -1))


def check_reduction_tier(actual, reference, judgment):
    """Reduction tier of the dtype of ``actual``, with both sides scaled to an RMS near 1."""
    scale = 2.0 ** -reference.pow(2).mean().sqrt().log2().round()
    limit = resolve_tolerance(CONTRACT, judgment=judgment, op_class="reduction", dtype=actual.dtype)
    torch.testing.assert_close(
        actual.double() * scale, reference * scale, atol=limit.atol, rtol=limit.rtol
    )


@CUDA
@pytest.mark.parametrize("name", LAYERS)
def test_layers(name):
    from rl_engine.backends.cuda.gemm.token_linear import token_linear

    width, out = LAYERS[name]
    rows = 3200  # 64 samples of 50 actions
    gen = torch.Generator("cuda").manual_seed(width + out)

    def draw(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda", generator=gen) * scale).to(BF16)

    # The output, the input gradient and the weight gradient then have an RMS near 1.
    x = draw(rows, width, scale=(out / (rows * width)) ** 0.25).requires_grad_()
    weight = draw(out, width, scale=(rows / (out * width)) ** 0.25).requires_grad_()
    bias = draw(out).requires_grad_()
    dy = draw(rows, out, scale=(width / (rows * out)) ** 0.25)
    exact = [t.detach().double().requires_grad_() for t in (x, weight, bias)]
    reference = F.linear(*exact)

    y = action_projection(name, x, weight, bias)
    before_rounding = token_linear(x, weight, bias, out_dtype=torch.float32, fixed_tile=True)
    assert bits_equal(y, before_rounding.to(BF16))
    grads = torch.autograd.grad(y, (x, weight, bias), dy)
    expected = torch.autograd.grad(reference, exact, dy.double())
    check_reduction_tier(before_rounding, reference, "forward_accuracy")
    for actual, gold, judgment in [
        (y, reference, "forward_accuracy"),
        *[(g, e, "gradient_accuracy") for g, e in zip(grads, expected, strict=True)],
    ]:
        check_reduction_tier(actual, gold, judgment)
        for wrong in (0.0, 0.5, 1.1):
            with pytest.raises(AssertionError):
                check_reduction_tier(actual * wrong, gold, judgment)
    with pytest.raises(AssertionError):
        check_reduction_tier(
            token_linear(x, weight, fixed_tile=True), reference, "forward_accuracy"
        )


@pytest.mark.usefixtures("one_cpu_thread")
@pytest.mark.parametrize("device", DEVICES)
def test_equals_embed_suffix(device, fork):
    layers, masters = make_layers(device)
    state, actions, time, _ = make_inputs(3, device)
    state.requires_grad_()
    actions.requires_grad_()
    leaves = [state, actions, *[p for layer in layers.values() for p in layer.parameters()]]
    upstream = make_inputs(3, device)[3][:, :1].expand(3, 51, 768)

    ours = suffix_embeddings(state, actions, time_embedding(time), layers)
    model = SimpleNamespace(config=SimpleNamespace(proj_width=768), **layers)
    theirs = fork[1](model, state, actions, time)[1]
    assert bits_equal(ours, theirs)
    grads, expected = (torch.autograd.grad(y, leaves, upstream) for y in (ours, theirs))
    assert len(leaves) == 10 and all(map(bits_equal, grads, expected))

    embedding = time_embedding(time)
    for variant in (
        {"order": (1, 0)},
        {"between": lambda x: x},
        {"between": lambda x: x, "after": F.silu},
    ):
        wrong = suffix_body(layers, state, actions, embedding, **variant)
        assert (wrong[:, 1:] != theirs[:, 1:]).float().mean() > 0.99

    def fp32(fp32_weight=(), fp32_bias=(), fp32_features=False):
        def linear(name, x):
            weight, bias = masters[name]
            if name not in fp32_weight:
                weight = weight.to(BF16)
            if name not in fp32_bias:
                bias = bias.to(BF16)
            return F.linear(x.float(), weight.float(), bias.float()).to(BF16)

        features = time_features(time, 768)
        if not fp32_features:
            features = features.to(BF16)
        return suffix_body({n: partial(linear, n) for n in SUFFIX}, state, actions, features)

    bf16_values = fp32()
    for change in ({"fp32_weight": SUFFIX}, {"fp32_bias": SUFFIX}, {"fp32_features": True}):
        assert not bits_equal(fp32(**change), bf16_values)


def strided(t):
    """The same values with another memory layout."""
    return t.mT.contiguous().mT


@CUDA
def test_chunk_sizes():
    layers = make_layers("cuda", LAYERS)[0]
    state, actions, time, hidden = make_inputs(64, "cuda")
    gen = torch.Generator("cuda").manual_seed(64)
    upstream = [
        torch.randn(64, *shape, device="cuda", generator=gen).to(BF16)
        for shape in ((51, 768), (50, 55))
    ]

    def embed(state, actions, time, hidden, layers=layers):
        suffix = suffix_embeddings(state, actions, time_embedding(time), layers)
        return suffix, layers["action_out_proj"](hidden)

    def run(function, rows, layout):
        inputs = [layout(t[rows]).requires_grad_() for t in (state, actions, hidden)]
        outputs = function(inputs[0], inputs[1], time[rows], inputs[2])
        grads = torch.autograd.grad(outputs, inputs, [dy[rows] for dy in upstream])
        return [*outputs, *grads]

    def differs(function, size, full):
        order = torch.randperm(64, generator=torch.Generator().manual_seed(size))
        chunks = [run(function, rows, strided) for rows in order.split(size)]
        return [not bits_equal(torch.cat(c), f[order]) for c, f in zip(zip(*chunks), full)]

    compiled = torch.compile(embed)
    full, compiled_full = (run(f, slice(None), torch.clone) for f in (embed, compiled))
    assert all(map(bits_equal, compiled_full[:2], full[:2]))
    for grad, eager in zip(compiled_full[2:], full[2:]):
        check_reduction_tier(grad, eager.double(), "gradient_accuracy")
    # Compiled SiLU backward can round to the other BF16 neighbour, so it has its own full batch.
    for function, expected in ((embed, full), (compiled, compiled_full)):
        for size in (1, 2, 4, 8, 16, 64):
            assert not any(differs(function, size, expected)), size
    assert bits_equal(torch.compile(time_embedding)(time), time_embedding(time))

    def adds_chunk_mean(x):
        y = layers["state_proj"](x)
        return y + y.mean(0)

    mixed = partial(embed, layers=dict(layers, state_proj=adds_chunk_mean))
    assert differs(mixed, 1, run(mixed, slice(None), torch.clone))[0]


@CUDA
@pytest.mark.parametrize("name", LAYERS)
def test_native_layer(name, monkeypatch):
    """Ablation A05: one layer is ``nn.Linear``, and the others stay strict."""
    layers = make_layers("cuda", LAYERS)[0]
    native = nn.Linear(*LAYERS[name], device="cuda", dtype=BF16)
    native.load_state_dict(layers[name].state_dict())
    strict = [layer.weight for other, layer in layers.items() if other != name]
    layers[name] = native
    calls, outputs = [], []
    kernel = action_projections.token_linear

    def record(x, weight, bias, **options):
        calls.append((weight, options))
        return kernel(x, weight, bias, **options)

    monkeypatch.setattr(action_projections, "token_linear", record)
    native.register_forward_hook(lambda module, args, y: outputs.append(y))
    state, actions, time, hidden = make_inputs(64, "cuda")

    def run(size):
        outputs.clear()
        for rows in torch.arange(64).split(size):
            suffix_embeddings(state[rows], actions[rows], time_embedding(time[rows]), layers)
            layers["action_out_proj"](hidden[rows])
        return torch.cat(outputs)

    one, sixteen, all_64 = run(1), run(16), run(64)
    assert {id(w) for w, _ in calls} == {id(w) for w in strict}
    assert all(options == {"fixed_tile": True} for _, options in calls)
    print(
        f"native {name}: values differing, chunk 1 against 16: {(one != sixteen).sum().item()}, "
        f"16 against 64: {(sixteen != all_64).sum().item()}, of {one.numel()}"
    )


def project(name, x=None, weight=None, bias=None):
    """``action_projection`` on valid tensors of ``name``, after the given changes."""
    width, out = LAYERS[name]
    tensors = [torch.ones(2, width), torch.ones(out, width), torch.ones(out)]
    changes = (x, weight, bias)
    return action_projection(
        name, *[t.to(BF16) if c is None else c(t.to(BF16)) for t, c in zip(tensors, changes)]
    )


def suffix(names=SUFFIX, result=None, at=SUFFIX, **changes):
    """``suffix_embeddings`` on valid tensors, after the given changes."""
    values = {"state": (2, 55), "actions": (2, 50, 55), "time_emb": (2, 768)}
    values = {key: torch.ones(shape, dtype=BF16) for key, shape in values.items()}
    for key, change in changes.items():
        values[key] = change(values[key])

    def layer(name, x):
        width, out = LAYERS[name]
        y = action_projection(name, x, x.new_ones(out, width).to(BF16), x.new_ones(out).to(BF16))
        return y if result is None or name not in at else result(y)

    layers = {name: partial(layer, name if name in LAYERS else "state_proj") for name in names}
    return suffix_embeddings(**values, layers=layers)


FP32 = torch.Tensor.float


@pytest.mark.parametrize(
    "call, error, match",
    [
        pytest.param(
            partial(project, "state_proj", weight=FP32),
            TypeError,
            "state_proj",
            id="FP32 weight",
        ),
        pytest.param(
            partial(project, "action_in_proj", bias=FP32),
            TypeError,
            "action_in_proj",
            id="FP32 bias",
        ),
        pytest.param(partial(suffix, state=FP32), TypeError, "state_proj", id="FP32 state"),
        pytest.param(partial(suffix, actions=FP32), TypeError, "action_in_proj", id="FP32 actions"),
        pytest.param(
            partial(project, "action_out_proj", x=FP32),
            TypeError,
            "action_out_proj",
            id="FP32 hidden",
        ),
        pytest.param(
            partial(suffix, time_emb=FP32),
            TypeError,
            "suffix_embeddings: time_emb",
            id="FP32 time embedding",
        ),
        pytest.param(
            partial(suffix, result=FP32), TypeError, "state_proj must return", id="FP32 result"
        ),
        pytest.param(
            partial(suffix, result=lambda y: y[..., :64], at=("state_proj", "action_time_mlp_out")),
            ValueError,
            "state_proj must return",
            id="layers of width 64",
        ),
        pytest.param(
            partial(suffix, result=lambda y: y[:, :1], at=("action_in_proj",)),
            ValueError,
            "action_in_proj must return",
            id="one action token",
        ),
        pytest.param(
            partial(suffix, result=lambda y: y[:, :7], at=("action_time_mlp_out",)),
            ValueError,
            "action_time_mlp_out must return",
            id="seven action tokens",
        ),
        pytest.param(
            partial(time_embedding, torch.ones(2, dtype=BF16)),
            TypeError,
            "time_features",
            id="BF16 time",
        ),
        pytest.param(
            partial(project, "action_time_mlp_in", bias=lambda t: None),
            ValueError,
            "action_time_mlp_in",
            id="no bias",
        ),
        pytest.param(
            partial(project, "action_time_mlp_out", weight=lambda t: t.new_ones(768, 1536)),
            ValueError,
            "action_time_mlp_out",
            id="weight of another width",
        ),
        pytest.param(
            partial(project, "state_proj", x=lambda t: t[:, :54]),
            ValueError,
            "state_proj",
            id="input of another width",
        ),
        pytest.param(
            partial(project, "state_proj", x=lambda t: t[0]),
            ValueError,
            "state_proj",
            id="input without rows",
        ),
        pytest.param(
            partial(project, "action_out_proj", bias=lambda t: t[:1]),
            ValueError,
            "action_out_proj",
            id="bias of another width",
        ),
        pytest.param(
            partial(action_projection, "action_proj", None, None, None),
            ValueError,
            "unknown layer 'action_proj'",
            id="unknown layer",
        ),
        pytest.param(
            partial(suffix, names=[*SUFFIX, "time_mlp_in"]),
            ValueError,
            "unknown.*time_mlp_in",
            id="unknown layer in layers",
        ),
        pytest.param(
            partial(suffix, names=SUFFIX[:-1]),
            ValueError,
            "missing.*action_time_mlp_out",
            id="missing layer",
        ),
        pytest.param(
            partial(suffix, actions=lambda t: t[:1]),
            ValueError,
            "suffix_embeddings",
            id="unequal batch of actions",
        ),
        pytest.param(
            partial(suffix, time_emb=lambda t: t[:1]),
            ValueError,
            "suffix_embeddings",
            id="one time for two samples",
        ),
        pytest.param(
            partial(suffix, time_emb=lambda t: t[:, :384]),
            ValueError,
            "suffix_embeddings",
            id="time embedding of another width",
        ),
        pytest.param(
            partial(suffix, state=lambda t: t[:, None]),
            ValueError,
            "suffix_embeddings",
            id="state of rank 3",
        ),
        pytest.param(
            partial(suffix, actions=lambda t: t[:, 0]),
            ValueError,
            "suffix_embeddings",
            id="actions of rank 2",
        ),
    ],
)
def test_rejects(call, error, match, monkeypatch):
    def reference(x, weight, bias, *, fixed_tile):
        return token_linear_reference_fp32(x, weight, bias).to(BF16)

    # The checks come before the kernel, so they also run without a GPU.
    monkeypatch.setattr(action_projections, "token_linear", reference)
    assert suffix().shape == (2, 51, 768) and project("action_out_proj").shape == (2, 55)
    with pytest.raises(error, match=match):
        call()
    assert suffix().shape == (2, 51, 768)
