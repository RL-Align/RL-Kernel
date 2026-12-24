# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from contextlib import ExitStack

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.models.longcat_video_avatar.audio_feature_projection import AudioFeatureProjection
from rl_engine.models.longcat_video_avatar.audio_window_indices import audio_window_indices


def split_reference(windows):
    # Independent indices into four flattened 5-position windows.
    first = windows[:, :1].contiguous()
    rest = windows[:, 1:].unflatten(1, (-1, 4)).flatten(2, 3)
    return first, rest[:, :, [0, 1, 2, 7, 12, 17, 18, 19]]


def test_indexed_projection_inputs():
    features = torch.arange(9 * 5.0).view(9, 5, 1)
    windows = features[audio_window_indices(9, 9)][None]
    model = AudioFeatureProjection(1, 8, 4)
    tokens, layers = run_layers(model, windows)
    assert tokens.shape == (1, 3, 32, 4)
    first, later = layers["proj1"][0], layers["proj1_vf"][0]
    assert torch.equal(first.view(5, 5, 1), features[[0, 0, 0, 1, 2]])
    assert torch.equal(
        later.view(2, 8, 5, 1),
        features[torch.tensor([[0, 0, 1, 2, 3, 4, 5, 6], [3, 4, 5, 6, 7, 8, 8, 8]])],
    )


@pytest.fixture
def projectors():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    blocks = pytest.importorskip("longcat_video.modules.avatar.blocks")
    with torch.random.fork_rng(), torch.autocast("cuda", enabled=False):
        torch.manual_seed(17)
        native = AudioFeatureProjection(32, 64, 32).cuda()
        for layer in (native.proj1, native.proj1_vf, native.proj2, native.proj3):
            gain = 2 if layer in (native.proj2, native.proj3) else 1
            torch.nn.init.normal_(layer.weight, std=(gain / layer.in_features) ** 0.5)
        native.bfloat16()
        official = (
            blocks.AudioProjModel(
                seq_len=5, seq_len_vf=8, blocks=5, channels=32, intermediate_dim=64, output_dim=32
            )
            .cuda()
            .bfloat16()
        )
        official.load_state_dict(native.state_dict())
        yield native, official


def run_layers(model, *args):
    seen = {}

    def record(layer, inputs, output):
        seen[layer] = (inputs[0], output)

    with ExitStack() as hooks:
        for layer in model.children():
            hooks.enter_context(layer.register_forward_hook(record))
        tokens = model(*args)
    return tokens, {name: seen[layer] for name, layer in model.named_children()}


@pytest.mark.parametrize("zero", [False, True])
@torch.no_grad()
def test_tokens_match_reference(projectors, zero):
    model, official = projectors
    features = torch.randn(2, 93, 5, 32, device="cuda")
    if zero:
        features.zero_()
    windows = features[:, audio_window_indices(93, 93)]
    expected, layers = run_layers(official, *split_reference(windows.bfloat16()))
    actual, observed = run_layers(model, windows)
    assert actual.shape == (2, 24, 32, 32)
    assert actual.dtype == expected.dtype == torch.bfloat16
    for name, (x, y) in observed.items():
        ref_x, ref_y = layers[name]
        assert torch.equal(x, ref_x), name
        assert torch.equal(y, ref_y), name
    assert torch.isfinite(actual).all() and torch.equal(actual, expected)
    if not zero:
        assert not torch.equal(model(windows.flip(3)), expected)
        shifted = features[:, audio_window_indices(93, 93, start_frame=1)]
        assert not torch.equal(model(shifted), expected)


def test_layer_gradients(projectors):
    model, official = projectors
    features = torch.randn(2, 9, 5, 32, device="cuda", dtype=torch.bfloat16)
    windows = features[:, audio_window_indices(9, 9)].requires_grad_()
    tokens, layers = run_layers(model, windows)
    official.float()
    contract = load_contract()
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for name, (x, _) in layers.items():
            check_layer(getattr(model, name), getattr(official, name), x, contract)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old

    # Layer replay alone cannot detect a detached path between two layers.
    grads = torch.autograd.grad(tokens, (windows, *model.parameters()), torch.randn_like(tokens))
    for grad in grads:
        assert torch.isfinite(grad).all() and grad.any()


def check_layer(layer, reference, x, contract):
    # Replay each layer at its recorded BF16 input to avoid changing upstream ReLU gates.
    x = x.detach().requires_grad_()
    ref_x = x.float().detach().requires_grad_()
    y, ref_y = layer(x), reference(ref_x)
    dy = torch.randn_like(y)
    grads = torch.autograd.grad(y, (x, *layer.parameters()), dy)
    ref_grads = torch.autograd.grad(ref_y, (ref_x, *reference.parameters()), dy.float())
    for i, (candidate, expected) in enumerate(zip((y, *grads), (ref_y, *ref_grads), strict=True)):
        tol = resolve_tolerance(
            contract,
            judgment="gradient_accuracy" if i else "forward_accuracy",
            op_class="reduction",
            dtype=candidate.dtype,
        )
        torch.testing.assert_close(candidate.float(), expected, atol=tol.atol, rtol=tol.rtol)
