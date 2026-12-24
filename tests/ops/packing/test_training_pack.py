# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace

import pytest
import torch

from rl_engine.integrations.engines.train.megatron.adapter import MegatronIntegration
from rl_engine.integrations.engines.train.megatron.operators import _packed_local_sequence_layout
from rl_engine.reference.packing.pack import NativePackOp
from rl_engine.runtime.registry import kernel_registry

DEVICE = os.environ.get("RLK_PACK_DEVICE", "cpu")
if DEVICE == "npu":
    import torch_npu  # noqa: F401


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["empty", "full", "ragged", "zero_width"])
def test_training_roundtrip(dtype, mode):
    tokens = torch.arange(21, device=DEVICE).view(3, 7)
    if mode == "zero_width":
        tokens = tokens[:, :0]
    attention = tokens % 3 != 0
    attention[1] = False
    if mode in ("full", "empty"):
        attention.fill_(mode == "full")
    response = attention & (tokens % 7 >= 3)
    loss = response & (tokens % 2 == 0)
    positions = attention.long().cumsum(-1) - 1
    op = kernel_registry.get_op("training_pack", DEVICE)
    assert op.device_type == DEVICE
    batch = op(tokens, attention, positions, response, loss)
    layout = batch.layout
    expected, cu = NativePackOp()(tokens, attention)
    assert torch.equal(expected, batch.tokens)
    assert torch.equal(cu, layout.cu_seqlens)
    assert torch.equal(batch.tokens, tokens[attention])
    assert torch.equal(layout.indices, attention.flatten().nonzero().flatten())
    assert torch.equal(batch.position_ids, positions[attention])
    assert torch.equal(batch.response_mask, response[attention])
    assert torch.equal(layout.unpack(batch.loss_mask), loss)
    assert torch.equal(layout.inverse()[attention], torch.arange(expected.numel(), device=DEVICE))
    assert (layout.inverse()[~attention] == -1).all()
    if expected.numel():
        params = SimpleNamespace(**layout.thd_kwargs())
        offsets, lengths = _packed_local_sequence_layout(
            params,
            cp_world_size=1,
            local_query_tokens=expected.numel(),
            local_kv_tokens=expected.numel(),
        )
        assert lengths == tuple(i for i in attention.sum(1).tolist() if i)
        assert offsets[-1] == expected.numel()
    else:
        with pytest.raises(ValueError, match="empty"):
            layout.thd_kwargs()
        result = MegatronIntegration.packed_forward(
            None, tokens, attention, positions, response, loss
        )
        assert result[0] is None
    x = torch.randn((*tokens.shape, 10), device=DEVICE, dtype=dtype)[..., ::2].requires_grad_()
    grad = torch.randn_like(x)
    y = layout.unpack(layout.pack(x))
    del layout, batch
    y.backward(grad)
    for actual, source in [(y, x), (x.grad, grad)]:
        ref = source.masked_fill(~attention[..., None], 0)
        assert actual.shape == ref.shape
        if not ref.numel():
            continue
        assert torch.equal(
            actual.detach().cpu().contiguous().view(torch.uint8),
            ref.detach().cpu().contiguous().view(torch.uint8),
        )


def test_invalid_masks_and_repacking():
    t = torch.zeros(2, 7, device=DEVICE, dtype=torch.long)
    with pytest.raises(ValueError, match="padding"):
        kernel_registry.get_op("training_pack", DEVICE)(t, t, t, t, t + 1)
    with pytest.raises(ValueError, match="unpacked"):
        MegatronIntegration.packed_forward(None, t, t, t, t, t, packed_seq_params=object())


def test_recompute_backward_and_next_batch():
    pack = kernel_registry.get_op("training_pack", DEVICE)
    tokens = torch.arange(14, device=DEVICE).view(2, 7)
    positions = tokens % 7
    active = positions < torch.tensor([[4], [6]], device=DEVICE)
    loss = active & (positions >= 2)
    x = torch.nn.Parameter(tokens.float())
    opt = torch.optim.SGD([x], lr=0.25)
    with torch.no_grad():
        rollout = pack(tokens, active, positions, loss, loss)
        old = rollout.layout.unpack(rollout.layout.pack(x).square())
        del rollout
    train = pack(tokens, active, positions, loss, loss)
    pred = train.layout.pack(x).square()
    torch.testing.assert_close(train.layout.unpack(pred), old)
    objective = pred[train.loss_mask].sum()
    del train, pred
    objective.backward()
    opt.step()
    torch.testing.assert_close(x, torch.where(loss, tokens.float() * 0.5, tokens.float()))
    batch = pack(tokens, ~active, positions, ~active, ~active)
    assert torch.equal(batch.tokens, tokens[~active])
