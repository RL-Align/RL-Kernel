# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from rl_engine.models.inkling2.routing_replay import (
    VisitRouteReplay,
    check_route_rows,
    logical_visit,
    replay_route_weights,
)

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
    ),
]


def _trace(device):
    keys = torch.tensor([20, 5, 99], device=device)
    ids = torch.arange(8, device=device).view(1, 1, 8).expand(3, 48, 8).clone()
    ids = (ids + torch.arange(48, device=device)[None, :, None] * 2) % 128
    ids[1] = (ids[1] + 9) % 128
    return keys, ids


@pytest.mark.parametrize("device", DEVICES)
def test_replay_preserves_visit_and_token_identity(device):
    keys, routes = _trace(device)
    replay = VisitRouteReplay(keys, routes, weight_version="v1")
    wanted = keys[[2, 0, 1]]
    for visit in (6, 18, 30, 47):
        assert torch.equal(
            replay.for_visit(visit, wanted, weight_version="v1"), routes[[2, 0, 1], visit]
        )
    snapshot = routes[0:1, 18].clone()
    routes.zero_()
    assert torch.equal(replay.for_visit(18, keys[:1], weight_version="v1"), snapshot)


@pytest.mark.parametrize("device", DEVICES)
def test_recomputed_weights_and_gradients(device):
    torch.manual_seed(25)
    x = torch.randn(3, 128, device=device, requires_grad=True)
    ids = torch.tensor([[7, 2, 3, 9, 15, 20, 1, 0]], device=device).expand(3, -1)
    y = replay_route_weights(x, ids)
    scores = x.sigmoid().gather(1, ids)
    expected = scores / (scores.sum(-1, keepdim=True) + 1e-20) * 8
    torch.testing.assert_close(y, expected)
    assert torch.equal(y[1:2], replay_route_weights(x[1:2], ids[1:2]))
    g = torch.randn_like(y)
    actual = torch.autograd.grad(y, x, g)[0]
    ref = torch.autograd.grad(expected, x, g)[0]
    torch.testing.assert_close(actual, ref, atol=2e-7, rtol=2e-5)
    mask = torch.ones_like(x, dtype=torch.bool).scatter_(1, ids, False)
    assert torch.count_nonzero(actual[mask]) == 0


def test_invalid_trace_and_stale_version_rejected():
    keys, routes = _trace("cpu")
    with pytest.raises(ValueError, match="48"):
        VisitRouteReplay(keys, routes[:, :24], weight_version="v1")
    replay = VisitRouteReplay(keys, routes, weight_version="v1")
    with pytest.raises(ValueError, match="weight version"):
        replay.for_visit(1, keys, weight_version="v2")
    with pytest.raises(ValueError, match="missing"):
        replay.for_visit(1, torch.tensor([6]), weight_version="v1")
    with pytest.raises(ValueError, match="duplicate expert"):
        replay_route_weights(torch.ones(1, 128), torch.zeros(1, 8, dtype=torch.long))


def test_visit_order_is_the_strict_models():
    from rl_engine.models.inkling2.strict.config import StrictInkling2Config

    config = StrictInkling2Config()
    visits = config.visits()
    assert len(visits) == 48
    for visit in visits:
        assert visit.logical == logical_visit(
            visit.physical,
            visit.pass_index or 0,
            core_start=config.core_start,
            core_end=config.core_end,
            num_passes=config.num_passes,
        )
    for layer, pass_index in ((3, 1), (20, 2), (6, 3), (17, -1)):
        with pytest.raises(ValueError):
            logical_visit(layer, pass_index, core_start=6, core_end=18, num_passes=3)


def test_route_rows_are_complete_or_padding():
    _, rows = _trace("cpu")
    check_route_rows(rows.int())
    check_route_rows(torch.cat([rows, torch.full_like(rows[:2], -1)]))
    half = rows.clone()
    half[1, 20:] = -1
    high = rows.clone()
    high[0, 0, 0] = 128
    for bad, message in [
        (rows[:, :24], "48 logical visits"),
        (rows[..., :4], "48 logical visits"),
        (torch.zeros_like(rows), "duplicate"),
        (half, "outside"),
        (high, "outside"),
        (torch.full_like(rows, -1), "no captured"),
        (rows.float(), "integer"),
    ]:
        with pytest.raises(ValueError, match=message):
            check_route_rows(bad)
