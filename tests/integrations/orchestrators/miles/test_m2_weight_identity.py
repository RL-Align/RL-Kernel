# SPDX-License-Identifier: Apache-2.0
"""The vendored fwd_bwd_identity tracker under FSDP2 (gloo, world 1): no-grad forward, grad forward, backward
and optimizer pre-step see one weight set; an unsharded module attribute is never added to it (M2 run 12-24
21:43Z failed with 2 distinct base digests before the fix)."""

import os

import pytest
import torch
import torch.distributed as dist


@pytest.fixture()
def gloo_world1():
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = "29531"
    dist.init_process_group("gloo", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


def test_fsdp2_weight_identity_clean_and_mutation(gloo_world1):
    from torch.distributed.fsdp import fully_shard

    from rl_engine.integrations.orchestrators.miles import fwd_bwd_identity as fbi

    m = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))
    m[1].weight.requires_grad_(False)
    fully_shard(m[0])
    fully_shard(m)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    t = fbi.WeightIdentityTracker(m, [opt], params_fn=fbi.fsdp2_local_shards(m), every_microbatch=True).attach()
    for step in (1, 2):
        t.begin_step(step)
        with torch.no_grad():
            m(torch.randn(2, 8))
        m(torch.randn(2, 8)).sum().backward()
        opt.step()
        opt.zero_grad()
        r = t.end_step()
        assert r["rlk/wid/ok"] == 1 and r["rlk/wid/n_distinct"] == 1 and r["rlk/optimizer_steps_in_step"] == 1
    # FSDP fills _param_fqn at its lazy init (first forward): the names are the root-prefixed fqns, no extras
    assert sorted(n for n, _ in fbi.fsdp2_local_shards(m)()) == ["0.bias", "0.weight", "1.bias", "1.weight"]
    # a mutation of the frozen base between the no-grad and the grad forward is caught
    t.begin_step(3)
    with torch.no_grad():
        m(torch.randn(2, 8))
        dict(fbi.fsdp2_local_shards(m)())["1.weight"].to_local().add_(1.0)
    m(torch.randn(2, 8)).sum().backward()
    opt.step()
    assert t.end_step()["rlk/wid/ok"] == 0
