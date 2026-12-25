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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (Triton kernel)")
def test_batched_checksums_equal_the_chunked_definition():
    """tensor_checksums gives tensor_checksum's (s1, s2, s3) exactly: more than one CHUNK of words, extreme
    words, FP32 / BF16 / int8, an odd BF16 count (tail bytes), an odd storage offset and a CPU tensor."""
    from rl_engine.integrations.orchestrators.miles import fwd_bwd_identity as fbi

    g = torch.Generator().manual_seed(7)
    big = torch.randint(-(2**31), 2**31, (fbi.CHUNK + 12345,), generator=g, dtype=torch.int64).to(torch.int32)
    flat = torch.randn(4097, generator=g).to(torch.bfloat16).cuda()
    tensors = [
        big.cuda(),
        torch.full((3 * 2048 + 5,), -1, dtype=torch.int32, device="cuda"),  # every word 0xFFFFFFFF
        torch.full((777,), 2**31 - 1, dtype=torch.int32, device="cuda"),
        torch.randn(512, 6656, generator=g).cuda(),
        torch.randn(19, 33, generator=g).to(torch.bfloat16).cuda(),
        torch.randint(-128, 128, (1001,), generator=g, dtype=torch.int8).cuda(),
        torch.randn(5, generator=g).to(torch.bfloat16).cuda(),  # 10 bytes: 2 words + 2 tail bytes
        flat[1:4001],  # odd 2-byte offset: hashed from a copy
        torch.randn(64, generator=g),
    ]
    got = fbi.tensor_checksums(tensors)
    for t, s in zip(tensors, got, strict=True):
        want = fbi.tensor_checksum(t)
        assert torch.equal(s.cpu(), want.cpu()), (t.dtype, tuple(t.shape))
    named = [(f"t{i}", t) for i, t in enumerate(tensors)]
    assert fbi.checksum_digest(named) == fbi.checksum_digest(list(reversed(named)))
