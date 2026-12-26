# SPDX-License-Identifier: Apache-2.0
"""gloo CPU, world 2 and 4 (plan item 23: the 8x run's trainer is TorchTitan FSDP2 DP4).

* FIX_REVIEW M-2: the item-27 guard (``_weight_sums`` = ``muse_strict.position_digest`` through the real
  ``_LayerWeightCheck`` / ``MuseTitanBlock.check_weights``) over a fully_shard'ed unit with a frozen base and
  LoRA factors: the digest taken inside the unit's forward equals the unsharded tensor's on every rank; a
  clean backward passes; a misplaced regather (two rows of one rank's shard swapped between forward and
  backward: every int16/int32 sum unchanged) raises on every rank.
* Items 26-27 at DP-N: each rank runs its global-batch share (64 / world microbatches) with one optimizer
  step per rollout step under the M2 weight-identity tracker; the launcher's ``_one_update_steps`` passes it,
  and fails a rank that steps twice.
"""

import json
import os
import socket
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

GBS = 64


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _int_sums(t):
    flat = t.detach().reshape(-1)
    return int(flat.view(torch.int16).sum(dtype=torch.int64)), int(flat.view(torch.int32).sum(dtype=torch.int64))


def _block_cls():
    from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer import model as tm

    class Block(torch.nn.Module):
        """A strict layer's guard wiring: frozen base + LoRA factors in one FSDP2 unit, the real check."""

        check_weights = tm.MuseTitanBlock.check_weights

        def __init__(self, rows=16, cols=8, r=4):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.index = 0
            self.base = torch.nn.Linear(cols, rows, bias=False)
            self.lora_a = torch.nn.Linear(cols, r, bias=False)
            self.lora_b = torch.nn.Linear(r, rows, bias=False)
            with torch.no_grad():
                for m in (self.base, self.lora_a, self.lora_b):
                    m.weight.copy_(torch.randn(m.weight.shape, generator=g))
            self.base.weight.requires_grad_(False)
            object.__setattr__(self, "_rlk_ctx", SimpleNamespace(guard=tm._WeightGuard()))
            self.forward_digest = None

        def _guarded_tensors(self):
            return [(n, tm._dense(p, n)) for n, p in (("base", self.base.weight), ("lora_a", self.lora_a.weight),
                                                     ("lora_b", self.lora_b.weight))]

        def forward(self, x):
            sums = tm._weight_sums(self._guarded_tensors())
            self.forward_digest = sums.clone()
            x = tm._LayerWeightCheck.apply(x, self.lora_a.weight, self, sums)
            return self.base(x) + self.lora_b(self.lora_a(x))

    return Block


def _worker(rank, world, port, out):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard as _fully_shard

        mesh = init_device_mesh("cpu", (world,))

        def fully_shard(module):
            return _fully_shard(module, mesh=mesh)  # CPU only: never the box's GPUs

        from rl_engine.integrations.engines.train.torchtitan.models.muse_glimmer import model as tm
        from rl_engine.integrations.orchestrators.miles import fwd_bwd_identity as fbi

        res = {}
        Block = _block_cls()
        # --- M-2: position-aware digest across the FSDP2 regather
        blk = Block()
        full = tm._weight_sums(blk._guarded_tensors())
        root = torch.nn.Sequential(blk)
        fully_shard(blk)  # a non-root unit: resharded after forward, regathered for its backward
        fully_shard(root)
        x = torch.randn(3, 8, generator=torch.Generator().manual_seed(1))
        root(x).sum().backward()
        res["clean_equal_full"] = bool(torch.equal(blk.forward_digest, full))
        res["clean_checked"] = blk._rlk_ctx.guard.checked
        res["digest"] = [int(v) for v in blk.forward_digest]
        y = root(x)
        local = blk.base.weight.to_local()
        sums_before = _int_sums(blk.base.weight.full_tensor())
        if rank == 0:
            with torch.no_grad():
                local[[0, 1]] = local[[1, 0]].clone()  # a misplaced regather: same bytes, other rows
        res["int_sums_unchanged"] = _int_sums(blk.base.weight.full_tensor()) == sums_before
        try:
            y.sum().backward()
            res["swap_raised"] = None
        except RuntimeError as exc:
            res["swap_raised"] = "item 27" in str(exc)

        # --- items 26-27: one optimizer update per rollout step at DP = world
        for tag, extra_step_rank in (("good", None), ("bad", world - 1)):
            torch.manual_seed(0)
            m = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 4))
            m[1].weight.requires_grad_(False)
            m[1].bias.requires_grad_(False)
            fully_shard(m[0])
            fully_shard(m)
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
            wid = fbi.WeightIdentityTracker(m, [opt], params_fn=fbi.fsdp2_local_shards(m), rank=rank,
                                            log_dir=os.path.join(out, tag, "weight_identity"),
                                            every_microbatch=False).attach()
            g = torch.Generator().manual_seed(100 + rank)
            for step in (1, 2):
                wid.begin_step(step)
                with torch.no_grad():
                    for _ in range(GBS // world):
                        m(torch.randn(1, 8, generator=g))
                for _ in range(GBS // world):  # this rank's share of the global batch, micro batch 1
                    m(torch.randn(1, 8, generator=g)).sum().backward()
                opt.step()
                if step == 2 and rank == extra_step_rank:
                    opt.step()
                opt.zero_grad()
                wid.end_step()
            wid.detach()
        gathered = [None] * world
        dist.all_gather_object(gathered, res)
        if rank == 0:
            with open(os.path.join(out, "res.json"), "w") as fh:
                json.dump(gathered, fh)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_dp_n_position_digest_and_one_update(tmp_path, world, monkeypatch):
    from rl_engine.integrations.orchestrators.miles.muse_glimmer import launch, recipe

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")  # the spawned ranks see no GPU

    mp.spawn(_worker, args=(world, _free_port(), str(tmp_path)), nprocs=world, join=True)
    res = json.loads((tmp_path / "res.json").read_text())
    assert len(res) == world
    for r in res:
        assert r["clean_equal_full"] and r["clean_checked"] == 1
        assert r["digest"] == res[0]["digest"]  # every rank digests the same regathered bytes
        assert r["int_sums_unchanged"] is True  # the old int16/int32 sums would have passed the swap
        assert r["swap_raised"] is True, r
    lay = recipe.layout(recipe.load_config(None, {"trainer_gpus": world, "rollout_gpus": world}))
    assert lay["trainer_dp"] == world and lay["microbatches_per_dp_rank"] == GBS // world
    good = launch._one_update_steps(tmp_path / "good", steps=2, dp=world, microbatches=lay["global_batch"])
    assert good["problems"] == [], good
    assert all(v["opt"] == {r: 1 for r in range(world)} for v in good["steps"].values())
    assert all(sum(v["fwd"].values()) == GBS for v in good["steps"].values())
    bad = launch._one_update_steps(tmp_path / "bad", steps=2, dp=world, microbatches=lay["global_batch"])
    assert any("optimizer steps per rank" in p and f"{world - 1}: 2" in p for p in bad["problems"]), bad
    # the wrong DP size (a missing rank) is a missing record, not a pass
    short = launch._one_update_steps(tmp_path / "good", steps=2, dp=world + 1, microbatches=lay["global_batch"])
    assert short["problems"], short
