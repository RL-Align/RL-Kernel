# SPDX-License-Identifier: Apache-2.0
"""Actual CPU/Gloo transfers for PP ownership and distinct EP experts."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def transfer_worker(rank, root):
    from rl_engine.integrations.orchestrators.verl.ownership import distributed_export

    dist.init_process_group(
        "gloo",
        init_method=f"file://{root}/rendezvous",
        world_size=4,
        rank=rank,
        timeout=timedelta(seconds=60),
    )
    try:
        pp, ep = divmod(rank, 2)
        state = {
            f"layers.{pp}.attn_norm.weight": torch.tensor([pp + 0.25], dtype=torch.bfloat16),
            f"layers.{pp}.ffn.experts.{ep * 128}.w1.weight": torch.tensor([ep + 0.5]),
        }

        def export():
            return distributed_export(
                state, pp=pp, dp=ep, ep=ep, expert_dp=0, pp_size=2, dense_dp=2, ep_size=2, version=1
            )

        tensors, manifest = export()
        actual = dict(tensors)
        assert set(actual) == set(manifest) and len(actual) == 6
        assert actual["layers.1.attn_norm.weight"].dtype == torch.bfloat16
        assert actual["layers.1.ffn.experts.128.w1.weight"].item() == 1.5
        if rank == 0:
            state["layers.0.attn_norm.weight"].add_(1)
        with pytest.raises(ValueError, match="replicated tensor"):
            export()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU/Gloo")
def test_actual_pp_ep_original_dtype_transfer(tmp_path):
    mp.spawn(transfer_worker, args=(str(tmp_path),), nprocs=4, join=True)
