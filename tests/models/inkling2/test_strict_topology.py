# SPDX-License-Identifier: Apache-2.0
"""INK-56 topology guards: unsupported parallel shapes fail at build time."""

from types import SimpleNamespace

import pytest

from rl_engine.models.inkling2.strict import topology as T


def test_trainer_fsdp_and_ep_are_accepted():
    cfg = SimpleNamespace(
        data_parallel_shard_degree=8,
        expert_parallel_degree=8,
        tensor_parallel_degree=1,
        context_parallel_degree=1,
        pipeline_parallel_degree=1,
    )
    sizes = T.check_trainer(cfg, num_experts=128)
    assert sizes["ep"] == 8 and sizes["dp_shard"] == 8 and sizes["tp"] == 1


@pytest.mark.parametrize(
    "field", ["tensor_parallel_degree", "context_parallel_degree", "pipeline_parallel_degree"]
)
def test_trainer_tp_cp_pp_are_refused(field):
    with pytest.raises(T.StrictTopologyError, match="FSDP2 \\+ EP only"):
        T.check_trainer(SimpleNamespace(**{field: 2}))


def test_trainer_short_names_mapping_and_derived_values():
    assert T.check_trainer({"tp": 1, "ep": -1, "dp_shard": -1})["ep"] == -1  # "derive it"
    with pytest.raises(T.StrictTopologyError):
        T.check_trainer({"cp": 2})
    with pytest.raises(T.StrictTopologyError, match="do not divide"):
        T.check_trainer({"ep": 3}, num_experts=128)
    assert T.check_trainer(SimpleNamespace())["tp"] == 1  # nothing reported = 1


def test_rollout_needs_one_engine_per_gpu():
    assert T.check_rollout(tp_size=1) == {"tp": 1, "ep": 1, "pp": 1, "dp_attention": False}
    assert T.check_rollout(tp_size=None)["tp"] == 1
    for kwargs in (
        {"tp_size": 2},
        {"tp_size": 1, "ep_size": 2},
        {"tp_size": 1, "pp_size": 2},
        {"tp_size": 1, "dp_attention": True},
    ):
        with pytest.raises(T.StrictTopologyError, match="one engine per GPU"):
            T.check_rollout(**kwargs)


def test_ep_slices_are_contiguous_and_cover():
    for ep in (1, 2, 4, 8):
        slices = T.ep_slices(128, ep)
        assert [i for s in slices for i in s] == list(range(128))
        assert all(len(s) == 128 // ep for s in slices)
    with pytest.raises(T.StrictTopologyError):
        T.ep_slices(128, 6)
