# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS

import pytest
import torch

from rl_engine.integrations.orchestrators.vime.providers import muse_glimmer as muse


def args():
    return NS(
        custom_model_provider_path=muse.MODEL,
        linear_logp_provider=muse.SCORER,
        linear_logp_provider_mode="strict",
        megatron_to_hf_mode="bridge",
        vocab_size=202048,
        padded_vocab_size=202752,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        tensor_model_parallel_size=2,
        bf16=True,
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("linear_logp_provider", None),
        ("linear_logp_provider", "other.provider"),
        ("custom_model_provider_path", None),
        ("linear_logp_provider_mode", "auto"),
        ("tensor_model_parallel_size", 3),
        ("context_parallel_size", 2),
        ("sequence_parallel", True),
        ("padded_vocab_size", 202048),
        ("entropy_coef", 0.1),
        ("rollout_temperature", 0.9),
        ("speculative_decoding", True),
        ("merge_lora", True),
    ],
)
def test_fail_closed(field, value):
    config = args()
    muse.check_args(config)
    setattr(config, field, value)
    with pytest.raises(ValueError):
        muse.check_args(config)


def request():
    group = None
    rt = NS(
        tp=1,
        rank=0,
        comm=None,
        group=group,
        checkpoint="synthetic",
        backend="triton",
        layout=NS(kv_heads=2, copies=1, provenance=lambda: {}),
        rope_hash="test",
    )
    weight = torch.tensor([0.2, 0.3], requires_grad=True)
    ids = torch.tensor([14, 0])
    ctx = NS(
        runtime=rt,
        hidden=weight,
        projection=NS(weight=weight, bias=None),
        vocab_partition=NS(real_size=202048, padded_size=202752, local_size=202752, local_start=0),
        logits=torch.zeros(2, 1).expand(2, 202752),
        logp=weight.square(),
        targets=ids,
    )
    return NS(
        context=ctx,
        token_layout=NS(world_size=1, rank=0, layout="single"),
        tensor_parallel_group=group,
        temperature=1,
        with_entropy_grad=False,
        with_entropy=False,
        logits=ctx.logits,
        target_ids=ids.clone(),
        log_prob_keep_mask=None,
    )


def test_loss_and_provenance():
    req = request()
    result = muse.linear_logp_provider(req)
    assert result.logp.shape == (2, 1) and result.entropy is None
    assert result.provenance["actual_backend"] == result.backend_id
    assert result.provenance["canonical_tp"] == 8 and not result.provenance["fallback"]
    result.logp.sum().backward()
    assert torch.equal(req.context.hidden.grad, 2 * req.context.hidden)


def test_reject_inconsistent_context():
    req = request()
    req.target_ids[0] += 1
    with pytest.raises(ValueError, match="target"):
        muse.linear_logp_provider(req)
    req = request()
    req.context.logp = req.context.logp.detach()
    with pytest.raises(RuntimeError, match="detached"):
        muse.linear_logp_provider(req)
    req.context = None
    with pytest.raises(ValueError, match="context"):
        muse.linear_logp_provider(req)


def test_metric_does_not_mutate_logits_or_accept_stale_context():
    req = request()
    req.with_entropy = True
    req.context.lse = torch.full((2,), 12.0)
    req.logits = req.context.logits = req.logits.contiguous()
    result = muse.linear_logp_provider(req)
    assert result.entropy.shape == (2,) and torch.isfinite(result.entropy).all()
    assert req.logits.count_nonzero() == 0
    req.logits = req.logits + 1
    with pytest.raises(ValueError, match="stale"):
        muse.linear_logp_provider(req)


def test_model_script_selects_both_providers():
    import subprocess
    from pathlib import Path

    path = Path("configs/integrations/orchestrators/vime/muse_glimmer/model.sh")
    values = subprocess.check_output(
        ["bash", "-ec", 'source "$1"; printf "%s\\n" "${MODEL_ARGS[@]}"', "_", str(path)],
        text=True,
    ).splitlines()
    for key, expected in (
        ("--custom-model-provider-path", muse.MODEL),
        ("--linear-logp-provider", muse.SCORER),
        ("--linear-logp-provider-mode", "strict"),
        ("--padded-vocab-size", "202752"),
    ):
        assert values.count(key) == 1 and values[values.index(key) + 1] == expected
