# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""One adapter update on one GPU against FSDP on two GPUs (RFC #1209 row 30)."""

import re
from dataclasses import replace
from functools import partial

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed import fsdp

from rl_engine.models.kandinsky.av_layout import KANDINSKY_LITE_VIDEO_SPEC
from rl_engine.models.kandinsky.evidence import tensor_digest
from rl_engine.models.kandinsky.fsdp_parity import compare_updates, run_update, shard_factors
from rl_engine.models.kandinsky.lora_target_map import LORA_TARGETS, add_lora
from rl_engine.models.kandinsky.objective import StreamInputs, joint_flow_objective
from rl_engine.models.kandinsky.strict_cuda_profile import (
    ensure_deterministic_cublas_workspace,
    strict_cuda_environment,
)

pytestmark = [
    pytest.mark.cuda_only,
    pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two GPUs"),
    pytest.mark.skipif(not hasattr(fsdp, "fully_shard"), reason="needs FSDP2"),
]
WIDTH, LR = 128, 1e-3
SAMPLE_MAP = ((0,), (1,))
SETTINGS = {"lr": LR, "weight_decay": 1e-2, "max_norm": 0.01}


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_query, self.to_key, self.to_value, self.out_layer = (
            nn.Linear(WIDTH, WIDTH) for _ in range(4)
        )

    def forward(self, x, context):
        scores = self.to_query(x) @ self.to_key(context).mT / WIDTH**0.5
        return x + self.out_layer(scores.softmax(dim=-1) @ self.to_value(context))


class PairedBlock(nn.Module):
    """Stands in for the block of row 19 (#1562) until it is merged."""

    def __init__(self):
        super().__init__()
        self.video_attention, self.audio_attention = Attention(), Attention()
        self.va_cross_attention, self.av_cross_attention = Attention(), Attention()

    def forward(self, video, audio):
        video, audio = self.video_attention(video, video), self.audio_attention(audio, audio)
        return self.va_cross_attention(video, audio), self.av_cross_attention(audio, video)


class PairedStack(nn.Module):
    """Two blocks between plain linear layers, all frozen in BF16, with nonzero FP32 factors."""

    def __init__(self):
        super().__init__()
        self.video_in, self.audio_in = nn.Linear(64, WIDTH), nn.Linear(40, WIDTH)
        self.blocks = nn.ModuleList(PairedBlock() for _ in range(2))
        self.video_head, self.audio_head = nn.Linear(WIDTH, 64), nn.Linear(WIDTH, 40)
        self.bfloat16()
        targets = [name for name, _ in self.named_modules() if LORA_TARGETS.fullmatch(name)]
        add_lora(self, targets, rank=8, alpha=8)
        for name, factor in self.named_parameters():
            if "lora_b" in name:
                nn.init.normal_(factor, std=0.02)

    def forward(self, video, audio):
        shape = video.shape
        video = self.video_in(KANDINSKY_LITE_VIDEO_SPEC.patchify_input(video.bfloat16()))
        audio = self.audio_in(audio.bfloat16().mT)
        for block in self.blocks:
            video, audio = block(video, audio)
        return (
            KANDINSKY_LITE_VIDEO_SPEC.unpatchify_output(self.video_head(video), shape),
            self.audio_head(audio).mT,
        )


def sample_loss(model, sample, wrong_scale=1.0):
    """The loss of row 26. Its two samples have other valid lengths."""
    generator = torch.Generator("cuda").manual_seed(sample)
    randn = partial(torch.randn, generator=generator, device="cuda")
    clean = {"video": randn(1, 16, 4, 8, 8), "audio": randn(1, 40, 24)}
    noise = {name: randn(x.shape) for name, x in clean.items()}
    sigma = torch.tensor([0.3 + 0.4 * sample], device="cuda")
    noised = [sigma * noise[name] + (1 - sigma) * clean[name] for name in clean]
    streams = []
    for (name, x), prediction in zip(clean.items(), model(*noised)):
        mask = torch.arange(x.shape[2], device="cuda")[None] < x.shape[2] // (1 + sample)
        streams.append(StreamInputs(x, noise[name], prediction, mask))
    return wrong_scale * joint_flow_objective(sigma, *streams).loss


def run_layout(samples, used=None, wrong_scale=1.0, **settings):
    torch.manual_seed(0)
    model = PairedStack().cuda()
    if dist.is_initialized():
        shard_factors(model.blocks)
    with strict_cuda_environment():
        return run_update(
            model,
            lambda sample: sample_loss(model, sample if used is None else used, wrong_scale),
            samples,
            **{**SETTINGS, **settings},
        )


CASES = {
    "right": lambda rank: run_layout([rank]),
    "repeated": lambda rank: run_layout([rank]),
    "swapped": lambda rank: run_layout([1 - rank]),
    "sample 0 twice": lambda rank: run_layout([rank], used=0),
    "sum of losses": lambda rank: run_layout([rank], wrong_scale=2.0),
    "no clipping": lambda rank: run_layout([rank], max_norm=1e9),
    "no weight decay": lambda rank: run_layout([rank], weight_decay=0.0),
}


def run_rank(rank, path):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", (path / "nccl_init").as_uri(), rank=rank, world_size=2)
    torch.save({name: case(rank) for name, case in CASES.items()}, path / f"{rank}.pt")
    dist.destroy_process_group()


@pytest.fixture(scope="module")
def layouts(tmp_path_factory):
    """The update on one GPU, and those of ``CASES`` as each of the two ranks has them."""
    ensure_deterministic_cublas_workspace()
    path = tmp_path_factory.mktemp("ranks")
    mp.spawn(run_rank, (path,), nprocs=2)
    ranks = [torch.load(path / f"{rank}.pt", weights_only=False) for rank in range(2)]
    return run_layout([0, 1]), ranks


def digests(update):
    matrices = {
        (field, name): tensor_digest(tensor, layout="OI")
        for field in ("gradients", "clipped", "changes")
        for name, tensor in getattr(update, field).items()
    }
    return {"norm": tensor_digest(update.norm, layout="scalar"), **matrices}


def test_two_gpus(layouts):
    one, ranks = layouts
    assert one.sample_map == ((0, 1),)
    assert len(one.gradients) == 64 and one.norm > SETTINGS["max_norm"]
    for rank in ranks:
        assert compare_updates(rank["right"], one, SAMPLE_MAP, LR) == {}
    # A first AdamW step moves no value by much more than the learning rate.
    assert all(change.abs().max() < 2 * LR for change in one.changes.values())


def test_limits(layouts):
    """A wrong norm, small elements next to their limit, and a zero or infinite reference."""
    expected = replace(
        layouts[0],
        sample_map=SAMPLE_MAP,
        gradients={"factor": torch.tensor([0.005, 1.633])},
        clipped={"factor": torch.zeros(2)},
        changes={"factor": torch.tensor([4.84e-9, LR]), "unmoved": torch.zeros(2)},
    )
    close = replace(
        expected,
        gradients={"factor": torch.tensor([0.0049, 1.633])},
        changes={**expected.changes, "factor": torch.tensor([1.4840048e-8, LR])},
    )
    assert compare_updates(close, expected, SAMPLE_MAP, LR) == {}
    infinite = replace(expected, norm=torch.tensor(torch.inf))
    assert list(compare_updates(close, infinite, SAMPLE_MAP, LR)) == ["norm"]
    actual = replace(
        expected,
        norm=1.01 * expected.norm,
        gradients={"factor": torch.tensor([0.004884029, 1.633])},
        clipped={"factor": torch.tensor([0, 1e-9])},
        changes={
            "factor": torch.tensor([4.84e-9, 1.01 * LR]),
            "unmoved": torch.tensor([0, 1e-9]),
        },
    )
    failed = compare_updates(actual, expected, SAMPLE_MAP, LR)
    names = "gradients factor", "clipped factor", "changes factor", "changes unmoved"
    assert list(failed) == ["norm", *names]
    mismatch = failed["changes factor"].first_mismatch
    assert (mismatch.name, mismatch.flat_index) == ("changes factor", 1)


def test_repeats(layouts):
    """Each layout repeats its bits, and both ranks return the same update."""
    one, ranks = layouts
    assert digests(run_layout([0, 1])) == digests(one)
    for update in (ranks[0]["repeated"], ranks[1]["right"], ranks[1]["repeated"]):
        assert digests(update) == digests(ranks[0]["right"])


def test_shared_norm(layouts):
    """One ratio gives every clipped element, whichever rank holds it."""
    one, ranks = layouts
    for update in (one, ranks[0]["right"]):
        clipped, gradients = (
            torch.cat([tensor.ravel() for tensor in tensors.values()])
            for tensors in (update.clipped, update.gradients)
        )
        ratio = (clipped / gradients).nanmedian()
        assert ratio < 1 and torch.equal(clipped, ratio * gradients)


def test_changed_map(layouts):
    """The swapped samples give the same gradients, so only the map shows them."""
    one, ranks = layouts
    message = re.escape("samples of the ranks: ((1,), (0,)), recorded ((0,), (1,))")
    with pytest.raises(ValueError, match=f"^{message}$"):
        compare_updates(ranks[0]["swapped"], one, SAMPLE_MAP, LR)


@pytest.mark.parametrize(
    "case, field",
    [
        ("sample 0 twice", "gradients"),
        ("sum of losses", "gradients"),
        ("no clipping", "clipped"),
        ("no weight decay", "changes"),
    ],
)
def test_wrong_update(layouts, case, field):
    """Every factor fails, not only one of them."""
    one, ranks = layouts
    failed = compare_updates(ranks[0][case], one, SAMPLE_MAP, LR)
    assert {f"{field} {name}" for name in one.gradients} <= set(failed)
