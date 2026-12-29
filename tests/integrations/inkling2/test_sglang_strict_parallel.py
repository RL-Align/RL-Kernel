# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the tensor-parallel SGLang glue (SGLang itself is stubbed)."""

import json
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from rl_engine.integrations.common.inkling2_weight_sync import SGLangPlacement
from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import parallel as P
from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import weights as W
from rl_engine.models.inkling2.strict import TensorParallel
from tests.integrations.inkling2.test_sglang_strict_package import _LOGPROB, _import_logprob


def _parallel(tp=1, rank=0, **changed):
    ranks = {"tp_rank": rank, "attn_tp_rank": rank, "moe_ep_rank": rank}
    sizes = dict.fromkeys(("dp_size", "pp_size", "attn_dp_size", "attn_cp_size"), 1)
    sizes |= {"moe_dp_size": 1, "moe_tp_size": 1, "attn_tp_size": tp, "moe_ep_size": tp}
    fields = {"tp_size": tp, **ranks, **sizes, **changed}
    return SimpleNamespace(tp_group=SimpleNamespace(device_group="the tp group"), **fields)


def _stub_context(monkeypatch, parallel):
    for name in ("sglang", "sglang.srt"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    ctx = ModuleType("sglang.srt.runtime_context")
    ctx.get_parallel = lambda: parallel
    monkeypatch.setitem(sys.modules, ctx.__name__, ctx)


def test_supported_shapes(monkeypatch):
    _stub_context(monkeypatch, _parallel())
    assert P.tensor_parallel() is None
    monkeypatch.setattr(TensorParallel, "from_group", classmethod(lambda cls, g: cls(g, 1, 2)))
    _stub_context(monkeypatch, _parallel(tp=2, rank=1))
    assert P.tensor_parallel() == TensorParallel("the tp group", 1, 2)


@pytest.mark.parametrize(
    "tp, changed, message",
    [
        (1, {"dp_size": 2}, r"tp_size=1 does not support dp_size=2 \(needs 1\)"),
        (1, {"pp_size": 2}, r"pp_size=2 \(needs 1\)"),
        (2, {"attn_dp_size": 2, "attn_tp_size": 1}, "attn_dp_size=2.*attn_tp_size=1"),
        (2, {"attn_cp_size": 2, "attn_tp_size": 1}, "attn_cp_size=2"),
        (2, {"moe_dp_size": 2, "moe_ep_size": 1}, r"moe_dp_size=2.*moe_ep_size=1 \(needs 2\)"),
        (4, {"moe_ep_size": 2, "moe_tp_size": 2}, r"moe_tp_size=2.*moe_ep_size=2 \(needs 4\)"),
        (2, {"moe_ep_rank": 1}, "one rank order"),
    ],
)
def test_unsupported_shapes_are_refused(monkeypatch, tp, changed, message):
    _stub_context(monkeypatch, _parallel(tp=tp, **changed))
    with pytest.raises(RuntimeError, match=message):
        P.tensor_parallel()


class _Model(torch.nn.Module):
    """SGLang's parameters of one rank, and its loader: every tensor whole, narrowed here."""

    def __init__(self, rank, size, vocab=8, width=4, heads=4):
        super().__init__()
        self.rank, self.size = rank, size

        def module(*shape):
            m = torch.nn.Module()
            m.weight = torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16))
            return m

        self.llm = torch.nn.Module()
        self.llm.embed_tokens = module(vocab // size, width)
        self.llm.lm_head = module(vocab // size, width)
        layer = torch.nn.Module()
        layer.attn = torch.nn.Module()
        layer.attn.wo_ud = module(width, heads // size)
        layer.attn.qkvr = module(8, width)
        layer.attn.split_sizes = [2, 1, 1, 1, 2, 1, 0]  # one rank's rows
        self.llm.layers = torch.nn.ModuleList([layer])

    def load_weights(self, weights):
        params = dict(self.named_parameters())
        for checkpoint_name, tensor in weights:
            name, _ = W.sglang_param_name(checkpoint_name)
            dim = 1 if name.endswith("wo_ud.weight") else 0
            params[name].data.copy_(tensor.chunk(self.size, dim=dim)[self.rank])


EMBED, HEAD = "model.llm.embed.weight", "model.llm.unembed.weight"
WO = "model.llm.layers.0.attn.wo_ud.weight"


def _checkpoint(seed):
    g = torch.Generator().manual_seed(seed)
    shapes = {EMBED: (8, 4), HEAD: (8, 4), WO: (4, 4)}
    return {n: torch.randn(s, generator=g).bfloat16() for n, s in shapes.items()}


@pytest.mark.parametrize("size", [2, 4])
def test_whole_tensors_follow_every_load(size):
    for rank in range(size):
        model = _Model(rank, size)
        whole = P.WholeTensors(model, rank, size)
        views = W.SGLangWeightViews(model, whole=whole.buffers, rank=rank, size=size)

        def load(weights, model=model, whole=whole):
            model.load_weights(whole.tee(weights.items()))
            whole.check()

        first = _checkpoint(0)
        with pytest.raises(RuntimeError, match="no whole copy of .*lm_head"):
            load({n: first[n] for n in (EMBED, WO)})
        load(first)
        for name, tensor in first.items():
            assert torch.equal(views.get(name), tensor)
            assert torch.equal(views.expected(name, tensor), tensor)
        # the tables are stored once: SGLang's parameter is a row view of the whole one
        embed = model.llm.embed_tokens.weight
        rows = 8 // size
        assert embed.data_ptr() == views.get(EMBED)[rank * rows].data_ptr()
        # an online update of some tensors; the others may hold anything until theirs arrives
        second = _checkpoint(1)
        whole.buffers["llm.lm_head.weight"].fill_(float("nan"))
        load({n: second[n] for n in (EMBED, WO)})
        assert views.current()  # written in place
        assert torch.equal(views.get(EMBED), second[EMBED])
        assert torch.equal(views.get(WO), second[WO])


def test_whole_tensors_refuse_a_shard_and_a_loader_that_skips():
    model = _Model(1, 2)
    whole = P.WholeTensors(model, 1, 2)
    weights = _checkpoint(0)
    with pytest.raises(ValueError, match="is not the whole"):
        model.load_weights(whole.tee([(EMBED, weights[EMBED][:4])]))
    with pytest.raises(ValueError, match="is not the whole"):
        model.load_weights(whole.tee([(EMBED, weights[EMBED].float())]))
    for _ in whole.tee(weights.items()):  # SGLang's loader never writes its shard
        pass
    with pytest.raises(RuntimeError, match="shard differs from the whole tensor: .*wo_ud"):
        whole.check()


def test_expected_is_the_share_of_one_rank():
    size = 2
    for rank in range(size):
        views = W.SGLangWeightViews(_Model(rank, size), rank=rank, size=size)
        rows = torch.arange(32.0).view(8, 4)
        for name, dim in (
            ("layers.7.attn.wq_du.weight", 0),  # packed into qkvr
            ("layers.7.attn.k_sconv.weight", 0),
            ("layers.7.attn.k_sconv.static_w", 1),
            ("layers.7.attn.q_l2_clip.scale", 0),
            ("layers.9.mlp.w13_weight", 0),
        ):
            got = views.expected("model.llm." + name, rows)
            assert torch.equal(got, rows.chunk(size, dim)[rank]), name
        for name in ("layers.7.mlp_norm.weight", "layers.9.mlp.gate.weight"):
            assert views.expected("model.llm." + name, rows) is rows
    one = W.SGLangWeightViews(_Model(0, 1))
    assert one.expected("model.llm.layers.7.attn.wq_du.weight", rows) is rows


def test_placement_of_a_tp_rank():
    for size in (2, 4):
        for rank in range(size):
            info = [{"role": "target", "tp_rank": rank, "tp_size": size}]
            placed = SGLangPlacement.for_tp_rank(rank, size)
            assert placed == SGLangPlacement.from_parallelism_info(info, ep_size=size)
            assert (placed.moe_tp_size, placed.moe_ep_rank) == (1, rank)


def test_vocabulary_gather_is_off_and_ranks_are_compared(monkeypatch):
    class Processor:
        do_tensor_parallel_all_gather = True
        do_tensor_parallel_all_gather_dp_attn = False

    class Sampler:
        def forward(self, output, *args, **kwargs):
            return torch.tensor([3, 7])

    pool = type("Pool", (), {"write": lambda self, reqs: None})
    logprob = _import_logprob(monkeypatch, Sampler, pool, Processor)
    seen = []
    head = logprob.StrictHead(lambda h: h, lambda h, ids: ids.float(), 12, 4)
    monkeypatch.setitem(logprob._STRICT, "head", None)
    monkeypatch.setitem(logprob._STRICT, "check_ranks", None)
    monkeypatch.setitem(logprob._STRICT, "replay_emit", None)
    with pytest.raises(RuntimeError, match="split over ranks"):
        logprob.swap_logits_processor(Processor(), head)
    data_parallel = Processor()
    data_parallel.do_tensor_parallel_all_gather_dp_attn = True
    with pytest.raises(RuntimeError, match="attention data parallelism"):
        logprob.swap_logits_processor(data_parallel, head, tensor_parallel=True)
    processor = Processor()
    logprob.swap_logits_processor(processor, head, tensor_parallel=True)
    assert type(processor) is logprob.StrictLogitsProcessor
    assert not processor.do_tensor_parallel_all_gather

    recorder = sys.modules[logprob.count_compared.__module__]
    monkeypatch.setattr(recorder, "_COMPARED", {"token_ids": 0, "logprobs": 0})
    logprob.install_sampler_hook()
    output = SimpleNamespace(next_token_logits=None, hidden_states=torch.zeros(2, 4))
    Sampler().forward(output, None, True, None, None, None)
    assert seen == [] and recorder._COMPARED == {"token_ids": 0, "logprobs": 0}
    logprob.set_check_ranks(lambda tensor, what: seen.append((what, tensor.tolist())))
    Sampler().forward(output, None, True, None, None, None)
    assert seen == [
        ("the sampled token ids", [3, 7]),
        ("the returned logprobs", [3.0, 7.0]),
    ]
    assert recorder._COMPARED == {"token_ids": 2, "logprobs": 2}

    def disagree(tensor, what):
        raise RuntimeError(f"tensor-parallel ranks disagree on {what}")

    logprob.set_check_ranks(disagree)
    with pytest.raises(RuntimeError, match="disagree on the sampled token ids"):
        Sampler().forward(output, None, True, None, None, None)
    assert recorder._COMPARED == {"token_ids": 2, "logprobs": 2}  # a failed check is not counted
    sys.modules.pop(_LOGPROB, None)


def test_readback_names_the_rank(tmp_path):
    from rl_engine.integrations.engines.rollout.sglang.inkling2_strict import recorder

    group = {"rank": 1, "size": 2}
    for i, groups in enumerate(({"tp": group}, {})):
        evidence = {"logical_visits": 48, "topology": {"groups": groups}}
        recorder._readback_line(str(tmp_path / str(i)), evidence, rows=3)
        (file,) = (tmp_path / str(i)).iterdir()
        line = json.loads(file.read_text())
        assert line.get("tp") == groups.get("tp")
        assert ("ranks_compared" in line) == ("tp" in groups)
