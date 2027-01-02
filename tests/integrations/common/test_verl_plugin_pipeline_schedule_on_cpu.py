# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the one-microbatch-in-flight PP schedule against Megatron's own 1F1B.

Two PP stages run in two threads with a queue-backed communicator. Each stage
accumulates parameter gradients into ``main_grad`` the way Megatron DDP's backward
hook does (``main_grad.add_(param.grad)``), so the comparison covers the
per-microbatch math, the accumulation order and the finalize call.
"""

import contextlib
import queue
import threading
from types import SimpleNamespace

import pytest
import torch
from megatron.core.pipeline_parallel import schedules
from megatron.core.process_groups_config import ProcessGroupCollection

from rl_engine.integrations.orchestrators.verl import pipeline_schedule
from rl_engine.integrations.orchestrators.verl.pipeline_schedule import (
    forward_backward_one_microbatch_in_flight,
)

HIDDEN = 8
TIMEOUT = 60


class _CpuTorch:
    """``torch`` as seen by the schedules, with the step token counter on the CPU."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def zeros(*args, device=None, **kwargs):
        return torch.zeros(*args, **kwargs)


@pytest.fixture(autouse=True)
def cpu_token_counter(monkeypatch):
    monkeypatch.setattr(schedules, "torch", _CpuTorch())
    monkeypatch.setattr(pipeline_schedule, "torch", _CpuTorch())


class _Group:
    def size(self):
        return 1


class _Communicator:
    """Point-to-point stage link; each call is logged, and grouped calls are logged as such."""

    def __init__(self, stage, config, links, log):
        self.stage, self.config, self.links, self.log = stage, config, links, log
        self.total_stages, self.current_stage = 2, stage
        self.is_pp_first_stage, self.is_pp_last_stage = stage == 0, stage == 1

    def _send(self, direction, tensor):
        self.log.append(("send", direction))
        self.links[direction].put(tensor.detach().clone())

    def _recv(self, direction):
        self.log.append(("recv", direction))
        return self.links[direction].get(timeout=TIMEOUT).requires_grad_()

    def recv_forward(self, shapes, is_first_stage):
        return None if is_first_stage else self._recv("forward")

    def send_forward(self, output, is_last_stage):
        if not is_last_stage:
            self._send("forward", output)

    def recv_backward(self, shapes, is_last_stage):
        return None if is_last_stage else self._recv("backward")

    def send_backward(self, grad, is_first_stage):
        if not is_first_stage:
            self._send("backward", grad)

    def send_forward_recv_backward(self, output, shapes, is_last_stage):
        self.log.append(("grouped", "send_forward_recv_backward"))
        if is_last_stage:
            return None
        self._send("forward", output)
        return self._recv("backward")

    def send_backward_recv_forward(self, grad, shapes, is_first_stage):
        self.log.append(("grouped", "send_backward_recv_forward"))
        if is_first_stage:
            return None
        self._send("backward", grad)
        return self._recv("forward")


class _Stage(torch.nn.Module):
    def __init__(self, stage, weight, events, num_microbatches):
        super().__init__()
        self.stage, self.events = stage, events
        self.pre_process, self.post_process = stage == 0, stage == 1
        self.linear = torch.nn.Linear(HIDDEN, HIDDEN, dtype=torch.float32)
        with torch.no_grad():
            self.linear.weight.copy_(weight[0])
            self.linear.bias.copy_(weight[1])
        self.input_tensor = None
        self.in_flight = self.max_in_flight = 0
        self.main_grads = {name: torch.zeros_like(p) for name, p in self.named_parameters()}
        for name, parameter in self.named_parameters():
            parameter.register_post_accumulate_grad_hook(self._accumulate(name))
        self.config = SimpleNamespace(
            overlap_p2p_comm=False,
            finalize_model_grads_func=self._finalize,
            defer_embedding_wgrad_compute=False,
            timers=None,
            no_sync_func=self._no_sync,
            grad_sync_func=None,
            param_sync_func=None,
            num_microbatches_with_partial_activation_checkpoints=None,
            variable_seq_lengths=True,
            deallocate_pipeline_outputs=False,
            enable_autocast=False,
            calculate_per_token_loss=False,
            num_moe_experts=None,
            mtp_num_layers=None,
            grad_scale_func=lambda loss: loss * 1.0,
            sequence_parallel=False,
        )
        self.num_microbatches = num_microbatches

    def _accumulate(self, name):
        def hook(parameter):
            self.main_grads[name].add_(parameter.grad)  # Megatron DDP backward hook
            parameter.grad = None

        return hook

    @contextlib.contextmanager
    def _no_sync(self):
        self.events.append("no_sync")
        yield
        self.events.append("grad_sync_on")

    def _finalize(self, models, num_tokens, pg_collection, force_all_reduce):
        self.events.append(("finalize", num_tokens, force_all_reduce))

    def set_input_tensor(self, tensors):
        self.input_tensor = tensors[0]

    def forward(self, batch):
        x = batch["x"] if self.pre_process else self.input_tensor
        return self.linear(x).tanh()


def _forward_step(data_iterator, model):
    batch = next(data_iterator)
    index = batch["index"]
    model.events.append(f"F{index}")
    model.in_flight += 1
    model.max_in_flight = max(model.max_in_flight, model.in_flight)
    output = model(batch)

    def backward_seen(grad):
        model.events.append(f"B{index}")
        model.in_flight -= 1
        return grad

    output.register_hook(backward_seen)
    if not model.post_process:
        return output, None

    def loss_func(output_tensor):
        # verl postprocess_micro_batch_func: per-microbatch loss times num_micro_batch, which the
        # schedule divides by num_microbatches.
        loss = (output_tensor.float() * batch["target"]).sum() / batch["tokens"]
        return loss * model.num_microbatches, dict(loss=loss.detach())

    return output, loss_func


def _microbatches(num_microbatches):
    generator = torch.Generator().manual_seed(7)
    rows = []
    for index in range(num_microbatches):
        tokens = 3 + 2 * index  # different lengths per microbatch, as in the actor update
        rows.append(
            dict(
                index=index,
                tokens=tokens,
                x=torch.randn(tokens, 1, HIDDEN, generator=generator),
                target=torch.randn(tokens, 1, HIDDEN, generator=generator),
            )
        )
    return rows


def _weights():
    generator = torch.Generator().manual_seed(11)
    return [
        (torch.randn(HIDDEN, HIDDEN, generator=generator), torch.randn(HIDDEN, generator=generator))
        for _ in (0, 1)
    ]


def _run_pipeline(schedule, num_microbatches):
    weights, rows = _weights(), _microbatches(num_microbatches)
    links = dict(forward=queue.Queue(), backward=queue.Queue())
    stages, results, errors = [], {}, []
    for stage in (0, 1):
        events = []
        model = _Stage(stage, weights[stage], events, num_microbatches)
        communicator = _Communicator(stage, model.config, links, [])
        pg_collection = ProcessGroupCollection()
        pg_collection.tp, pg_collection.cp = _Group(), _Group()
        stages.append((model, communicator, pg_collection))

    def run(stage):
        model, communicator, pg_collection = stages[stage]
        try:
            results[stage] = schedule(
                forward_step_func=_forward_step,
                data_iterator=iter(rows),
                model=[model],
                num_microbatches=num_microbatches,
                seq_length=1,
                micro_batch_size=1,
                forward_only=False,
                p2p_communicator=communicator,
                pg_collection=pg_collection,
            )
        except BaseException as error:  # surfaced in the main thread
            errors.append(error)

    threads = [threading.Thread(target=run, args=(stage,)) for stage in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT)
    assert not any(thread.is_alive() for thread in threads), "pipeline schedule hung"
    if errors:
        raise errors[0]
    return stages, results


def _bits(tensor):
    return tensor.contiguous().view(torch.int32)


@pytest.mark.parametrize("num_microbatches", [1, 2, 5])
def test_gradients_losses_and_finalize_match_megatron_1f1b(num_microbatches):
    reference, reference_out = _run_pipeline(
        schedules.forward_backward_pipelining_without_interleaving, num_microbatches
    )
    ours, ours_out = _run_pipeline(forward_backward_one_microbatch_in_flight, num_microbatches)
    for stage in (0, 1):
        expected, actual = reference[stage][0], ours[stage][0]
        for name, gradient in expected.main_grads.items():
            assert torch.equal(_bits(actual.main_grads[name]), _bits(gradient)), (stage, name)
        assert any(bool(torch.count_nonzero(g)) for g in actual.main_grads.values())
        assert [e for e in actual.events if isinstance(e, tuple)] == [("finalize", None, False)]
    assert [_bits(r["loss"]).tolist() for r in ours_out[1]] == [
        _bits(r["loss"]).tolist() for r in reference_out[1]
    ]
    assert len(ours_out[1]) == num_microbatches and ours_out[0] == reference_out[0] == []


@pytest.mark.parametrize("num_microbatches", [1, 2, 5])
def test_every_stage_holds_one_microbatch_where_1f1b_stage_zero_holds_two(num_microbatches):
    reference, _ = _run_pipeline(
        schedules.forward_backward_pipelining_without_interleaving, num_microbatches
    )
    ours, _ = _run_pipeline(forward_backward_one_microbatch_in_flight, num_microbatches)
    assert reference[0][0].max_in_flight == min(2, num_microbatches)
    assert reference[1][0].max_in_flight == 1
    for stage in (0, 1):
        model = ours[stage][0]
        assert model.max_in_flight == 1
        order = [e for e in model.events if isinstance(e, str) and e[0] in "FB"]
        assert order == [f"{kind}{i}" for i in range(num_microbatches) for kind in "FB"]
        # Megatron's backward (accumulation) order is 0 .. N-1 on every stage as well.
        reference_backward = [
            e for e in reference[stage][0].events if isinstance(e, str) and e[0] == "B"
        ]
        assert [e for e in order if e[0] == "B"] == reference_backward


@pytest.mark.parametrize("num_microbatches", [1, 3])
def test_grad_sync_is_enabled_only_before_the_last_backward(num_microbatches):
    ours, _ = _run_pipeline(forward_backward_one_microbatch_in_flight, num_microbatches)
    for stage in (0, 1):
        events = [e if isinstance(e, str) else e[0] for e in ours[stage][0].events]
        last = num_microbatches - 1
        assert events[0] == "no_sync" and events.count("grad_sync_on") == 1
        assert events.index(f"F{last}") < events.index("grad_sync_on") < events.index(f"B{last}")
        assert events[-1] == "finalize"


def test_each_transfer_is_a_single_send_matched_by_a_single_receive():
    num_microbatches = 4
    ours, _ = _run_pipeline(forward_backward_one_microbatch_in_flight, num_microbatches)
    first, last = ours[0][1].log, ours[1][1].log
    assert not [e for e in first + last if e[0] == "grouped"]
    assert first == [("send", "forward"), ("recv", "backward")] * num_microbatches
    assert last == [("recv", "forward"), ("send", "backward")] * num_microbatches


def test_refuses_forward_only_and_unsupported_megatron_features():
    model = _Stage(0, _weights()[0], [], 1)
    with pytest.raises(ValueError, match="forward-only"):
        forward_backward_one_microbatch_in_flight(
            forward_step_func=_forward_step,
            data_iterator=iter([]),
            model=[model],
            num_microbatches=1,
            seq_length=1,
            micro_batch_size=1,
            forward_only=True,
        )
    model.config.grad_sync_func = lambda parameters: None
    with pytest.raises(ValueError, match="grad_sync_func"):
        forward_backward_one_microbatch_in_flight(
            forward_step_func=_forward_step,
            data_iterator=iter([]),
            model=[model],
            num_microbatches=1,
            seq_length=1,
            micro_batch_size=1,
        )


def _fake_verl_megatron_engine(monkeypatch, getter):
    """verl.workers.engine.megatron.transformer_impl with the module-level schedule getter the hook wraps."""  # noqa: E501
    import sys
    import types

    names = (
        "verl",
        "verl.workers",
        "verl.workers.engine",
        "verl.workers.engine.megatron",
        "verl.workers.engine.megatron.transformer_impl",
    )
    modules = {name: types.ModuleType(name) for name in names}
    for parent, child in zip(names, names[1:]):
        setattr(modules[parent], child.rsplit(".", 1)[1], modules[child])
    modules[names[-1]].get_forward_backward_func = getter
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return modules[names[-1]]


def test_the_hook_selects_the_schedule_only_inside_the_dsv4_actor_scope(monkeypatch):
    from rl_engine.integrations.orchestrators.verl import schedule_hook

    def megatron_schedule(*args, **kwargs):
        return "megatron"

    impl = _fake_verl_megatron_engine(monkeypatch, lambda: megatron_schedule)
    monkeypatch.setattr(
        pipeline_schedule,
        "forward_backward_one_microbatch_in_flight",
        lambda *args, **kwargs: "one microbatch",
    )
    pp2 = SimpleNamespace(pipeline_model_parallel_size=2, rlk_one_microbatch_in_flight=True)
    assert schedule_hook.install_one_microbatch_in_flight(pp2)
    # Another Megatron engine in the same process keeps Megatron's own schedule.
    assert impl.get_forward_backward_func() is megatron_schedule
    with schedule_hook.one_microbatch_in_flight():
        inside = impl.get_forward_backward_func()
        assert inside(forward_only=False) == "one microbatch"
        assert inside(forward_only=True) == "megatron"
        seen = []
        thread = threading.Thread(target=lambda: seen.append(impl.get_forward_backward_func()))
        thread.start()
        thread.join()
        assert seen == [megatron_schedule]
    assert impl.get_forward_backward_func() is megatron_schedule
    wrapped = impl.get_forward_backward_func
    assert (
        schedule_hook.install_one_microbatch_in_flight(pp2)
        and impl.get_forward_backward_func is wrapped
    )


@pytest.mark.parametrize(
    "arch, option, used",
    [
        ("gfx950", None, False),
        ("gfx950", True, True),
        ("gfx942", None, True),
        ("gfx942", False, False),
    ],
)
def test_the_option_overrides_the_default_of_the_gpu(monkeypatch, arch, option, used):
    from rl_engine.integrations.orchestrators.verl import schedule_hook

    _fake_verl_megatron_engine(monkeypatch, lambda: None)
    gpu = SimpleNamespace(gcnArchName=f"{arch}:sramecc+:xnack-")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: gpu)
    pp2 = SimpleNamespace(pipeline_model_parallel_size=2, rlk_one_microbatch_in_flight=option)
    assert schedule_hook.install_one_microbatch_in_flight(pp2) is used


@pytest.mark.parametrize("pipeline, virtual", [(1, None), (2, 2), (4, 3)])
def test_the_hook_leaves_the_layouts_it_does_not_cover_alone(monkeypatch, pipeline, virtual):
    from rl_engine.integrations.orchestrators.verl import schedule_hook

    def getter():
        return None

    impl = _fake_verl_megatron_engine(monkeypatch, getter)
    layout = SimpleNamespace(
        pipeline_model_parallel_size=pipeline, virtual_pipeline_model_parallel_size=virtual
    )
    assert not schedule_hook.install_one_microbatch_in_flight(layout)
    assert impl.get_forward_backward_func is getter
