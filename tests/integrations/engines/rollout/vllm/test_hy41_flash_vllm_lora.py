# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""vLLM's real Hy4.1-flash model and LoRA manager on the F4 fixture, without a GPU.

The model is built and loaded on the CPU, so loading, naming, slicing and slots are vLLM's
own; its attention and MoE kernels are not run (``test_hy41_flash_gpu.py`` runs them on
a GPU). Needs a vLLM that has ``hy_v4_flash``; skipped otherwise.
"""

import tempfile
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

pytest.importorskip("vllm.models.hy_v4_flash", reason="needs a vLLM with hy_v4_flash")

from vllm.lora.layers import FusedMoEWithLoRA  # noqa: E402
from vllm.lora.punica_wrapper.punica_cpu import PunicaWrapperCPU  # noqa: E402
from vllm.lora.request import LoRARequest  # noqa: E402
from vllm.lora.worker_manager import LRUCacheWorkerLoRAManager  # noqa: E402

from rl_engine.integrations.hy41_flash import prefix_cache, vllm_lora, vllm_model  # noqa: E402
from rl_engine.integrations.hy41_flash.lora_targets import (  # noqa: E402
    FlashLoraLayout,
    LoraTargetError,
)
from rl_engine.integrations.hy41_flash.rollout_logprobs import LogprobLedger  # noqa: E402
from rl_engine.integrations.hy41_flash.vllm_worker import Hy41FlashWorkerExtension  # noqa: E402
from tests.helpers import hy41_flash_fixture as fixture  # noqa: E402

pytestmark = pytest.mark.unit

GROUPS = fixture.target_groups()
TARGETS = FlashLoraLayout.from_config(fixture.TEXT_CONFIG).targets()


class _CudaOnCpu(TorchFunctionMode):
    """Put tensors vLLM asks for on ``cuda`` or in pinned memory on the CPU."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func is torch.Tensor.pin_memory:
            return args[0]
        kwargs.pop("pin_memory", None)
        if "cuda" in str(kwargs.get("device", "")):
            kwargs["device"] = "cpu"
        moved = (isinstance(a, (str, torch.device)) and str(a).startswith("cuda") for a in args)
        return func(*("cpu" if m else a for a, m in zip(args, moved)), **kwargs)


@pytest.fixture(scope="module")
def engine():
    """``build(vl, manager=None) -> (model, worker LoRA manager)`` with vLLM's own loader."""
    import vllm.v1.worker.gpu.model_runner as runner
    import vllm.v1.worker.lora_model_runner_mixin as lora_mixin
    from vllm import ModelRegistry
    from vllm.config import set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import get_model_loader
    from vllm.v1.worker.workspace import init_workspace_manager

    patches = [
        mock.patch("torch.cuda.Event", mock.MagicMock()),
        mock.patch("torch.cuda.Stream", mock.MagicMock()),
        mock.patch(
            "vllm.platforms.cuda.CudaPlatformBase.num_compute_units",
            classmethod(lambda cls, device_id=0: 148),
        ),
        mock.patch.dict(ModelRegistry.models),
        mock.patch.object(runner, "Sampler", runner.Sampler),
        mock.patch.object(
            lora_mixin, "LRUCacheWorkerLoRAManager", lora_mixin.LRUCacheWorkerLoRAManager
        ),
    ]
    cpu = torch.device("cpu")
    with tempfile.TemporaryDirectory() as tmp, _CudaOnCpu():
        for patch in patches:
            patch.start()
        vllm_model.register()
        init_workspace_manager(cpu)
        init_distributed_environment(1, 0, f"file://{tmp}/dist", 0, "gloo")
        built = {}

        def build(vl: bool = False, manager=None):
            key = (vl, manager)
            if key in built:
                return built[key]
            args = EngineArgs(
                model=str(fixture.write_checkpoint(f"{tmp}/{'vl' if vl else 'text'}", vl=vl)),
                skip_tokenizer_init=True,
                language_model_only=vl,
                enable_lora=True,
                max_lora_rank=8,
                max_loras=1,
                max_cpu_loras=2,
                dtype="bfloat16",
                max_model_len=4096,
                enforce_eager=True,
            )
            config = args.create_engine_config()
            config.device_config.device = cpu
            with set_current_vllm_config(config):
                if not built:
                    initialize_model_parallel(1, 1)
                loader = get_model_loader(config.load_config)
                model = loader.load_model(vllm_config=config, model_config=config.model_config)
                cls = manager or lora_mixin.LRUCacheWorkerLoRAManager
                worker = cls(config, cpu, model.embedding_modules)
                model = worker.create_lora_manager(model, config)
            built[key] = (model, worker)
            return built[key]

        yield build
        cleanup_dist_env_and_memory()
        for patch in reversed(patches):
            patch.stop()


_next_id = iter(range(1, 10_000))


def _request(tmp_path, names, **kw):
    return LoRARequest("a", next(_next_id), str(fixture.write_adapter(tmp_path, names, **kw)))


def _edit_adapter(request, edit):
    from safetensors.torch import load_file, save_file

    path = f"{request.lora_path}/adapter_model.safetensors"
    tensors = load_file(path)
    edit(tensors)
    save_file({k: v.contiguous().clone() for k, v in tensors.items()}, path)


@pytest.mark.parametrize("vl", [False, True], ids=["text", "vl"])
def test_architecture_resolves_and_wraps_every_target(engine, vl):
    model, worker = engine(vl)
    text = model.language_model if vl else model
    assert type(text) is vllm_model.RlkHYV4FlashForCausalLM
    assert (type(model) is vllm_model.RlkHYV4FlashVLForConditionalGeneration) == vl
    assert type(worker) is vllm_lora.Hy41WorkerLoRAManager
    modules = worker._adapter_manager.modules
    assert {model.rlk_lora_root + t.module for t in TARGETS.values()} <= set(modules)
    up = modules[f"{model.rlk_lora_root}model.layers.1.mlp.routed_expert_up_proj"]
    assert type(up) is vllm_lora.LatentUpProjectionWithLoRA
    assert up.reduce_commutative is True
    extension = Hy41FlashWorkerExtension()
    extension.model_runner = SimpleNamespace(get_model=lambda: model)
    assert extension.rlk_model_layout() == (type(model).__name__, 0, 32)


@pytest.mark.parametrize("vl", [False, True], ids=["text", "vl"])
@pytest.mark.parametrize("group", GROUPS)
def test_each_target_reaches_its_slice(engine, tmp_path, group, vl):
    """The slot vLLM filled gives the same ``B(Ax)`` as the adapter's own tensors."""
    model, worker = engine(vl)
    names = GROUPS[group]
    request = _request(tmp_path, names)
    assert worker.add_adapter(request)
    manager = worker._adapter_manager
    slot = manager.lora_index_to_id.index(request.lora_int_id)
    tensors = fixture.adapter_tensors(names)
    for name in names[:3]:
        target = TARGETS[name]
        wrapper = manager.modules[model.rlk_lora_root + target.module]
        a, b = (tensors[f"base_model.model.{name}.lora_{x}.weight"].bfloat16() for x in "AB")
        x = torch.randn(5, target.in_features, dtype=torch.bfloat16)
        want = F.linear(F.linear(x, a), b)
        if isinstance(wrapper, FusedMoEWithLoRA):
            index = target.slice_index
            stack, part = ("w2", 0) if index == 1 else ("w13", index // 2)
            got_a = getattr(wrapper, f"{stack}_lora_a_stacked")[part][slot][target.expert]
            got_b = getattr(wrapper, f"{stack}_lora_b_stacked")[part][slot][target.expert]
            got = F.linear(F.linear(x, got_a), got_b)
        else:
            wrapper.punica_wrapper = PunicaWrapperCPU(64, max_batches=1, device="cpu")
            wrapper.punica_wrapper._token_lora_indices[:] = slot
            wrapper.punica_wrapper.indices_len[0] = len(x)
            wrapper.punica_wrapper.is_prefill = False
            total = sum(wrapper.output_slices)
            out = torch.zeros(5, total, dtype=torch.bfloat16)
            wrapper.punica_wrapper.add_lora_linear(
                out, x, wrapper.lora_a_stacked, wrapper.lora_b_stacked, 1.0, wrapper.output_slices
            )
            start = sum(wrapper.output_slices[: target.slice_index or 0])
            got = out[:, start : start + target.out_features]
            others = torch.cat([out[:, :start], out[:, start + target.out_features :]], 1)
            assert not others.any()
        assert want.any()
        torch.testing.assert_close(got, want, rtol=0.05, atol=0.02)
    worker.remove_adapter(request.lora_int_id)


def test_latent_up_projection_adds_the_shared_output(engine, tmp_path):
    """Called as vLLM's MoE runner calls it: ``shared + x W^T + B(Ax)``."""
    model, worker = engine()
    names = GROUPS["routed_expert_up_proj"]
    target = TARGETS[names[0]]
    request = _request(tmp_path, names)
    assert worker.add_adapter(request)
    manager = worker._adapter_manager
    wrapper = manager.modules[target.module]
    moe = model.get_submodule(target.module.rpartition(".")[0])
    runner = moe.experts.base_layer
    assert runner.routed_output_transform is wrapper
    assert runner.routed_output_transform.accumulates_residual
    slot = manager.lora_index_to_id.index(request.lora_int_id)
    x = torch.randn(5, target.in_features, dtype=torch.bfloat16)
    shared = torch.randn(5, target.out_features, dtype=torch.bfloat16)
    base = shared.clone().addmm_(x, wrapper.weight.t())
    tensors = fixture.adapter_tensors(names)
    a, b = (tensors[f"base_model.model.{names[0]}.lora_{k}.weight"].bfloat16() for k in "AB")
    delta = F.linear(F.linear(x, a), b)
    for index, want in ((slot, base + delta), (None, base)):
        punica = wrapper.punica_wrapper = PunicaWrapperCPU(64, max_batches=1, device="cpu")
        punica._token_lora_indices[:] = -1 if index is None else index
        punica.indices_len[0] = len(x)
        punica.is_prefill = False
        if index is None:
            punica.add_lora_linear = lambda output, *args, **kw: output
        got = runner.apply_routed_output_transform(x, residual=shared.clone())
        torch.testing.assert_close(got, want, rtol=0.05, atol=0.02)
    assert delta.any() and torch.equal(got, base)
    worker.remove_adapter(request.lora_int_id)


# ------------------------------------------------------------------ negative
def test_ignored_slice_is_detected(engine, tmp_path):
    _, worker = engine()
    manager = worker._adapter_manager
    names = GROUPS["sparse.kv_a_proj_with_mqa"]
    module = manager.modules[TARGETS[names[0]].module]
    real = type(module).set_lora

    def drop_second_slice(self, index, lora_a, lora_b):
        real(self, index, [lora_a[0], None], [lora_b[0], None])

    request = _request(tmp_path, names)
    with mock.patch.object(type(module), "set_lora", drop_second_slice):
        with pytest.raises(LoraTargetError, match="kv_a_proj: slice 1 is not in the GPU slot"):
            worker.add_adapter(request)
    assert request.lora_int_id not in worker.list_adapters()

    assert worker.add_adapter(request)
    targets = [TARGETS[n] for n in names]
    assert vllm_lora.check_slots(manager, request.lora_int_id, targets) == len(names)
    slot = manager.lora_index_to_id.index(request.lora_int_id)
    module.lora_b_stacked[1][slot, 0, -1, 0] += 1
    with pytest.raises(LoraTargetError, match="slice 1"):
        vllm_lora.check_slots(manager, request.lora_int_id, targets)
    worker.remove_adapter(request.lora_int_id)


def test_ignored_expert_is_detected(engine, tmp_path):
    _, worker = engine()
    manager = worker._adapter_manager
    names = GROUPS["experts.down_proj"]
    request = _request(tmp_path, names)
    assert worker.add_adapter(request)
    slot = manager.lora_index_to_id.index(request.lora_int_id)
    module = manager.modules[TARGETS[names[0]].module]
    module.w2_lora_b_stacked[0][slot][7] = 0
    with pytest.raises(LoraTargetError, match=r"layers.1.mlp.experts: slice 1"):
        vllm_lora.check_slots(manager, request.lora_int_id, [TARGETS[n] for n in names])
    worker.remove_adapter(request.lora_int_id)


def _short_b(tensors):
    key = "base_model.model.model.layers.0.self_attn.kv_a_proj_with_mqa.lora_B.weight"
    tensors[key] = tensors[key][:512]


def _misplaced(tensors):
    for x, shape in (("A", (4, 512)), ("B", (512, 4))):
        tensors[f"base_model.model.model.layers.0.mlp.routed_expert_down_proj.lora_{x}.weight"] = (
            torch.ones(shape)
        )


@pytest.mark.parametrize("edit", [_short_b, _misplaced])
def test_adapter_vllm_would_partly_drop_is_refused(engine, tmp_path, edit):
    names = GROUPS["sparse.kv_a_proj_with_mqa"]
    _, stock = engine(manager=LRUCacheWorkerLoRAManager)
    request = _request(tmp_path, names)
    _edit_adapter(request, edit)
    assert stock.add_adapter(request)  # vLLM alone takes it without an error
    _, worker = engine()
    with pytest.raises(LoraTargetError):
        worker.add_adapter(request)
    assert request.lora_int_id not in worker.list_adapters()


def test_hpc_gate_kernel_is_off_with_lora():
    gate = torch.nn.Module()
    gate.use_hpc_gated_mla = True

    def init(self, *, vllm_config, prefix=""):
        torch.nn.Module.__init__(self)
        self.attn = gate

    base = vllm_model.RlkHYV4FlashForCausalLM.__mro__[1]
    with mock.patch.object(base, "__init__", init), mock.patch.object(vllm_model, "_check_engine"):
        vllm_model.RlkHYV4FlashForCausalLM(vllm_config=SimpleNamespace(lora_config=None))
        assert gate.use_hpc_gated_mla
        vllm_model.RlkHYV4FlashForCausalLM(vllm_config=SimpleNamespace(lora_config=object()))
        assert not gate.use_hpc_gated_mla


def test_vllm_cache_key_needs_the_salt():
    """vLLM's block keys do not see an adapter's content; the salt makes them."""
    from vllm.v1.core.kv_cache_utils import generate_block_hash_extra_keys

    def keys(salt):
        request = SimpleNamespace(
            mm_features=[],
            lora_request=LoRARequest("policy", 1, "/a"),
            cache_salt=salt,
            prompt_embeds=None,
        )
        return generate_block_hash_extra_keys(request, 0, 16, 0)[0]

    old, new = (prefix_cache.adapter_salt(d) for d in ("0" * 64, "1" * 64))
    assert keys(None) == (("lora", "policy", "/a"),)  # nothing about the weights
    assert keys(old) != keys(new)


# ------------------------------------------------------------------ log-prob capture
def test_sampler_ledger():
    from vllm.v1.worker.gpu.sample.sampler import Sampler

    logprobs = torch.tensor([[-0.25, 0.0], [-1.5, 0.0]])
    result = SimpleNamespace(
        sampled_token_ids=torch.tensor([[4], [6]]),
        logprobs_tensors=SimpleNamespace(logprobs=logprobs),
        num_sampled=torch.tensor([1, 1]),
    )
    sampler = object.__new__(vllm_model.ledger_sampler())
    batch = SimpleNamespace(
        req_ids=["x-00000000", "y-00000000"], idx_mapping_np=torch.tensor([1, 0]).numpy()
    )
    with mock.patch.object(Sampler, "__call__", lambda self, logits, input_batch: result):
        assert sampler(torch.zeros(2, 8), batch) is result  # off by default
        sampler.rlk_ledger = LogprobLedger()
        sampler.rlk_lora_state = SimpleNamespace(lora_ids=torch.tensor([0, 5]).numpy())
        assert sampler(torch.zeros(2, 8), batch) is result
        with pytest.raises(TypeError, match="FP32"):
            sampler(torch.zeros(2, 8, dtype=torch.bfloat16), batch)
        with pytest.raises(NotImplementedError):
            sampler(torch.zeros(3, 8), batch)
    entries = sampler.rlk_ledger.entries(["x", "y"])
    assert (entries["x"].token_ids, entries["x"].adapter_id) == ((4,), 5)
    assert entries["y"].logprobs == torch.tensor(-1.5).numpy().tobytes()


def test_ledger_survives_vllm_rpc():
    """The worker's real RPC method, through the encoding vLLM uses between processes."""
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder, UtilityResult

    from rl_engine.integrations.hy41_flash.rollout_logprobs import LogprobLedger, read_ledger

    ledger = LogprobLedger()
    one = torch.tensor([1])
    ledger.append(["x-00000000"], [5], torch.tensor([4]), torch.tensor([-0.1]), one)
    ledger.append(["x-00000000"], [5], torch.tensor([6]), torch.tensor([-1.5]), one)
    worker = Hy41FlashWorkerExtension()
    worker.model_runner = SimpleNamespace(sampler=SimpleNamespace(rlk_ledger=ledger))

    def rpc(method, args=()):
        sent = MsgpackEncoder().encode(UtilityResult([getattr(worker, method)(*args)]))
        return MsgpackDecoder(UtilityResult).decode(sent).result

    got = read_ledger(SimpleNamespace(collective_rpc=rpc), ["x"], drop=False)
    assert got == ledger.entries(["x"])
    assert got["x"].token_ids == (4, 6) and len(got["x"].logprobs) == 8
