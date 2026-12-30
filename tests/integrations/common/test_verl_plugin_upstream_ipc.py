# SPDX-License-Identifier: Apache-2.0
"""Optional real upstream ZMQ/SHM test. This is not GPU/HIP IPC evidence."""

import ast
import asyncio
import hashlib
import importlib.util
import os
import sys
import types
from pathlib import Path
from uuid import uuid4

import pytest
import torch
import torch.multiprocessing as mp


def transport(root):
    path = Path(root) / "verl/workers/rollout/vllm_rollout/bucketed_weight_transfer.py"
    spec = importlib.util.spec_from_file_location("_rlk_real_bucket", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Execute the actual transport on CPU/SHM. Device services are CPU doubles.
    module.get_torch_device = lambda: types.SimpleNamespace(
        synchronize=lambda: None, empty_cache=lambda: None
    )
    module.is_support_ipc = lambda: False
    if sys.platform == "darwin":
        # macOS allows only 31-byte POSIX SHM names; Linux production names are
        # longer. Adapt only the OS naming service, preserving real SHM storage.
        original = module.shared_memory.SharedMemory

        def shared_memory(name, **kwargs):
            return original(name="rlk_" + hashlib.sha256(name.encode()).hexdigest()[:20], **kwargs)

        module.shared_memory = types.SimpleNamespace(SharedMemory=shared_memory)
    utils = types.ModuleType("verl.workers.rollout.utils")
    source = (Path(root) / "verl/workers/rollout/utils.py").read_text()
    node = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.AsyncFunctionDef) and n.name == "ensure_async_iterator"
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), utils.__dict__)
    sys.modules[utils.__name__] = utils
    return module


def ipc_worker(rank, root, handle, output):
    from rl_engine.integrations.orchestrators.verl.weight_protocol import WeightTransaction
    from tests.integrations.common.test_verl_plugin_weights import CHECKPOINT, Wrapper, stream

    module = transport(root)
    weights = {
        "embed.weight": torch.full((256, 768), 0.25),
        "head.weight": torch.full((256, 768), 0.5),
        "norm.weight": torch.ones(2),
    }
    if rank == 0:
        sender = module.BucketedWeightSender(handle, bucket_size_mb=1, use_shm=True)
        asyncio.run(sender.async_send_weights(iter(stream(weights))))
        assert sender.buffer is None and sender.shm is None and sender.socket is None
    else:
        wrapper = Wrapper()
        wrapper.model.embed_tokens = torch.nn.Linear(768, 256, bias=False)
        wrapper.lm_head = torch.nn.Linear(768, 256, bias=False)
        transaction = WeightTransaction(wrapper, checkpoint=CHECKPOINT, version=1)
        receiver = module.BucketedWeightReceiver(handle, device=torch.device("cpu"), use_shm=True)
        buckets = []

        def consume(weights, is_last):
            buckets.append(is_last)
            transaction.consume(weights, is_last)

        receiver.receive_weights(consume)
        assert transaction.ended and buckets == [False, True]
        assert receiver.buffer is None and receiver.shm is None and receiver.socket is None
        assert torch.equal(wrapper.lm_head.weight, weights["head.weight"])
        Path(output).write_text("upstream CPU ZMQ/SHM: two buckets, real readback, cleanup PASS\n")


@pytest.mark.skipif(
    not os.environ.get("RLK_VERL_CHECKOUT"), reason="optional pinned upstream checkout"
)
def test_actual_upstream_bucket_lifecycle(tmp_path):
    root = os.environ["RLK_VERL_CHECKOUT"]
    handle = "ipc:///tmp/rlk-plugin-" + uuid4().hex + ".sock"
    output = tmp_path / "ipc.txt"
    mp.spawn(ipc_worker, args=(root, handle, str(output)), nprocs=2, join=True)
    assert "PASS" in output.read_text()
