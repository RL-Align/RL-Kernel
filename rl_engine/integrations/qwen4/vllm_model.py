# SPDX-License-Identifier: Apache-2.0
"""QW4-48 selected-logprob profile. Decoder arithmetic is still vLLM's."""

from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration
from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState
from vllm.platforms import current_platform
from vllm.v1.worker.gpu_worker import Worker

from .sampler import Qwen4Sampler
from .trace import start_trace


class Qwen4ModelState(Qwen4ExpModelState):
    def custom_sampler(self, sampler):
        return Qwen4Sampler(sampler), None


class RlkQwen4ForConditionalGeneration(Qwen4ExpForConditionalGeneration):
    @staticmethod
    def get_model_state_cls():
        return Qwen4ModelState

    def __init__(self, *, vllm_config, prefix="model"):
        if not current_platform.is_cuda() or vllm_config.speculative_config is not None:
            raise NotImplementedError("Qwen4 logprob plugin requires non-speculative CUDA")
        super().__init__(vllm_config=vllm_config, prefix=prefix)


class Qwen4Worker(Worker):
    """Use with worker_cls for scoped eager traces through collective_rpc."""

    _trace = None

    def qwen4_start_trace(self):
        if not self.model_config.enforce_eager or self.parallel_config.pipeline_parallel_size != 1:
            raise NotImplementedError("Qwen4 tracing requires eager execution and PP=1")
        if self._trace is not None:
            raise RuntimeError("a Qwen4 trace is already active")
        self._trace = start_trace(self.get_model())

    def qwen4_stop_trace(self):
        if self._trace is None:
            raise RuntimeError("no active Qwen4 trace")
        rows, handles = self._trace
        self._trace = None
        for hook in handles:
            hook.remove()
        return rows
