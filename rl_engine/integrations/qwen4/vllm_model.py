# SPDX-License-Identifier: Apache-2.0
"""QW4-48 eager stable QSA selection and selected-logprob profiles."""

from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration
from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState
from vllm.platforms import current_platform
from vllm.v1.worker.gpu_worker import Worker

from .sampler import Qwen4Sampler
from .trace import start_trace


class Qwen4ModelState(Qwen4ExpModelState):
    def custom_sampler(self, sampler):
        return Qwen4Sampler(sampler), None

    def dummy_sampler_run(self, sampler, hidden_states):
        # The padded QSA warmup can produce non-finite rows. Initialize only
        # the runner's dummy sample buffer and retain both sampler warmup passes.
        hidden_states.zero_()
        return False


class RlkQwen4ForConditionalGeneration(Qwen4ExpForConditionalGeneration):
    @staticmethod
    def get_model_state_cls():
        return Qwen4ModelState

    def __init__(self, *, vllm_config, prefix="model"):
        if not current_platform.is_cuda() or vllm_config.speculative_config is not None:
            raise NotImplementedError("Qwen4 logprob plugin requires non-speculative CUDA")
        super().__init__(vllm_config=vllm_config, prefix=prefix)


class StableQsaQwen4ForConditionalGeneration(RlkQwen4ForConditionalGeneration):
    """Use the same selection order in prefill and decode, leaving KV handling to vLLM."""

    def __init__(self, *, vllm_config, prefix="model"):
        from rl_engine.kernels.ops.cuda.topk import StableTopkCudaOp

        from .qsa import install_stable_qsa

        if (
            not vllm_config.model_config.enforce_eager
            or vllm_config.parallel_config.pipeline_parallel_size != 1
        ):
            raise NotImplementedError("stable QSA needs eager mode and PP=1")
        select = StableTopkCudaOp()
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        install_stable_qsa(self.language_model.model.layers, select)


class TrainingGdnQwen4ForConditionalGeneration(StableQsaQwen4ForConditionalGeneration):
    """Use the training operator for GDN, with stable QSA and sampled scores."""

    def __init__(self, *, vllm_config, prefix="model"):
        from .gdn import install_training_gdn, training_forward

        if vllm_config.scheduler_config.max_num_seqs != 1:
            raise NotImplementedError("training GDN requires max_num_seqs=1")
        run = training_forward()
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        install_training_gdn(self.language_model.model.layers, run)


class SharedQwen4ForConditionalGeneration(TrainingGdnQwen4ForConditionalGeneration):
    """Also share the HC mixers and fixed-order GDN projections."""

    def __init__(self, *, vllm_config, prefix="model"):
        if vllm_config.lora_config is not None or vllm_config.quant_config is not None:
            raise NotImplementedError("shared Qwen4 projections require unquantized base weights")
        try:
            from .projections import install_projections
        except ImportError as error:
            raise NotImplementedError(
                "shared Qwen4 projections require QW4-12 and QW4-13"
            ) from error

        super().__init__(vllm_config=vllm_config, prefix=prefix)
        install_projections(self.language_model.model)


class Qwen4Worker(Worker):
    """Use with worker_cls for scoped eager traces through collective_rpc."""

    _trace = None

    def qwen4_start_trace(self, gate_hash=False):
        if not self.model_config.enforce_eager or self.parallel_config.pipeline_parallel_size != 1:
            raise NotImplementedError("Qwen4 tracing requires eager execution and PP=1")
        if self._trace is not None:
            raise RuntimeError("a Qwen4 trace is already active")
        self._trace = start_trace(self.get_model(), gate_hash=gate_hash)

    def qwen4_stop_trace(self):
        if self._trace is None:
            raise RuntimeError("no active Qwen4 trace")
        rows, handles = self._trace
        self._trace = None
        for hook in handles:
            hook.remove()
        return rows
