# SPDX-License-Identifier: Apache-2.0
"""WS1 adapters for Muse-Glimmer F2. Only Q and K are differentiable."""

from rl_engine.reference.rope.qknorm_scaled_rope import (
    qknorm_scaled_rope_fixed_tree_reference,
    qknorm_scaled_rope_fp64_reference,
)


class NativeF2:
    def gold(self, q, k, positions, table):
        # The independent formula reconstructs its angles in FP64.
        return qknorm_scaled_rope_fp64_reference(q, k, positions, is_local=table is not None)

    def __call__(self, q, k, positions, table):
        return qknorm_scaled_rope_fixed_tree_reference(
            q, k, positions, *(table or (None, None)), is_local=table is not None
        )


class _KernelF2:
    backend: str

    def __call__(self, q, k, positions, table):
        from rl_engine.ops.rope.qknorm_scaled_rope import qknorm_scaled_rope

        return qknorm_scaled_rope(
            q,
            k,
            positions,
            *(table or (None, None)),
            is_local=table is not None,
            backend=self.backend,
        )


class CudaF2(_KernelF2):
    backend = "cuda"


class TritonF2(_KernelF2):
    backend = "triton"
