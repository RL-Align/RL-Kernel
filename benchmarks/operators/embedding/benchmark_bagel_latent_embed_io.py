# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Benchmark the BAGEL latent bridge with the decoder bypassed."""

import argparse
import math
import statistics
import time
from collections.abc import Callable

import torch
from torch import Tensor

from rl_engine.ops.packing.bagel_latent_io import (
    bagel_latent_backend_id,
    bagel_latent_embed_in,
    bagel_latent_embed_out,
    bagel_latent_pack,
    build_bagel_position_ids,
)
from rl_engine.reference.model_specific.bagel.latent_embed_io import NativeBagelLatentEmbedIO

CASES = ((512, 1), (1024, 1), (512, 3), (1024, 3))


def measure(run: Callable[[], object], warmup: int, iterations: int) -> tuple[float, float]:
    for _ in range(warmup):
        run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    elapsed_ms = []
    for _ in range(iterations):
        start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        elapsed_ms.append((time.perf_counter() - start) * 1000)
    peak_mib = (torch.cuda.max_memory_allocated() - allocated) / 2**20
    return statistics.median(elapsed_ms), peak_mib


def benchmark(
    image_px: int, batch: int, implementation: str, warmup: int, iterations: int
) -> tuple[tuple[float, float], tuple[float, float]]:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(435)
    # Eight pixels per VAE latent cell and two cells per BAGEL patch.
    side = image_px // 16
    tokens = batch * side**2
    grids = [(side, side)] * batch
    dtype = torch.bfloat16
    model = NativeBagelLatentEmbedIO(device=device, dtype=dtype)
    with torch.no_grad():
        for layer in (model.vae2llm, model.fc1, model.fc2, model.llm2vae):
            std = 1 / math.sqrt(layer.in_features)
            layer.weight.copy_(
                torch.randn(layer.weight.shape, device=device, generator=generator) * std
            )
            layer.bias.copy_(
                torch.randn(layer.bias.shape, device=device, generator=generator) * std
            )

    latents = (
        torch.randn((batch, 16, 2 * side, 2 * side), device=device, generator=generator)
        .to(dtype)
        .requires_grad_()
    )
    table = torch.randn((4096, 3584), device=device, generator=generator).to(dtype)
    timesteps = torch.linspace(0, 1, tokens, device=device, dtype=torch.float32)
    ids = build_bagel_position_ids(grids, 64, device=device)
    dy = (torch.randn(latents.shape, device=device, generator=generator) / tokens).to(dtype)

    def native() -> Tensor:
        return model(latents, timesteps, table, ids)

    def strict() -> Tensor:
        packed = bagel_latent_pack(latents).reshape(tokens, 64)
        embedded = bagel_latent_embed_in(
            packed,
            timesteps,
            model.vae2llm.weight,
            model.vae2llm.bias,
            model.fc1.weight,
            model.fc1.bias,
            model.fc2.weight,
            model.fc2.bias,
            table,
            grid_shapes=grids,
        )
        return bagel_latent_embed_out(
            embedded, model.llm2vae.weight, model.llm2vae.bias, grid_shape=(side, side)
        )

    forward = strict if implementation == "strict" else native

    @torch.no_grad()
    def inference() -> Tensor:
        return forward()

    grad_inputs = (latents, *model.parameters())

    def training() -> tuple[Tensor, ...]:
        return torch.autograd.grad(forward(), grad_inputs, dy)

    return measure(inference, warmup, iterations), measure(training, warmup, iterations)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--expected-backend-id", help="Require this resolved BAGEL GEMM profile")
    args = parser.parse_args()
    if args.warmup < 1 or args.iterations < 1:
        parser.error("--warmup and --iterations must be positive")
    if (
        torch.version.hip is not None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability()[0] < 8
    ):
        parser.error("this benchmark requires an NVIDIA CUDA SM80+ GPU")

    backend_id = bagel_latent_backend_id()
    if args.expected_backend_id is not None and backend_id != args.expected_backend_id:
        parser.error(f"expected backend {args.expected_backend_id!r}, resolved {backend_id!r}")
    print(
        f"GPU={torch.cuda.get_device_name()} capability={torch.cuda.get_device_capability()} "
        f"torch={torch.__version__} backend={backend_id} "
        f"warmup={args.warmup} iterations={args.iterations}",
        flush=True,
    )
    results = {}
    # Measure native first, before the strict cuBLASLt route sets process-global flags.
    for implementation in ("native", "strict"):
        for image_px, batch in CASES:
            results[implementation, image_px, batch] = benchmark(
                image_px, batch, implementation, args.warmup, args.iterations
            )

    print("Median synchronized wall time (ms) and peak extra allocated memory (MiB)")
    print("pixels,B,tokens,pass,native_ms,strict_ms,strict/native,native_MiB,strict_MiB")
    for image_px, batch in CASES:
        for mode, native, strict in zip(
            ("forward", "forward+backward"),
            results["native", image_px, batch],
            results["strict", image_px, batch],
            strict=True,
        ):
            native_ms, native_mem = native
            strict_ms, strict_mem = strict
            print(
                f"{image_px},{batch},{batch * (image_px // 16) ** 2},{mode},"
                f"{native_ms:.3f},{strict_ms:.3f},{strict_ms / native_ms:.3f},"
                f"{native_mem:.2f},{strict_mem:.2f}"
            )


if __name__ == "__main__":
    main()
