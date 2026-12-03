# SPDX-License-Identifier: Apache-2.0
"""Write a random toy-size DeepSeek-V4.1 checkpoint for the ROCm model (about 1.2 GB).

    PYTHONPATH=. python scripts/make_dsv41_toy_checkpoint_rocm.py DIR [--seed 0]

Load it with ``DeepSeekV41TextModel.from_checkpoint(DIR, layer_ids=tuple(range(7)), ...)``.
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", help="output directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layers", type=int, default=None, help="write only the first N layers")
    args = ap.parse_args()

    from rl_engine.models.deepseek_v41.toy_rocm import random_checkpoint

    path = random_checkpoint(args.out, seed=args.seed, layers=args.layers)
    size = sum(f.stat().st_size for f in path.iterdir())
    print(f"wrote {path} ({size / 2**30:.2f} GiB)")


if __name__ == "__main__":
    main()
