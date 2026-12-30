# SPDX-License-Identifier: Apache-2.0
"""Build the G6 prompt parquet files (train: 16 prompts, test: 4) from prompts/{train,test}.txt.

usage: make_prompts.py <prompts dir> <out dir>

The rows have the layout verl-omni's T2VA agent loop reads: the prompt as a one-message chat,
the same text as the reward ground truth, and the split and row index in extra_info.
"""

import sys
from pathlib import Path

import pandas as pd


def rows(lines, split):
    return [
        {
            "data_source": "minimax_h3_t2va",
            "prompt": [{"role": "user", "content": text}],
            "ability": "text_to_audio_video",
            "reward_model": {"style": "model", "ground_truth": text},
            "extra_info": {"split": split, "index": i},
        }
        for i, text in enumerate(lines)
    ]


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        lines = [s.strip() for s in (src / f"{split}.txt").read_text().splitlines() if s.strip()]
        pd.DataFrame(rows(lines, split)).to_parquet(out / f"{split}.parquet", index=False)
        print(f"{split}: {len(lines)} prompts -> {out / f'{split}.parquet'}")


if __name__ == "__main__":
    main()
