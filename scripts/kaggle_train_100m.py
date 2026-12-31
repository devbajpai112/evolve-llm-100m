#!/usr/bin/env python3
"""Helper launcher for full-scale GPU pre-training on Kaggle / Google Colab (T4/P100).

On a local CPU, running `scripts/train_100m.py` validates the exact 100.69M architecture
and pilot loss drop. For meaningful convergence (50M-500M+ tokens), run this launcher
on a free Kaggle T4 x2 or Colab T4 GPU runtime.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(ROOT_DIR), check=True)


def main() -> None:
    py = sys.executable
    # 1. Collect rich Hindi + English Wikipedia corpus
    run([py, "scripts/collect_data.py", "--en-count", "200", "--hi-count", "200", "--random-articles"])
    # 2. Train custom 16,384-vocab Hindi-English BPE tokenizer + binary shards
    run([py, "scripts/train_tokenizer.py", "--vocab-size", "16384", "--build-shards"])
    # 3. Full GPU pre-training on exact evolve_100m (100.69M params)
    run([
        py,
        "scripts/train_100m.py",
        "--preset", "evolve_100m",
        "--batch-size", "8",
        "--grad-accum-steps", "4",
        "--seq-len", "512",
        "--max-steps", "4000",
        "--warmup-steps", "200",
        "--lr", "6e-4",
        "--min-lr", "6e-5",
        "--eval-interval", "200",
        "--save-interval", "500",
        "--log-interval", "25",
        "--gradient-checkpointing",
    ])


if __name__ == "__main__":
    main()
