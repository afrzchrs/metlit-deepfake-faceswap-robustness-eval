"""Determinism and random seed management for reproducible experiments."""

from __future__ import annotations

import argparse
import os
import random
from typing import Optional

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


DEFAULT_SEEDS = [42, 123, 2025, 3407, 2026]


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Lock random seeds across Python, NumPy, and PyTorch (CPU/GPU).

    Args:
        seed: Integer random seed to apply.
        deterministic: Whether to enforce deterministic cuDNN/PyTorch algorithms.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = deterministic
            torch.backends.cudnn.benchmark = not deterministic


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone seed verification."""
    parser = argparse.ArgumentParser(description="Verify deterministic seed setup.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed to set.")
    parser.add_argument(
        "--non-deterministic",
        action="store_true",
        help="Disable strict cuDNN determinism.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    set_seed(args.seed, deterministic=not args.non_deterministic)
    sample_py = random.random()
    sample_np = float(np.random.rand())
    print(f"Seed {args.seed} applied | random={sample_py:.8f} | numpy={sample_np:.8f}")


if __name__ == "__main__":
    main()
