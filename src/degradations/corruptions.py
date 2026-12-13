"""Deterministic post-split visual corruptions for RQ2 robustness evaluation.

Supports four controlled degradation types applied strictly to test-set copies:
1. Downsampling (resize down to target resolution, then upsample back to 224x224)
2. JPEG compression (in-memory cv2.imencode / cv2.imdecode)
3. Gaussian blur (kernel size k)
4. Gaussian noise (deterministic via explicit seed / numpy Generator)
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


def apply_downsampling(
    image: np.ndarray,
    down_size: int,
    target_size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Downsample image to (down_size, down_size) then upsample back to target_size."""
    if down_size <= 0:
        raise ValueError(f"down_size must be positive, got {down_size}")
    small = cv2.resize(image, (down_size, down_size), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, target_size, interpolation=cv2.INTER_LINEAR)


def apply_jpeg_compression(image: np.ndarray, quality: int) -> np.ndarray:
    """Apply in-memory JPEG compression at the specified quality (1-100)."""
    if not (1 <= quality <= 100):
        raise ValueError(f"JPEG quality must be in [1, 100], got {quality}")
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    ok, encoded = cv2.imencode(".jpg", image, encode_param)
    if not ok:
        raise RuntimeError("cv2.imencode failed for JPEG compression")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("cv2.imdecode failed for JPEG compression")
    return decoded


def apply_gaussian_blur(image: np.ndarray, kernel_size: int) -> np.ndarray:
    """Apply Gaussian blur with an odd positive kernel size."""
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigmaX=0)


def apply_gaussian_noise(
    image: np.ndarray,
    sigma: float,
    seed: int = 42,
) -> np.ndarray:
    """Add deterministic zero-mean Gaussian noise (sigma in [0, 1] normalized scale)."""
    if sigma < 0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    rng = np.random.default_rng(seed)
    img_float = image.astype(np.float32) / 255.0
    noise = rng.normal(loc=0.0, scale=sigma, size=img_float.shape).astype(np.float32)
    noisy = np.clip(img_float + noise, 0.0, 1.0)
    return (noisy * 255.0).round().astype(np.uint8)


def apply_corruption(
    image: np.ndarray,
    corruption_type: str,
    level: float | int,
    seed: int = 42,
    target_size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Dispatch helper for applying a named visual corruption deterministically."""
    ctype = corruption_type.lower()
    if ctype == "downsampling":
        return apply_downsampling(image, down_size=int(level), target_size=target_size)
    if ctype == "jpeg_compression":
        return apply_jpeg_compression(image, quality=int(level))
    if ctype == "gaussian_blur":
        return apply_gaussian_blur(image, kernel_size=int(level))
    if ctype == "gaussian_noise":
        return apply_gaussian_noise(image, sigma=float(level), seed=seed)
    raise ValueError(f"Unknown corruption_type: {corruption_type}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for post-split test image corruption."""
    parser = argparse.ArgumentParser(
        description="Apply deterministic visual degradations to test-set image copies."
    )
    parser.add_argument("--input-dir", type=str, required=True, help="Source test frames dir.")
    parser.add_argument("--output-dir", type=str, required=True, help="Corrupted output dir.")
    parser.add_argument(
        "--corruption",
        type=str,
        required=True,
        choices=["downsampling", "jpeg_compression", "gaussian_blur", "gaussian_noise"],
        help="Degradation type.",
    )
    parser.add_argument("--level", type=float, required=True, help="Degradation severity level.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for noise.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    in_root = Path(args.input_dir)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    count = 0
    for img_path in sorted(in_root.rglob("*.png")):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        corrupted = apply_corruption(img, args.corruption, args.level, seed=args.seed)
        rel = img_path.relative_to(in_root)
        dest = out_root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dest), corrupted)
        count += 1

    print(
        f"Applied {args.corruption} (level={args.level}, seed={args.seed}) to {count} images."
    )


if __name__ == "__main__":
    main()
