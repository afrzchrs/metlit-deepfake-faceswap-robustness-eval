"""Deterministic frame sampling (N=16) and face cropping/resizing to 224x224."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd


def get_deterministic_frame_indices(total_frames: int, num_frames: int = 16) -> List[int]:
    """Select `num_frames` evenly spaced frame indices deterministically.

    Args:
        total_frames: Total number of frames available in the video.
        num_frames: Number of frames to sample (default: 16).

    Returns:
        List of integer frame indices of length `num_frames`.
    """
    if total_frames <= 0:
        raise ValueError(f"total_frames must be positive, got {total_frames}")
    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")

    indices = np.linspace(0, total_frames - 1, num=num_frames, dtype=int)
    return indices.tolist()


def crop_and_resize_face(
    frame_bgr: np.ndarray,
    target_size: Tuple[int, int] = (224, 224),
    bbox: Optional[Tuple[int, int, int, int]] = None,
    margin: float = 0.2,
) -> np.ndarray:
    """Crop a face bounding box (or centered square fallback) and resize to target_size.

    Args:
        frame_bgr: Input image array in HWC format.
        target_size: Output (width, height) tuple, default (224, 224).
        bbox: Optional (x, y, w, h) face bounding box.
        margin: Fractional margin expansion around `bbox`.

    Returns:
        Resized image array of shape (target_size[1], target_size[0], C).
    """
    h, w = frame_bgr.shape[:2]
    if bbox is not None:
        bx, by, bw, bh = bbox
        pad_w = int(bw * margin)
        pad_h = int(bh * margin)
        x1 = max(0, bx - pad_w)
        y1 = max(0, by - pad_h)
        x2 = min(w, bx + bw + pad_w)
        y2 = min(h, by + bh + pad_h)
        crop = frame_bgr[y1:y2, x1:x2]
    else:
        side = min(h, w)
        y1 = (h - side) // 2
        x1 = (w - side) // 2
        crop = frame_bgr[y1 : y1 + side, x1 : x1 + side]

    if crop.size == 0:
        crop = frame_bgr

    return cv2.resize(crop, target_size, interpolation=cv2.INTER_AREA)


def extract_frames_from_video(
    video_path: str | Path,
    output_dir: str | Path,
    num_frames: int = 16,
    target_size: Tuple[int, int] = (224, 224),
) -> List[Path]:
    """Extract deterministic frames from a video file and save as 224x224 images."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Failed to open video: {video_path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = get_deterministic_frame_indices(total_frames, num_frames=num_frames)
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: List[Path] = []
        for idx_pos, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            processed = crop_and_resize_face(frame, target_size=target_size)
            out_file = out_dir / f"frame_{idx_pos:02d}_idx_{frame_idx:05d}.png"
            cv2.imwrite(str(out_file), processed)
            saved_paths.append(out_file)
        return saved_paths
    finally:
        cap.release()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for deterministic frame extraction."""
    parser = argparse.ArgumentParser(
        description="Extract N=16 deterministic 224x224 face frames from manifest videos."
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="data/manifests/manifest_split.csv",
        help="Path to split manifest CSV.",
    )
    parser.add_argument(
        "--raw-dir",
        type=str,
        default="data/raw",
        help="Base directory containing raw dataset videos.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed_frames",
        help="Directory to store extracted frames.",
    )
    parser.add_argument("--num-frames", type=int, default=16, help="Frames per video.")
    parser.add_argument("--size", type=int, default=224, help="Target square frame size.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    manifest = pd.read_csv(args.manifest)
    if manifest.empty:
        print("Manifest is empty; nothing to extract.")
        return

    target_size = (args.size, args.size)
    processed_count = 0
    for _, row in manifest.iterrows():
        video_rel = Path(str(row["dataset"])) / f"{row['video_id']}.mp4"
        video_path = Path(args.raw_dir) / video_rel
        if not video_path.exists():
            continue
        out_dir = Path(args.output_dir) / str(row["split"]) / str(row["video_id"])
        extract_frames_from_video(
            video_path,
            out_dir,
            num_frames=args.num_frames,
            target_size=target_size,
        )
        processed_count += 1

    print(f"Completed frame extraction for {processed_count} videos.")


if __name__ == "__main__":
    main()
