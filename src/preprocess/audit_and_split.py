"""Dataset audit, exact & perceptual hash deduplication, and stratified group splitting.

Enforces anti-leakage rules:
- Splits internal data (FF++ C23) at the group_id/source_id level (70/15/15)
  before frame extraction or augmentation.
- Keeps original and manipulated video pairs in the same subset.
- Verifies zero group_id overlap across train/validation/test splits.
- Logs excluded/corrupted/duplicate entries to data/manifests/exclusion_log.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

try:
    import imagehash
except ImportError:  # pragma: no cover
    imagehash = None  # type: ignore[assignment]


MANIFEST_COLUMNS = [
    "video_id",
    "label",
    "dataset",
    "group_id",
    "split",
    "frame_count",
    "seed",
]
EXCLUSION_COLUMNS = ["video_id", "dataset", "reason", "stage", "timestamp"]


def compute_sha256(file_path: str | Path, chunk_size: int = 65536) -> str:
    """Compute exact SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def compute_perceptual_hash(image_input: str | Path | Image.Image, hash_size: int = 8) -> str:
    """Compute a perceptual hash (pHash/dHash) for duplicate frame detection.

    Uses `imagehash.phash` when installed, with a deterministic grayscale dHash
    fallback if `imagehash` is unavailable.
    """
    img = Image.open(image_input) if not isinstance(image_input, Image.Image) else image_input
    if imagehash is not None:
        return str(imagehash.phash(img, hash_size=hash_size))

    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):0{hash_size * hash_size // 4}x}"


def check_no_group_leakage(
    df: pd.DataFrame,
    group_col: str = "group_id",
    split_col: str = "split",
) -> None:
    """Verify that no group_id appears in more than one split.

    Raises:
        ValueError: If any group_id overlaps across multiple splits.
    """
    if df.empty:
        return

    group_splits = df.groupby(group_col)[split_col].nunique()
    leaked_groups = group_splits[group_splits > 1].index.tolist()
    if leaked_groups:
        raise ValueError(
            f"Group leakage detected! Overlapping {group_col}(s) across splits: {leaked_groups}"
        )


def stratified_group_split(
    df: pd.DataFrame,
    split_ratio: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    group_col: str = "group_id",
    label_col: str = "label",
) -> pd.DataFrame:
    """Perform deterministic stratified group split (train/validation/test).

    Args:
        df: Metadata DataFrame containing at least `group_col` and `label_col`.
        split_ratio: Proportions for (train, validation, test), summing to 1.0.
        seed: Random seed for reproducible group shuffling.
        group_col: Column identifying paired source/manipulated videos.
        label_col: Column identifying class label (`real` vs `fake`).

    Returns:
        Copy of `df` with `split` and `seed` columns assigned.
    """
    if len(split_ratio) != 3 or not np.isclose(sum(split_ratio), 1.0):
        raise ValueError(f"split_ratio must be 3 floats summing to 1.0, got {split_ratio}")

    if df.empty:
        out = df.copy()
        out["split"] = pd.Series(dtype=str)
        out["seed"] = pd.Series(dtype=int)
        return out

    rng = np.random.default_rng(seed)

    # Determine dominant label per group for stratification
    group_summary = (
        df.groupby(group_col)[label_col]
        .agg(lambda s: s.mode().iloc[0])
        .reset_index()
    )

    split_map: Dict[str, str] = {}
    for _, stratum_df in group_summary.groupby(label_col):
        groups = stratum_df[group_col].to_numpy()
        rng.shuffle(groups)
        n_total = len(groups)
        n_train = int(round(n_total * split_ratio[0]))
        n_val = int(round(n_total * split_ratio[1]))

        # Ensure non-empty validation/test when enough groups exist
        if n_total >= 3:
            n_train = max(1, min(n_train, n_total - 2))
            n_val = max(1, min(n_val, n_total - n_train - 1))

        for g in groups[:n_train]:
            split_map[str(g)] = "train"
        for g in groups[n_train : n_train + n_val]:
            split_map[str(g)] = "validation"
        for g in groups[n_train + n_val :]:
            split_map[str(g)] = "test"

    out = df.copy()
    out["split"] = out[group_col].astype(str).map(split_map)
    out["seed"] = int(seed)
    check_no_group_leakage(out, group_col=group_col, split_col="split")
    return out


def append_exclusion_log(
    exclusion_log_path: str | Path,
    entries: Iterable[Dict[str, str]],
) -> None:
    """Append excluded video records to `exclusion_log.csv`."""
    log_path = Path(exclusion_log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = log_path.exists() and log_path.stat().st_size > 0

    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EXCLUSION_COLUMNS)
        if not file_exists:
            writer.writeheader()
        for entry in entries:
            writer.writerow(
                {
                    "video_id": entry["video_id"],
                    "dataset": entry["dataset"],
                    "reason": entry["reason"],
                    "stage": entry["stage"],
                    "timestamp": entry.get(
                        "timestamp", datetime.now(timezone.utc).isoformat()
                    ),
                }
            )


def deduplicate_by_hash(
    df: pd.DataFrame,
    hash_col: str = "sha256",
    dataset_name: str = "FF++_C23",
    exclusion_log_path: Optional[str | Path] = None,
) -> pd.DataFrame:
    """Drop duplicate entries by hash and optionally log exclusions."""
    if df.empty or hash_col not in df.columns:
        return df.copy()

    duplicated_mask = df.duplicated(subset=[hash_col], keep="first")
    if duplicated_mask.any() and exclusion_log_path is not None:
        excluded = [
            {
                "video_id": str(row["video_id"]),
                "dataset": str(row.get("dataset", dataset_name)),
                "reason": f"duplicate_{hash_col}",
                "stage": "audit_deduplication",
            }
            for _, row in df[duplicated_mask].iterrows()
        ]
        append_exclusion_log(exclusion_log_path, excluded)

    return df[~duplicated_mask].reset_index(drop=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for audit and group split."""
    parser = argparse.ArgumentParser(
        description="Audit dataset hashes, log exclusions, and perform 70/15/15 group split."
    )
    parser.add_argument(
        "--input-metadata",
        type=str,
        required=True,
        help="Input CSV with columns: video_id,label,dataset,group_id,frame_count[,sha256].",
    )
    parser.add_argument(
        "--output-manifest",
        type=str,
        default="data/manifests/manifest_split.csv",
        help="Output manifest CSV path.",
    )
    parser.add_argument(
        "--exclusion-log",
        type=str,
        default="data/manifests/exclusion_log.csv",
        help="Output exclusion log CSV path.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    parser.add_argument(
        "--split-ratio",
        type=float,
        nargs=3,
        default=[0.70, 0.15, 0.15],
        help="Train/validation/test split ratio.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input_metadata)
    if "sha256" in df.columns:
        df = deduplicate_by_hash(
            df, hash_col="sha256", exclusion_log_path=args.exclusion_log
        )
    split_df = stratified_group_split(df, split_ratio=args.split_ratio, seed=args.seed)

    out_path = Path(args.output_manifest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ordered_cols = [c for c in MANIFEST_COLUMNS if c in split_df.columns]
    split_df[ordered_cols].to_csv(out_path, index=False)
    print(f"Saved split manifest ({len(split_df)} rows) to {out_path}")


if __name__ == "__main__":
    main()
