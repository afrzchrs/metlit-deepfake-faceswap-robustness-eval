"""Unit tests for anti-leakage, deterministic sampling, and reproducible corruptions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.degradations.corruptions import apply_corruption
from src.eval.evaluate_metrics import evaluate_option_a
from src.preprocess.audit_and_split import check_no_group_leakage, stratified_group_split
from src.preprocess.extract_frames import get_deterministic_frame_indices
from src.utils.seed import set_seed


def test_check_no_group_leakage_rejects_overlap() -> None:
    """check_no_group_leakage() must raise ValueError when group_id crosses splits."""
    leaked_df = pd.DataFrame(
        {
            "video_id": ["v1", "v2", "v3"],
            "group_id": ["g1", "g1", "g2"],
            "split": ["train", "test", "validation"],
        }
    )
    with pytest.raises(ValueError, match="Group leakage detected"):
        check_no_group_leakage(leaked_df)


def test_stratified_group_split_has_zero_leakage() -> None:
    """Paired real/fake videos sharing group_id must remain in the same split."""
    rows = []
    for i in range(20):
        gid = f"src_{i:03d}"
        rows.append({"video_id": f"{gid}_real", "label": "real", "dataset": "FF++_C23", "group_id": gid})
        rows.append({"video_id": f"{gid}_df", "label": "fake", "dataset": "FF++_C23", "group_id": gid})
    df = pd.DataFrame(rows)

    split_df = stratified_group_split(df, split_ratio=(0.70, 0.15, 0.15), seed=42)
    check_no_group_leakage(split_df)
    assert set(split_df["split"].unique()) == {"train", "validation", "test"}


def test_extract_frames_deterministic_indices() -> None:
    """get_deterministic_frame_indices() must return identical 16 indices across calls."""
    idx_a = get_deterministic_frame_indices(total_frames=300, num_frames=16)
    idx_b = get_deterministic_frame_indices(total_frames=300, num_frames=16)
    assert idx_a == idx_b
    assert len(idx_a) == 16
    assert idx_a[0] == 0
    assert idx_a[-1] == 299


def test_degradations_are_deterministic_with_same_seed() -> None:
    """Post-split degradations must produce bit-identical outputs for the same seed."""
    # Synthetic geometric gradient array (no human face data)
    synthetic = np.tile(np.arange(224, dtype=np.uint8), (224, 1))
    synthetic_bgr = np.stack([synthetic, synthetic[::-1], synthetic.T], axis=-1)

    for ctype, level in [
        ("downsampling", 64),
        ("jpeg_compression", 25),
        ("gaussian_blur", 7),
        ("gaussian_noise", 0.08),
    ]:
        out_1 = apply_corruption(synthetic_bgr, ctype, level, seed=2025)
        out_2 = apply_corruption(synthetic_bgr, ctype, level, seed=2025)
        assert np.array_equal(out_1, out_2), f"Non-deterministic output for {ctype}"
        assert out_1.shape == (224, 224, 3)


def test_option_a_separates_frame_and_video_metrics() -> None:
    """Option A evaluation must return separate frame_level and video_level metrics."""
    set_seed(42)
    frame_df = pd.DataFrame(
        {
            "video_id": ["v1", "v1", "v2", "v2", "v3", "v3", "v4", "v4"],
            "label": [0, 0, 1, 1, 0, 0, 1, 1],
            "prob_fake": [0.1, 0.2, 0.8, 0.9, 0.3, 0.2, 0.7, 0.85],
        }
    )
    res = evaluate_option_a(frame_df, threshold=0.5)
    assert "frame_level" in res and "video_level" in res
    assert res["frame_level"]["auroc"] == pytest.approx(1.0)
    assert res["video_level"]["auroc"] == pytest.approx(1.0)
