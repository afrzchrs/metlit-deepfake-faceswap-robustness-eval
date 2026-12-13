"""Evaluation metrics for Option A (separate frame-level and video-level paths).

Computes:
- AUROC, Macro-F1, Precision, Recall (with class `fake` = 1) separately for:
  1) Frame-level predictions
  2) Video-level predictions (mean `fake` probability across frames per `video_id`)
- Generalization Gap (internal - external)
- Absolute & Relative Performance Drop (clean vs degraded)
- Video-level Bootstrap 95% Confidence Interval
- Paired Wilcoxon signed-rank test (alpha = 0.05)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute AUROC, Macro-F1, Precision, and Recall (fake=1) for binary predictions."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=float)
    y_pred = (y_p >= threshold).astype(int)

    auroc = float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) > 1 else float("nan")
    macro_f1 = float(f1_score(y_t, y_pred, average="macro", zero_division=0))
    precision = float(precision_score(y_t, y_pred, pos_label=1, zero_division=0))
    recall = float(recall_score(y_t, y_pred, pos_label=1, zero_division=0))

    return {
        "auroc": auroc,
        "macro_f1": macro_f1,
        "precision": precision,
        "recall": recall,
    }


def aggregate_video_predictions(
    frame_df: pd.DataFrame,
    video_col: str = "video_id",
    label_col: str = "label",
    prob_col: str = "prob_fake",
) -> pd.DataFrame:
    """Aggregate frame-level `fake` probabilities to video-level by arithmetic mean."""
    if frame_df.empty:
        return pd.DataFrame(columns=[video_col, label_col, prob_col])

    return (
        frame_df.groupby(video_col, as_index=False)
        .agg({label_col: "first", prob_col: "mean"})
        .reset_index(drop=True)
    )


def evaluate_option_a(
    frame_df: pd.DataFrame,
    threshold: float = 0.5,
    video_col: str = "video_id",
    label_col: str = "label",
    prob_col: str = "prob_fake",
) -> Dict[str, Dict[str, float]]:
    """Evaluate frame-level and video-level paths separately (never merged)."""
    frame_metrics = compute_binary_metrics(
        frame_df[label_col].to_numpy(),
        frame_df[prob_col].to_numpy(),
        threshold=threshold,
    )
    video_df = aggregate_video_predictions(
        frame_df, video_col=video_col, label_col=label_col, prob_col=prob_col
    )
    video_metrics = compute_binary_metrics(
        video_df[label_col].to_numpy(),
        video_df[prob_col].to_numpy(),
        threshold=threshold,
    )
    return {
        "frame_level": frame_metrics,
        "video_level": video_metrics,
    }


def compute_generalization_gap(internal_metric: float, external_metric: float) -> float:
    """Compute Generalization Gap: G = Metric_internal - Metric_external."""
    return float(internal_metric - external_metric)


def compute_performance_drop(clean_metric: float, degraded_metric: float) -> Dict[str, float]:
    """Compute absolute and relative (%) performance drop under degradation."""
    abs_drop = float(clean_metric - degraded_metric)
    rel_drop_pct = (
        float((abs_drop / clean_metric) * 100.0) if clean_metric != 0 else float("nan")
    )
    return {
        "absolute_drop": abs_drop,
        "relative_drop_pct": rel_drop_pct,
    }


def video_level_bootstrap_ci(
    video_df: pd.DataFrame,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    label_col: str = "label",
    prob_col: str = "prob_fake",
) -> Tuple[float, float, float]:
    """Compute point estimate and Bootstrap CI by resampling at the VIDEO level.

    Returns:
        Tuple of (point_estimate, ci_lower, ci_upper).
    """
    y_true = video_df[label_col].to_numpy(dtype=int)
    y_prob = video_df[prob_col].to_numpy(dtype=float)
    n_videos = len(video_df)
    if n_videos == 0:
        raise ValueError("video_df cannot be empty for bootstrap CI.")

    point = float(metric_fn(y_true, y_prob))
    rng = np.random.default_rng(seed)
    boot_scores: List[float] = []

    for _ in range(n_boot):
        idx = rng.integers(0, n_videos, size=n_videos)
        y_b = y_true[idx]
        p_b = y_prob[idx]
        if len(np.unique(y_b)) < 2:
            continue
        boot_scores.append(float(metric_fn(y_b, p_b)))

    if not boot_scores:
        return point, float("nan"), float("nan")

    alpha = 1.0 - confidence
    lower = float(np.percentile(boot_scores, 100.0 * (alpha / 2.0)))
    upper = float(np.percentile(boot_scores, 100.0 * (1.0 - alpha / 2.0)))
    return point, lower, upper


def paired_wilcoxon_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    alpha: float = 0.05,
) -> Dict[str, float | bool]:
    """Run paired Wilcoxon signed-rank test across matched seeds/conditions."""
    arr_a = np.asarray(scores_a, dtype=float)
    arr_b = np.asarray(scores_b, dtype=float)
    if arr_a.shape != arr_b.shape:
        raise ValueError("Paired arrays must have identical shapes.")
    if np.allclose(arr_a, arr_b):
        return {"statistic": 0.0, "p_value": 1.0, "significant": False}

    stat, p_val = wilcoxon(arr_a, arr_b)
    return {
        "statistic": float(stat),
        "p_value": float(p_val),
        "significant": bool(p_val < alpha),
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for Option A metric evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate frame-level and video-level metrics separately (Option A)."
    )
    parser.add_argument(
        "--predictions",
        type=str,
        required=True,
        help="CSV with columns: video_id,label,prob_fake",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap iterations.")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap random seed.")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.predictions)
    results = evaluate_option_a(df, threshold=args.threshold)

    video_df = aggregate_video_predictions(df)
    if len(video_df) > 0 and len(video_df["label"].unique()) > 1:
        auroc_pt, auroc_lo, auroc_hi = video_level_bootstrap_ci(
            video_df,
            lambda yt, yp: float(roc_auc_score(yt, yp)),
            n_boot=args.n_boot,
            seed=args.seed,
        )
        results["video_level_auroc_ci95"] = {
            "point": auroc_pt,
            "ci_lower": auroc_lo,
            "ci_upper": auroc_hi,
        }

    print(json.dumps(results, indent=2))
    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
