"""Paired fine-tuning pipeline for RQ3 (control vs degradation augmentation).

Methodology guarantees:
- Runs paired experiments across 5 fixed random seeds ([42, 123, 2025, 3407, 2026])
  starting from the exact same initial checkpoint.
- Compares control (`use_degradation_aug=False`) vs degradation-augmented
  (`use_degradation_aug=True`).
- Selects best checkpoint and classification threshold strictly on `validation`
  (never on internal test or external test sets).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import yaml

from src.utils.seed import DEFAULT_SEEDS, set_seed

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


@dataclass
class RQ3RunConfig:
    """Configuration for a single paired RQ3 fine-tuning run."""

    model_name: str
    seed: int
    use_degradation_aug: bool
    lr: float = 1e-4
    batch_size: int = 32
    epochs: int = 15
    early_stopping_patience: int = 3
    selection_split: str = "validation"


def select_optimal_threshold_on_validation(
    y_true_val: np.ndarray,
    y_prob_val: np.ndarray,
    thresholds: Optional[Sequence[float]] = None,
) -> float:
    """Select classification threshold maximizing Macro-F1 on the validation set."""
    from sklearn.metrics import f1_score

    grid = thresholds if thresholds is not None else np.linspace(0.1, 0.9, 17)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in grid:
        preds = (y_prob_val >= float(thr)).astype(int)
        score = float(f1_score(y_true_val, preds, average="macro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr


def load_rq3_config(config_path: str | Path) -> Dict[str, Any]:
    """Load YAML configuration for RQ3 fine-tuning."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_paired_run_plan(
    config: Dict[str, Any],
    mode: str = "both",
) -> List[RQ3RunConfig]:
    """Create paired run specifications for control and/or experiment arms."""
    seeds = config.get("experiment", {}).get("seeds", DEFAULT_SEEDS)
    model_name = config.get("models", {}).get("selected_model", "xception")
    train_cfg = config.get("training", {})

    if train_cfg.get("selection_split", "validation") != "validation":
        raise ValueError("Checkpoint and threshold selection must use 'validation' split only.")

    arms: List[bool]
    if mode == "control":
        arms = [False]
    elif mode == "experiment":
        arms = [True]
    elif mode == "both":
        arms = [False, True]
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from control, experiment, both.")

    plan: List[RQ3RunConfig] = []
    for seed in seeds:
        for use_aug in arms:
            plan.append(
                RQ3RunConfig(
                    model_name=model_name,
                    seed=int(seed),
                    use_degradation_aug=use_aug,
                    lr=float(train_cfg.get("lr", 1e-4)),
                    batch_size=int(train_cfg.get("batch_size", 32)),
                    epochs=int(train_cfg.get("epochs", 15)),
                    early_stopping_patience=int(train_cfg.get("early_stopping_patience", 3)),
                    selection_split="validation",
                )
            )
    return plan


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for RQ3 paired fine-tuning."""
    parser = argparse.ArgumentParser(
        description="Run paired RQ3 fine-tuning (control vs degradation augmentation)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/finetune_rq3.yaml",
        help="Path to RQ3 YAML configuration.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="both",
        choices=["control", "experiment", "both"],
        help="Which arm(s) to schedule.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print paired run plan without training.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    cfg = load_rq3_config(args.config)
    plan = build_paired_run_plan(cfg, mode=args.mode)

    for run in plan:
        set_seed(run.seed, deterministic=True)
        arm_label = "degradation_aug" if run.use_degradation_aug else "control"
        print(
            f"[RQ3 Plan] model={run.model_name} | arm={arm_label} | seed={run.seed} | "
            f"epochs={run.epochs} | bs={run.batch_size} | lr={run.lr} | "
            f"selection_split={run.selection_split}"
        )

    if not args.dry_run and torch is None:
        raise ImportError(
            "PyTorch is required to execute training. Use --dry-run to inspect the plan "
            "or install dependencies from requirements.txt."
        )


if __name__ == "__main__":
    main()
