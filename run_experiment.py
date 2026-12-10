#!/usr/bin/env python3
"""
PPE Detection Research Pipeline
==============================
Augments Roboflow baseline metrics (mAP@50 59.1%, P 58.1%, R 64.4%) by:
  1. Merging Roboflow + Kaggle PPE datasets
  2. Training YOLOv8 and YOLOv4 with tuned augmentation
  3. Logging the 3 primary metrics + statistical tests (t-test, Wilcoxon, McNemar, bootstrap CI)

Usage:
  ./setup.sh                              # install deps + create layout
  python check_setup.py                   # verify environment
  cp .env.example .env                    # set ROBOFLOW_API_KEY (+ optional Kaggle)
  python run_experiment.py --stage data   # download Roboflow + Kaggle
  python run_experiment.py --stage train  # train YOLOv8 + YOLOv4
  python run_experiment.py --stage eval   # metrics + statistical tests
  python run_experiment.py --stage all    # full pipeline (data → train → eval)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import MERGED_DIR, RESULTS_DIR, RUNS_DIR, TRAIN_CONFIG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PPE YOLOv8 vs YOLOv4 research pipeline")
    parser.add_argument(
        "--stage",
        choices=["setup", "data", "train", "eval", "all"],
        default="setup",
        help="Pipeline stage to run (default: setup — no download or training)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--quick", action="store_true", help="Quick smoke test (5 epochs, yolov8n)")
    return parser.parse_args()


def stage_setup() -> int:
    from check_setup import print_status

    return print_status()


def stage_data() -> Path:
    from data_pipeline import prepare_data

    print("=" * 60)
    print("STAGE 1: Download & merge datasets (Roboflow + Kaggle)")
    print("=" * 60)
    return prepare_data()


def stage_train(data_yaml: Path, quick: bool = False) -> tuple[Path, Path]:
    import config
    from train_models import train_yolov4, train_yolov8

    if quick:
        config.TRAIN_CONFIG["epochs"] = 5
        config.YOLOV8_WEIGHTS = "yolov8n.pt"

    print("=" * 60)
    print("STAGE 2: Train YOLOv8 and YOLOv4")
    print("=" * 60)

    y8_weights = train_yolov8(data_yaml)
    y4_weights = train_yolov4(data_yaml)
    return y8_weights, y4_weights


def stage_eval(y8_weights: Path, y4_weights: Path, data_yaml: Path) -> dict:
    from evaluate import run_full_evaluation

    print("=" * 60)
    print("STAGE 3: Evaluate + statistical tests")
    print("=" * 60)
    return run_full_evaluation(y8_weights, y4_weights, data_yaml, RESULTS_DIR)


def plot_results() -> None:
    """Generate comparison charts from logged results."""
    import json

    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    results_file = RESULTS_DIR / "experiment_results.json"
    if not results_file.exists():
        return

    data = json.loads(results_file.read_text())
    metrics = data["primary_metrics"]

    rows = []
    for model in ("roboflow_baseline", "yolov8", "yolov4"):
        rows.append({"model": model, **metrics[model]})
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, ["map50", "precision", "recall"]):
        sns.barplot(data=df, x="model", y=metric, ax=ax, palette="viridis")
        ax.set_title(metric.upper())
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=15)

    fig.suptitle("PPE Detection: YOLOv8 vs YOLOv4 vs Roboflow Baseline")
    fig.tight_layout()
    chart_path = RESULTS_DIR / "metrics_comparison.png"
    fig.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Chart saved: {chart_path}")


def main() -> int:
    args = parse_args()

    if args.epochs:
        TRAIN_CONFIG["epochs"] = args.epochs

    data_yaml = MERGED_DIR / "data.yaml"
    y8_weights = RUNS_DIR / "detect" / "yolov8_ppe" / "weights" / "best.pt"
    y4_weights = RUNS_DIR / "detect" / "yolov4_ppe" / "best.weights"
    if not y4_weights.exists():
        y4_weights = RUNS_DIR / "detect" / "yolov4_ppe" / "weights" / "best.pt"

    if args.stage == "setup":
        return stage_setup()

    if args.stage in ("data", "all"):
        data_yaml = stage_data()

    if not data_yaml.exists():
        print(f"ERROR: {data_yaml} not found. Run with --stage data first.")
        return 1

    if args.stage in ("train", "all"):
        y8_weights, y4_weights = stage_train(data_yaml, quick=args.quick)

    if args.stage in ("eval", "all"):
        if not y8_weights.exists():
            print(f"ERROR: YOLOv8 weights not found at {y8_weights}. Run --stage train first.")
            return 1
        if not y4_weights.exists():
            print(f"ERROR: YOLOv4 weights not found at {y4_weights}. Run --stage train first.")
            return 1
        summary = stage_eval(y8_weights, y4_weights, data_yaml)
        plot_results()

        print("\n" + "=" * 60)
        print("EXPERIMENT COMPLETE")
        print("=" * 60)
        print(f"YOLOv8  mAP@50: {summary['yolov8']['map50']:.1%}  (baseline: {summary['baseline']['map50']:.1%})")
        print(f"YOLOv4  mAP@50: {summary['yolov4']['map50']:.1%}")
        print(f"Results: {RESULTS_DIR}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
