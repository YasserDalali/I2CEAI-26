#!/usr/bin/env python3
"""Dry-run Colab notebook: download, fix splits, validate — no training."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent / "colab-test"
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"

ROBOFLOW_WORKSPACE = "datasetppe-8juj2"
ROBOFLOW_PROJECT = "ppe_detection-dnfen"
ROBOFLOW_VERSION = 8


def log(msg: str) -> None:
    print(msg, flush=True)


def validate_paths(data_yaml: Path) -> None:
    data = yaml.safe_load(data_yaml.read_text())
    root = data_yaml.parent
    for key in ("train", "val", "test"):
        path = root / data[key]
        if not path.exists():
            raise FileNotFoundError(f"Missing {key}: {path}")
        n = len(list(path.glob("*")))
        log(f"  {key}: {n} files at {path}")
        if n == 0:
            raise FileNotFoundError(f"Empty split {key}")


def main() -> int:
    api_key = os.getenv("ROBOFLOW_API_KEY", "")
    if not api_key:
        log("ERROR: set ROBOFLOW_API_KEY")
        return 1

    for d in [ROOT, DATA_DIR, RUNS_DIR, RESULTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    from roboflow import Roboflow
    from dataset_utils import prepare_roboflow_dataset

    log("==> Downloading Roboflow dataset (no custom location)")
    os.chdir(ROOT)
    rf = Roboflow(api_key=api_key)
    dataset = (
        rf.workspace(ROBOFLOW_WORKSPACE)
        .project(ROBOFLOW_PROJECT)
        .version(ROBOFLOW_VERSION)
        .download("yolov8")
    )

    log(f"Downloaded to: {dataset.location}")

    log("==> Fixing paths + auto-splitting if needed")
    rf_root, data_yaml = prepare_roboflow_dataset(ROOT)
    log(f"Dataset root: {rf_root}")
    log(f"data.yaml: {data_yaml}")

    validate_paths(data_yaml)

    log("==> DRY RUN PASSED (training skipped)")
    log("Re-upload notebook and run in Colab with GPU.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
