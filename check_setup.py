#!/usr/bin/env python3
"""Verify environment and project layout without downloading data or training."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

from config import (
    BASELINE_METRICS,
    CLASS_NAMES,
    DATA_DIR,
    KAGGLE_DATASETS,
    MERGED_DIR,
    RAW_DIR,
    RESULTS_DIR,
    ROBOFLOW_API_KEY,
    ROBOFLOW_PROJECT,
    ROBOFLOW_VERSION,
    ROBOFLOW_WORKSPACE,
    ROOT,
    RUNS_DIR,
    TRAIN_CONFIG,
)

REQUIRED_PACKAGES = [
    "ultralytics",
    "roboflow",
    "scipy",
    "pandas",
    "matplotlib",
    "seaborn",
    "yaml",
    "dotenv",
    "cv2",
    "tqdm",
    "numpy",
]

OPTIONAL_PACKAGES = ["kaggle"]

DIRECTORIES = [DATA_DIR, RAW_DIR, MERGED_DIR, RESULTS_DIR, RUNS_DIR]


def check_directories() -> list[str]:
    issues = []
    for d in DIRECTORIES:
        d.mkdir(parents=True, exist_ok=True)
        gitkeep = d / ".gitkeep"
        if not gitkeep.exists() and not any(d.iterdir()):
            gitkeep.touch()
    return issues


def check_packages() -> tuple[list[str], list[str]]:
    missing, optional_missing = [], []
    for pkg in REQUIRED_PACKAGES:
        mod = "cv2" if pkg == "cv2" else ("yaml" if pkg == "yaml" else pkg)
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    for pkg in OPTIONAL_PACKAGES:
        try:
            importlib.import_module(pkg)
        except ImportError:
            optional_missing.append(pkg)
    return missing, optional_missing


def check_credentials() -> list[str]:
    warnings = []
    if not ROBOFLOW_API_KEY:
        warnings.append("ROBOFLOW_API_KEY not set (required for --stage data)")
    import os

    if not os.getenv("KAGGLE_USERNAME") or not os.getenv("KAGGLE_KEY"):
        warnings.append("Kaggle credentials not set (optional, enables extra datasets)")
    return warnings


def print_status() -> int:
    print("PPE Detection Research — Setup Check")
    print("=" * 50)
    print(f"Project root : {ROOT}")
    print(f"Roboflow     : {ROBOFLOW_WORKSPACE}/{ROBOFLOW_PROJECT} v{ROBOFLOW_VERSION}")
    print(f"Classes      : {', '.join(CLASS_NAMES)}")
    print(f"Baseline     : mAP@50={BASELINE_METRICS['map50']:.1%}  "
          f"P={BASELINE_METRICS['precision']:.1%}  R={BASELINE_METRICS['recall']:.1%}")
    print(f"Train config : {TRAIN_CONFIG['epochs']} epochs, imgsz={TRAIN_CONFIG['imgsz']}")
    print(f"Kaggle sets  : {len(KAGGLE_DATASETS)} supplementary datasets configured")
    print()

    check_directories()
    print("Directories  : OK")

    missing, optional_missing = check_packages()
    if missing:
        print(f"Packages     : MISSING required → {', '.join(missing)}")
        print("  Fix: ./setup.sh")
    else:
        print("Packages     : OK (all required installed)")

    if optional_missing:
        print(f"Optional     : {', '.join(optional_missing)} not installed (Kaggle downloads skipped)")

    cred_warnings = check_credentials()
    if cred_warnings:
        print()
        print("Credentials:")
        for w in cred_warnings:
            print(f"  - {w}")
        print("  Fix: cp .env.example .env  then fill in your keys")

    print()
    print("Pipeline stages (run manually when ready):")
    print("  python run_experiment.py --stage data   # download Roboflow + Kaggle")
    print("  python run_experiment.py --stage train  # train YOLOv8 + YOLOv4")
    print("  python run_experiment.py --stage eval   # metrics + statistical tests")
    print("  python run_experiment.py --stage all    # full pipeline")

    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(print_status())
