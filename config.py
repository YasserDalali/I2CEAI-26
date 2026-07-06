"""Configuration for PPE detection research pipeline."""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MERGED_DIR = DATA_DIR / "merged"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = ROOT / "runs"

ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "")
ROBOFLOW_WORKSPACE = os.getenv("ROBOFLOW_WORKSPACE", "datasetppe-8juj2")
ROBOFLOW_PROJECT = os.getenv("ROBOFLOW_PROJECT", "ppe_detection-dnfen")
ROBOFLOW_VERSION = int(os.getenv("ROBOFLOW_VERSION", "8"))

KAGGLE_DATASETS = [
    "snehilsanyal/construction-site-safety-image-dataset-roboflow",
    "mugheesahmad/sh17-dataset-for-ppe-detection",
]

# Baseline from Roboflow Universe (version 8 model card)
BASELINE_METRICS = {
    "map50": 0.591,
    "precision": 0.581,
    "recall": 0.644,
}

# Training defaults tuned for small PPE datasets
TRAIN_CONFIG = {
    "epochs": 100,
    "imgsz": 640,
    "batch": 16,
    "patience": 20,
    "seed": 42,
    "workers": 4,
    # Augmentation to improve generalization on ~300 images
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 10.0,
    "translate": 0.1,
    "scale": 0.5,
    "fliplr": 0.5,
    "mosaic": 1.0,
    "mixup": 0.1,
    "copy_paste": 0.1,
}

YOLOV8_WEIGHTS = "yolov8m.pt"
YOLOV4_CFG = "yolov4.cfg"
YOLOV4_WEIGHTS = "yolov4.weights"

CLASS_NAMES = ["helmet", "vest", "person", "gloves", "no-gloves"]
