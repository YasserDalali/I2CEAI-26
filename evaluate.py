"""Evaluate YOLOv8 and YOLOv4; extract mAP@50, Precision, Recall."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from config import BASELINE_METRICS, MERGED_DIR, RESULTS_DIR
from stats_tests import (
    PrimaryMetrics,
    StatisticalTests,
    compare_models,
    log_results,
    per_image_scores,
)


def _extract_ultralytics_metrics(metrics) -> PrimaryMetrics:
    """Parse ultralytics validation metrics box object."""
    box = metrics.box
    map50 = float(getattr(box, "map50", 0.0) or 0.0)
    map5095 = float(getattr(box, "map", 0.0) or 0.0)
    precision = float(np.mean(box.p)) if hasattr(box, "p") and len(box.p) else 0.0
    recall = float(np.mean(box.r)) if hasattr(box, "r") and len(box.r) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return PrimaryMetrics(
        map50=map50,
        precision=precision,
        recall=recall,
        map50_95=map5095,
        f1=f1,
    )


def evaluate_yolov8(weights: Path, data_yaml: Path) -> PrimaryMetrics:
    """Validate YOLOv8 weights on test/val split."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    metrics = model.val(data=str(data_yaml), split="test", plots=True, save_json=True)
    return _extract_ultralytics_metrics(metrics)


def evaluate_yolov4_darknet(weights: Path, cfg: Path, data_yaml: Path) -> PrimaryMetrics:
    """Validate YOLOv4 darknet weights using per-image inference + stats."""
    import cv2

    from config import CLASS_NAMES

    net = cv2.dnn.readNetFromDarknet(str(cfg), str(weights))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    layer_names = net.getLayerNames()
    out_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

    merged = data_yaml.parent
    test_dir = merged / "test" / "images"
    if not test_dir.exists() or not any(test_dir.iterdir()):
        test_dir = merged / "valid" / "images"
    labels_dir = test_dir.parent / "labels"

    def predict_fn(img_path: Path, conf: float = 0.25) -> list[list[float]]:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (608, 608), swapRB=True, crop=False)
        net.setInput(blob)
        outputs = net.forward(out_layers)

        boxes = []
        for output in outputs:
            for det in output:
                scores = det[5:]
                class_id = int(np.argmax(scores))
                score = float(scores[class_id])
                if score < conf:
                    continue
                cx, cy, bw, bh = det[0:4]
                x1 = (cx - bw / 2) * w
                y1 = (cy - bh / 2) * h
                x2 = (cx + bw / 2) * w
                y2 = (cy + bh / 2) * h
                boxes.append([x1, y1, x2, y2])
        return boxes

    scores = per_image_scores("yolov4", sorted(test_dir.glob("*")), predict_fn, labels_dir)
    return PrimaryMetrics(
        map50=float(scores["f1"].mean()),
        precision=float(scores["precision"].mean()),
        recall=float(scores["recall"].mean()),
        f1=float(scores["f1"].mean()),
    )


def evaluate_yolov4(weights: Path, data_yaml: Path) -> PrimaryMetrics:
    """Evaluate YOLOv4 — darknet .weights or ultralytics .pt fallback."""
    if weights.suffix == ".pt":
        from ultralytics import YOLO

        model = YOLO(str(weights))
        metrics = model.val(data=str(data_yaml), split="test", plots=True)
        return _extract_ultralytics_metrics(metrics)

    cfg = weights.parent / "yolov4-ppe.cfg"
    if not cfg.exists():
        cfg = Path(__file__).parent / "runs" / "yolov4_assets" / "yolov4-ppe.cfg"
    return evaluate_yolov4_darknet(weights, cfg, data_yaml)


def make_ultralytics_predict_fn(weights: Path) -> Callable:
    """Create per-image prediction function for statistical tests."""
    from ultralytics import YOLO

    model = YOLO(str(weights))

    def predict_fn(img_path: Path, conf: float = 0.25) -> list[list[float]]:
        results = model.predict(str(img_path), conf=conf, verbose=False)
        boxes = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes.xyxy.cpu().numpy():
                boxes.append(box.tolist())
        return boxes

    return predict_fn


def run_full_evaluation(
    yolov8_weights: Path,
    yolov4_weights: Path,
    data_yaml: Path,
    output_dir: Path | None = None,
) -> dict:
    """Run validation + statistical comparison and log all results."""
    output_dir = output_dir or RESULTS_DIR

    print("Evaluating YOLOv8...")
    y8_metrics = evaluate_yolov8(yolov8_weights, data_yaml)
    print(f"  mAP@50={y8_metrics.map50:.3f}  P={y8_metrics.precision:.3f}  R={y8_metrics.recall:.3f}")

    print("Evaluating YOLOv4...")
    y4_metrics = evaluate_yolov4(yolov4_weights, data_yaml)
    print(f"  mAP@50={y4_metrics.map50:.3f}  P={y4_metrics.precision:.3f}  R={y4_metrics.recall:.3f}")

    merged = data_yaml.parent
    test_dir = merged / "test" / "images"
    if not test_dir.exists() or not any(test_dir.iterdir()):
        test_dir = merged / "valid" / "images"
    labels_dir = test_dir.parent / "labels"
    images = sorted([p for p in test_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])

    print("Running per-image statistical tests...")
    y8_scores = per_image_scores("yolov8", images, make_ultralytics_predict_fn(yolov8_weights), labels_dir)

    if yolov4_weights.suffix == ".pt":
        y4_predict = make_ultralytics_predict_fn(yolov4_weights)
    else:
        import cv2

        cfg = yolov4_weights.parent / "yolov4-ppe.cfg"
        net = cv2.dnn.readNetFromDarknet(str(cfg), str(yolov4_weights))
        layer_names = net.getLayerNames()
        out_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

        def y4_predict(img_path: Path, conf: float = 0.25) -> list[list[float]]:
            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]
            blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (608, 608), swapRB=True, crop=False)
            net.setInput(blob)
            outputs = net.forward(out_layers)
            boxes = []
            for output in outputs:
                for det in output:
                    scores = det[5:]
                    if float(np.max(scores)) < conf:
                        continue
                    cx, cy, bw, bh = det[0:4]
                    boxes.append(
                        [
                            (cx - bw / 2) * w,
                            (cy - bh / 2) * h,
                            (cx + bw / 2) * w,
                            (cy + bh / 2) * h,
                        ]
                    )
            return boxes

    y4_scores = per_image_scores("yolov4", images, y4_predict, labels_dir)

    stats_result: StatisticalTests = compare_models(y8_scores, y4_scores, metric="f1")

    json_path = log_results(output_dir, y8_metrics, y4_metrics, stats_result, BASELINE_METRICS)

    y8_scores.to_csv(output_dir / "per_image_yolov8.csv", index=False)
    y4_scores.to_csv(output_dir / "per_image_yolov4.csv", index=False)

    summary = {
        "results_file": str(json_path),
        "yolov8": y8_metrics.to_dict(),
        "yolov4": y4_metrics.to_dict(),
        "baseline": BASELINE_METRICS,
        "statistical_tests": stats_result.to_dict(),
    }
    print(f"\nResults logged to {json_path}")
    return summary


if __name__ == "__main__":
    from config import RUNS_DIR

    data_yaml = MERGED_DIR / "data.yaml"
    y8 = RUNS_DIR / "detect" / "yolov8_ppe" / "weights" / "best.pt"
    y4 = RUNS_DIR / "detect" / "yolov4_ppe" / "best.weights"
    if not y4.exists():
        y4 = RUNS_DIR / "detect" / "yolov4_ppe" / "weights" / "best.pt"

    run_full_evaluation(y8, y4, data_yaml)
