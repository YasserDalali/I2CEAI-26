"""Statistical tests for comparing YOLOv8 vs YOLOv4 on PPE detection."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class PrimaryMetrics:
    """The three primary detection metrics from Roboflow model card."""

    map50: float
    precision: float
    recall: float
    map50_95: float | None = None
    f1: float | None = None

    def to_dict(self) -> dict[str, float]:
        d = asdict(self)
        if self.f1 is None and self.precision and self.recall:
            p, r = self.precision, self.recall
            d["f1"] = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return {k: v for k, v in d.items() if v is not None}


@dataclass
class StatisticalTests:
    """Secondary statistical comparisons between two models."""

    paired_ttest: dict[str, Any]
    wilcoxon: dict[str, Any]
    mcnemar: dict[str, Any]
    bootstrap_ci: dict[str, tuple[float, float]]
    cohens_d: float
    friedman: dict[str, Any] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _image_level_hits(
    pred_boxes: list[list[float]],
    gt_boxes: list[list[float]],
    iou_thresh: float = 0.5,
) -> bool:
    """True if at least one GT box is matched by a prediction."""
    if not gt_boxes:
        return True
    if not pred_boxes:
        return False

    def iou(a: list[float], b: list[float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
        inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        area_a = (ax2 - ax1) * (ay2 - ay1)
        area_b = (bx2 - bx1) * (by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    matched = 0
    used = set()
    for gt in gt_boxes:
        best_iou, best_j = 0.0, -1
        for j, pred in enumerate(pred_boxes):
            if j in used:
                continue
            score = iou(gt, pred)
            if score > best_iou:
                best_iou, best_j = score, j
        if best_iou >= iou_thresh and best_j >= 0:
            matched += 1
            used.add(best_j)
    return matched == len(gt_boxes)


def per_image_scores(
    model_name: str,
    image_paths: list[Path],
    predict_fn,
    labels_dir: Path,
    conf: float = 0.25,
) -> pd.DataFrame:
    """Compute per-image precision/recall/F1 for statistical testing."""
    rows = []
    for img_path in image_paths:
        label_path = labels_dir / f"{img_path.stem}.txt"
        gt_boxes = []
        if label_path.exists():
            for line in label_path.read_text().strip().splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                _, xc, yc, w, h = map(float, parts[:5])
                gt_boxes.append(
                    [xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2]
                )

        pred_boxes = predict_fn(img_path, conf=conf)
        tp = int(_image_level_hits(pred_boxes, gt_boxes))
        fp = int(len(pred_boxes) > 0 and not tp)
        fn = int(len(gt_boxes) > 0 and not tp)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        rows.append(
            {
                "image": img_path.name,
                "model": model_name,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "correct": int(tp),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Bootstrap confidence interval for the mean."""
    rng = np.random.default_rng(seed)
    means = []
    n = len(values)
    for _ in range(n_boot):
        sample = rng.choice(values, size=n, replace=True)
        means.append(float(np.mean(sample)))
    alpha = (1 - ci) / 2
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def compare_models(
    scores_a: pd.DataFrame,
    scores_b: pd.DataFrame,
    metric: str = "f1",
) -> StatisticalTests:
    """Run paired t-test, Wilcoxon, McNemar, bootstrap CI, Cohen's d."""
    a = scores_a.sort_values("image")[metric].to_numpy()
    b = scores_b.sort_values("image")[metric].to_numpy()
    diff = a - b

    t_stat, t_p = stats.ttest_rel(a, b)
    try:
        w_stat, w_p = stats.wilcoxon(a, b)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")

    correct_a = scores_a.sort_values("image")["correct"].astype(bool).to_numpy()
    correct_b = scores_b.sort_values("image")["correct"].astype(bool).to_numpy()
    b01 = int(np.sum(~correct_a & correct_b))
    b10 = int(np.sum(correct_a & ~correct_b))
    if b01 + b10 > 0:
        mcnemar_stat = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
        mcnemar_p = 1 - stats.chi2.cdf(mcnemar_stat, df=1)
    else:
        mcnemar_stat, mcnemar_p = 0.0, 1.0

    pooled_std = np.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2)
    cohens_d = float(np.mean(diff) / pooled_std) if pooled_std > 0 else 0.0

    return StatisticalTests(
        paired_ttest={"statistic": float(t_stat), "p_value": float(t_p), "metric": metric},
        wilcoxon={"statistic": float(w_stat), "p_value": float(w_p), "metric": metric},
        mcnemar={
            "statistic": float(mcnemar_stat),
            "p_value": float(mcnemar_p),
            "b01": b01,
            "b10": b10,
        },
        bootstrap_ci={
            "yolov8": bootstrap_ci(a),
            "yolov4": bootstrap_ci(b),
            "difference": bootstrap_ci(diff),
        },
        cohens_d=cohens_d,
    )


def friedman_test(metrics_by_model: dict[str, PrimaryMetrics]) -> dict[str, Any]:
    """Friedman test across models on the 3 primary metrics."""
    models = list(metrics_by_model.keys())
    map50 = [metrics_by_model[m].map50 for m in models]
    prec = [metrics_by_model[m].precision for m in models]
    rec = [metrics_by_model[m].recall for m in models]
    stat, p = stats.friedmanchisquare(map50, prec, rec)
    return {"statistic": float(stat), "p_value": float(p), "models": models}


def log_results(
    output_dir: Path,
    yolov8_metrics: PrimaryMetrics,
    yolov4_metrics: PrimaryMetrics,
    stats_result: StatisticalTests,
    baseline: dict[str, float],
) -> Path:
    """Write JSON + CSV results for the experiment."""
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "primary_metrics": {
            "yolov8": yolov8_metrics.to_dict(),
            "yolov4": yolov4_metrics.to_dict(),
            "roboflow_baseline": baseline,
            "improvement_vs_baseline": {
                "yolov8_map50": yolov8_metrics.map50 - baseline["map50"],
                "yolov4_map50": yolov4_metrics.map50 - baseline["map50"],
            },
        },
        "statistical_tests": stats_result.to_dict(),
        "friedman_test": friedman_test(
            {"yolov8": yolov8_metrics, "yolov4": yolov4_metrics}
        ),
    }

    json_path = output_dir / "experiment_results.json"
    json_path.write_text(json.dumps(summary, indent=2))

    df = pd.DataFrame(
        [
            {"model": "roboflow_baseline", **baseline},
            {"model": "yolov8", **yolov8_metrics.to_dict()},
            {"model": "yolov4", **yolov4_metrics.to_dict()},
        ]
    )
    csv_path = output_dir / "metrics_comparison.csv"
    df.to_csv(csv_path, index=False)

    return json_path
