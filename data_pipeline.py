"""Download PPE datasets from Roboflow and Kaggle."""
from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path

from config import (
    DATA_DIR,
    KAGGLE_DATASETS,
    RAW_DIR,
    ROBOFLOW_API_KEY,
    ROBOFLOW_PROJECT,
    ROBOFLOW_VERSION,
    ROBOFLOW_WORKSPACE,
)


def download_roboflow(output_dir: Path | None = None) -> Path:
    """Download primary Roboflow PPE dataset in YOLOv8 format."""
    if not ROBOFLOW_API_KEY:
        raise EnvironmentError(
            "ROBOFLOW_API_KEY is required. Copy .env.example to .env and set your key."
        )

    from roboflow import Roboflow

    output_dir = output_dir or RAW_DIR / "roboflow"
    output_dir.mkdir(parents=True, exist_ok=True)

    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    version = project.version(ROBOFLOW_VERSION)
    dataset = version.download("yolov8", location=str(output_dir))

    from dataset_utils import find_yolo_dataset_root, fix_data_yaml
    from config import CLASS_NAMES

    root = find_yolo_dataset_root(Path(dataset.location))
    fix_data_yaml(root, CLASS_NAMES)
    return root


def download_kaggle_datasets(output_dir: Path | None = None) -> list[Path]:
    """Download supplementary Kaggle PPE datasets when credentials are configured."""
    username = os.getenv("KAGGLE_USERNAME")
    key = os.getenv("KAGGLE_KEY")
    if not username or not key:
        print("KAGGLE_USERNAME/KAGGLE_KEY not set — skipping Kaggle downloads.")
        return []

    os.environ["KAGGLE_USERNAME"] = username
    os.environ["KAGGLE_KEY"] = key

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()

    output_dir = output_dir or RAW_DIR / "kaggle"
    output_dir.mkdir(parents=True, exist_ok=True)

    downloaded: list[Path] = []
    for slug in KAGGLE_DATASETS:
        owner, name = slug.split("/", 1)
        dest = output_dir / name
        dest.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Kaggle dataset: {slug}")
        api.dataset_download_files(slug, path=str(dest), unzip=True)
        downloaded.append(dest)

    return downloaded


def _find_yolo_root(root: Path) -> Path | None:
    """Locate the YOLO export root containing train/valid splits."""
    candidates = [root]
    if root.is_dir():
        candidates.extend(p for p in root.iterdir() if p.is_dir())
    for candidate in candidates:
        if (candidate / "train" / "images").exists() and (candidate / "valid" / "images").exists():
            return candidate
    return None


def _copy_split(src_images: Path, dst_images: Path, prefix: str) -> int:
    """Copy images and labels from src to dst with optional prefix."""
    src_labels = src_images.parent / "labels"

    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels = dst_images.parent / "labels"
    dst_labels.mkdir(parents=True, exist_ok=True)

    count = 0
    for img in src_images.glob("*"):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        stem = f"{prefix}{img.stem}{img.suffix}"
        shutil.copy2(img, dst_images / stem)
        label = src_labels / f"{img.stem}.txt"
        if label.exists():
            shutil.copy2(label, dst_labels / f"{prefix}{img.stem}.txt")
        count += 1
    return count


def merge_datasets(roboflow_path: Path, kaggle_paths: list[Path], merged_dir: Path) -> Path:
    """Merge Roboflow + Kaggle YOLO datasets into a single training set."""
    from config import CLASS_NAMES, MERGED_DIR

    merged_dir = merged_dir or MERGED_DIR
    for split in ("train", "valid", "test"):
        (merged_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (merged_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    total = {"train": 0, "valid": 0, "test": 0}

    rf_root = _find_yolo_root(roboflow_path)
    if rf_root:
        for split in ("train", "valid", "test"):
            img_dir = rf_root / split / "images"
            if img_dir.exists():
                n = _copy_split(img_dir, merged_dir / split / "images", prefix="rf_")
                total[split] += n

    for idx, kpath in enumerate(kaggle_paths):
        yolo_root = _find_yolo_root(kpath)
        if not yolo_root:
            for zf in kpath.glob("*.zip"):
                extract_to = kpath / zf.stem
                extract_to.mkdir(exist_ok=True)
                with zipfile.ZipFile(zf) as z:
                    z.extractall(extract_to)
                yolo_root = _find_yolo_root(extract_to)
                if yolo_root:
                    break
        if not yolo_root:
            continue

        for split in ("train", "valid", "test"):
            img_dir = yolo_root / split / "images"
            if img_dir.exists():
                n = _copy_split(img_dir, merged_dir / split / "images", prefix=f"kg{idx}_")
                total[split] += n

    data_yaml = merged_dir / "data.yaml"
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {merged_dir.resolve()}",
                "train: train/images",
                "val: valid/images",
                "test: test/images",
                f"nc: {len(CLASS_NAMES)}",
                f"names: {CLASS_NAMES}",
                "",
            ]
        )
    )

    print(f"Merged dataset: train={total['train']}, valid={total['valid']}, test={total['test']}")
    return data_yaml


def prepare_data() -> Path:
    """Full data pipeline: download + merge."""
    from config import MERGED_DIR as merged

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rf_path = download_roboflow()
    kaggle_paths = download_kaggle_datasets()
    return merge_datasets(rf_path, kaggle_paths, merged)


if __name__ == "__main__":
    from config import MERGED_DIR

    yaml_path = prepare_data()
    print(f"Data ready: {yaml_path}")
