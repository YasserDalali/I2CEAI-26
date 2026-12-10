"""Fix Roboflow YOLO export paths and splits for ultralytics training."""
from __future__ import annotations

import random
import shutil
import zipfile
from pathlib import Path

import yaml


def extract_zips(search_dir: Path) -> None:
    for zf in search_dir.rglob("*.zip"):
        dest = zf.parent / zf.stem
        if dest.exists() and any(dest.iterdir()):
            continue
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zf) as z:
            z.extractall(dest)


def find_yolo_dataset_root(search_dir: Path) -> Path:
    """Find folder containing data.yaml or YOLO image splits."""
    extract_zips(search_dir)

    if (search_dir / "data.yaml").exists():
        return search_dir

    for candidate in sorted(search_dir.rglob("*")):
        if candidate.is_dir() and (candidate / "data.yaml").exists():
            return candidate

    for candidate in [search_dir, *search_dir.rglob("*")]:
        if candidate.is_dir() and (candidate / "train" / "images").exists():
            return candidate

    raise FileNotFoundError(f"No dataset root under {search_dir}")


def _count_images(split_dir: Path) -> int:
    img_dir = split_dir / "images"
    if not img_dir.exists():
        return 0
    return len([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}])


def _move_pair(img: Path, dst_images: Path, src_labels: Path, dst_labels: Path) -> None:
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)
    shutil.move(str(img), str(dst_images / img.name))
    label = src_labels / f"{img.stem}.txt"
    if label.exists():
        shutil.move(str(label), str(dst_labels / label.name))


def auto_split_if_needed(dataset_root: Path, seed: int = 42) -> None:
    """
    Roboflow v8 of ppe_detection-dnfen ships all images under test/ only.
    Split into train/valid/test when train is empty.
    """
    train_n = _count_images(dataset_root / "train")
    valid_n = _count_images(dataset_root / "valid")
    test_n = _count_images(dataset_root / "test")

    if train_n > 0 and valid_n > 0:
        return

    if test_n == 0:
        raise FileNotFoundError(f"No images found under {dataset_root}")

    print(f"Auto-splitting {test_n} images (Roboflow export has no train/valid)...")

    test_images = dataset_root / "test" / "images"
    test_labels = dataset_root / "test" / "labels"
    images = sorted(
        p for p in test_images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )

    rng = random.Random(seed)
    rng.shuffle(images)

    n = len(images)
    n_train = int(n * 0.70)
    n_valid = int(n * 0.20)
    splits = {
        "train": images[:n_train],
        "valid": images[n_train : n_train + n_valid],
        "test": images[n_train + n_valid :],
    }

    for split, files in splits.items():
        dst_img = dataset_root / split / "images"
        dst_lbl = dataset_root / split / "labels"
        for f in list(files):
            _move_pair(f, dst_img, test_labels, dst_lbl)

    print(f"  train={len(splits['train'])}, valid={len(splits['valid'])}, test={len(splits['test'])}")


def ensure_valid_split(dataset_root: Path) -> None:
    valid = dataset_root / "valid" / "images"
    val = dataset_root / "val" / "images"
    if valid.exists():
        return
    if val.exists():
        link = dataset_root / "valid"
        if not link.exists():
            link.symlink_to("val", target_is_directory=True)


def fix_data_yaml(dataset_root: Path, class_names: list[str] | None = None) -> Path:
    """Rewrite data.yaml with correct absolute paths."""
    auto_split_if_needed(dataset_root)
    ensure_valid_split(dataset_root)

    src_yaml = dataset_root / "data.yaml"
    meta = yaml.safe_load(src_yaml.read_text()) if src_yaml.exists() else {}

    if class_names is None:
        class_names = meta.get("names", [])

    fixed = {
        "path": str(dataset_root.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": meta.get("nc", len(class_names)),
        "names": class_names or meta.get("names", []),
    }

    src_yaml.write_text(yaml.dump(fixed, default_flow_style=False, sort_keys=False))
    return src_yaml


def prepare_roboflow_dataset(download_location: Path) -> tuple[Path, Path]:
    """Full post-download fix: find root, split if needed, fix yaml."""
    root = find_yolo_dataset_root(download_location)
    data_yaml = fix_data_yaml(root)
    return root, data_yaml
