"""Shared dataset resolution, metadata, and NFR threshold constants."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "Naruto.v1-naruto.yolov8"
DEFAULT_RESOLVED_YAML = PROJECT_ROOT / "configs" / "data_resolved.yaml"

NFR_MAP50_TARGET = 0.85
NFR_CLASS_RECALL_TARGET = 0.80
NFR_QUANT_DROP_MAX = 0.05

KOREAN_CLASS_NAMES: Dict[str, str] = {
    "bird": "새(유)",
    "boar": "돼지(해)",
    "dog": "개(술)",
    "dragon": "용(진)",
    "hare": "토끼(묘)",
    "horse": "말(오)",
    "monkey": "원숭이(신)",
    "ox": "소(축)",
    "ram": "양(미)",
    "rat": "쥐(자)",
    "snake": "뱀(사)",
    "tiger": "호랑이(인)",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _resolve_split_images_dir(dataset_dir: Path, raw_entry: Optional[str], candidates: List[str]) -> Optional[Path]:
    """Resolve an image directory entry from data.yaml or common split folder names."""
    if raw_entry:
        raw_path = Path(raw_entry)
        if raw_path.is_absolute() and raw_path.exists():
            return raw_path
        # Handle Roboflow '../train/images' style relative to data.yaml or dataset_dir
        rel_clean = raw_entry.replace("\\", "/")
        while rel_clean.startswith("../"):
            rel_clean = rel_clean[3:]
        for base in (dataset_dir, dataset_dir.parent):
            cand = (base / raw_entry).resolve()
            if cand.exists():
                return cand
            cand2 = (base / rel_clean).resolve()
            if cand2.exists():
                return cand2
    for name in candidates:
        cand = (dataset_dir / name / "images").resolve()
        if cand.exists():
            return cand
        cand_flat = (dataset_dir / name).resolve()
        if cand_flat.exists() and (cand_flat / "labels").exists():
            return cand_flat
    return None


def resolve_data_yaml(dataset_input: str | Path, out_path: Optional[Path] = None) -> Path:
    """Resolve dataset paths into an absolute-path Ultralytics YAML file.

    Accepts either a dataset directory containing `data.yaml` or a path to `data.yaml`.
    """
    src = Path(dataset_input)
    if not src.is_absolute():
        src = (PROJECT_ROOT / src).resolve()

    if src.is_dir():
        yaml_path = src / "data.yaml"
        dataset_dir = src
    else:
        yaml_path = src
        dataset_dir = src.parent

    if not yaml_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f) or {}

    if raw_cfg.get("path"):
        cfg_base = Path(str(raw_cfg["path"]))
        if not cfg_base.is_absolute():
            cfg_base = (yaml_path.parent / cfg_base).resolve()
        if cfg_base.exists():
            dataset_dir = cfg_base

    names = raw_cfg.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names.keys(), key=lambda x: int(x))]
    if not isinstance(names, list) or not names:
        raise ValueError(f"Invalid or missing 'names' in {yaml_path}")

    train_dir = _resolve_split_images_dir(dataset_dir, raw_cfg.get("train"), ["train"])
    val_dir = _resolve_split_images_dir(dataset_dir, raw_cfg.get("val"), ["valid", "val"])
    test_dir = _resolve_split_images_dir(dataset_dir, raw_cfg.get("test"), ["test"])

    if train_dir is None or val_dir is None:
        raise FileNotFoundError(
            f"Could not resolve train/val image dirs inside {dataset_dir} "
            f"(train={train_dir}, val={val_dir})"
        )

    def _rel_to_dataset(p: Path) -> str:
        try:
            return p.relative_to(dataset_dir).as_posix()
        except ValueError:
            return p.as_posix()

    resolved_cfg = {
        "path": dataset_dir.resolve().as_posix(),
        "train": _rel_to_dataset(train_dir),
        "val": _rel_to_dataset(val_dir),
        "nc": len(names),
        "names": list(names),
    }
    if test_dir is not None:
        resolved_cfg["test"] = _rel_to_dataset(test_dir)

    target_yaml = Path(out_path) if out_path else DEFAULT_RESOLVED_YAML
    if not target_yaml.is_absolute():
        target_yaml = (PROJECT_ROOT / target_yaml).resolve()
    target_yaml.parent.mkdir(parents=True, exist_ok=True)

    with open(target_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved_cfg, f, sort_keys=False, allow_unicode=True)

    return target_yaml


def load_class_names(data_yaml: Path) -> List[str]:
    """Load ordered class names from a YOLO data YAML file."""
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    names = cfg.get("names")
    if isinstance(names, dict):
        return [names[k] for k in sorted(names.keys(), key=lambda x: int(x))]
    if isinstance(names, list):
        return [str(n) for n in names]
    raise ValueError(f"Cannot parse class names from {data_yaml}")


def get_split_dirs(data_yaml: Path) -> Dict[str, Tuple[Path, Path]]:
    """Return {split: (images_dir, labels_dir)} for existing splits in a resolved data.yaml."""
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    base = Path(cfg.get("path", data_yaml.parent))
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()

    splits: Dict[str, Tuple[Path, Path]] = {}
    for split in ("train", "val", "test"):
        entry = cfg.get(split)
        if not entry:
            continue
        img_dir = Path(entry)
        if not img_dir.is_absolute():
            img_dir = (base / img_dir).resolve()
        if not img_dir.exists():
            continue
        if img_dir.name == "images":
            lbl_dir = img_dir.parent / "labels"
        else:
            lbl_dir = img_dir.parent / "labels"
        splits[split] = (img_dir, lbl_dir)
    return splits


def list_images(images_dir: Path) -> List[Path]:
    """Return sorted list of image files in a directory."""
    return sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
