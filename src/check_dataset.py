"""Dataset diagnostic & visualization CLI for Naruto hand-sign YOLO datasets."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_utils import (
    DEFAULT_DATASET_DIR,
    DEFAULT_RESOLVED_YAML,
    KOREAN_CLASS_NAMES,
    get_split_dirs,
    list_images,
    load_class_names,
    resolve_data_yaml,
)


def _audit_split(
    split_name: str,
    images_dir: Path,
    labels_dir: Path,
    names: List[str],
    brightness_samples: int = 300,
    seed: int = 42,
) -> Dict[str, Any]:
    """Audit image/label integrity, class balance, bbox stats, and source diversity."""
    images = list_images(images_dir)
    image_stems = {p.stem: p for p in images}

    label_files = sorted(labels_dir.glob("*.txt")) if labels_dir.exists() else []
    label_stems = {p.stem: p for p in label_files}

    missing_labels = sorted(set(image_stems.keys()) - set(label_stems.keys()))
    orphan_labels = sorted(set(label_stems.keys()) - set(image_stems.keys()))

    class_counts: Counter[int] = Counter()
    empty_labels = 0
    multi_box_images = 0
    invalid_lines = 0
    out_of_range_classes = 0
    total_boxes = 0
    bbox_areas: List[float] = []
    mac_nodes: Counter[str] = Counter()
    resolutions: Counter[str] = Counter()

    for stem, lbl_path in label_stems.items():
        with open(lbl_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if not lines:
            empty_labels += 1
            continue
        if len(lines) > 1:
            multi_box_images += 1

        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                invalid_lines += 1
                continue
            try:
                cls_id = int(float(parts[0]))
                xc, yc, w, h = (float(x) for x in parts[1:])
            except ValueError:
                invalid_lines += 1
                continue

            if cls_id < 0 or cls_id >= len(names):
                out_of_range_classes += 1
                continue
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                invalid_lines += 1
                continue

            class_counts[cls_id] += 1
            total_boxes += 1
            bbox_areas.append(w * h)

    for img_path in images:
        m = re.search(r"-([0-9a-fA-F]{12})_", img_path.name)
        mac_nodes[m.group(1).lower() if m else "unknown"] += 1

    # Resolution & brightness check on deterministic sample
    rng = random.Random(seed)
    sample_imgs = images if len(images) <= brightness_samples else rng.sample(images, brightness_samples)
    brightness_means: List[float] = []
    for img_path in sample_imgs:
        try:
            with Image.open(img_path) as im:
                resolutions[f"{im.width}x{im.height}"] += 1
        except Exception:
            resolutions["unreadable"] += 1
        bgr = cv2.imread(str(img_path))
        if bgr is not None:
            brightness_means.append(float(bgr.mean()))

    per_class = {names[i]: int(class_counts[i]) for i in range(len(names))}
    nonzero_counts = [v for v in per_class.values() if v > 0]
    imbalance_ratio = (
        round(max(per_class.values()) / min(nonzero_counts), 2)
        if nonzero_counts and min(nonzero_counts) > 0
        else None
    )

    area_stats = {}
    if bbox_areas:
        arr = np.array(bbox_areas, dtype=np.float64)
        area_stats = {
            "min": round(float(arr.min()), 4),
            "p10": round(float(np.percentile(arr, 10)), 4),
            "median": round(float(np.median(arr)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
            "max": round(float(arr.max()), 4),
        }

    brightness_stats = {}
    if brightness_means:
        barr = np.array(brightness_means, dtype=np.float64)
        brightness_stats = {
            "sampled": len(brightness_means),
            "min": round(float(barr.min()), 1),
            "p10": round(float(np.percentile(barr, 10)), 1),
            "median": round(float(np.median(barr)), 1),
            "p90": round(float(np.percentile(barr, 90)), 1),
            "max": round(float(barr.max()), 1),
            "dark_under_50_pct": round(float((barr < 50.0).mean() * 100.0), 2),
        }

    return {
        "split": split_name,
        "images_count": len(images),
        "labels_count": len(label_files),
        "missing_labels_count": len(missing_labels),
        "orphan_labels_count": len(orphan_labels),
        "empty_labels_count": empty_labels,
        "multi_box_images_count": multi_box_images,
        "invalid_lines_count": invalid_lines,
        "out_of_range_classes_count": out_of_range_classes,
        "total_boxes": total_boxes,
        "per_class_counts": per_class,
        "imbalance_ratio": imbalance_ratio,
        "bbox_area_stats": area_stats,
        "sampled_resolutions": dict(resolutions),
        "brightness_stats": brightness_stats,
        "uuid_mac_nodes": dict(mac_nodes),
    }


def _plot_class_distribution(splits_data: Dict[str, Dict[str, Any]], names: List[str], out_path: Path) -> None:
    """Save grouped bar chart of per-class counts across splits."""
    split_order = [s for s in ("train", "val", "test") if s in splits_data]
    x = np.arange(len(names))
    width = 0.8 / max(1, len(split_order))
    colors = {"train": "#2b6cb0", "val": "#38a169", "test": "#dd6b20"}

    fig, ax = plt.subplots(figsize=(13, 5.5))
    for idx, split in enumerate(split_order):
        counts = [splits_data[split]["per_class_counts"].get(cls_name, 0) for cls_name in names]
        offset = (idx - (len(split_order) - 1) / 2.0) * width
        bars = ax.bar(x + offset, counts, width=width, label=split, color=colors.get(split, "#718096"))
        if split == "train":
            for bar, val in zip(bars, counts):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 4,
                    str(val),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=10)
    ax.set_ylabel("Bounding Box Count")
    ax.set_title("Naruto Hand-Sign Dataset Class Distribution by Split")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_sample_grid(
    images_dir: Path,
    labels_dir: Path,
    names: List[str],
    out_path: Path,
) -> None:
    """Save a 3x4 grid showing one ground-truth annotated sample per class."""
    chosen: Dict[int, Tuple[Path, List[Tuple[int, float, float, float, float]]]] = {}
    for img_path in list_images(images_dir):
        if len(chosen) == len(names):
            break
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        with open(lbl_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if not lines:
            continue
        boxes = []
        primary_cls: Optional[int] = None
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5:
                continue
            cls_id = int(float(parts[0]))
            xc, yc, w, h = (float(v) for v in parts[1:])
            boxes.append((cls_id, xc, yc, w, h))
            if primary_cls is None:
                primary_cls = cls_id
        if primary_cls is not None and primary_cls not in chosen:
            chosen[primary_cls] = (img_path, boxes)

    fig, axes = plt.subplots(3, 4, figsize=(14, 10.5))
    axes_flat = axes.flatten()
    for cls_id, ax in enumerate(axes_flat):
        ax.axis("off")
        if cls_id >= len(names) or cls_id not in chosen:
            ax.set_title(f"{cls_id}: {names[cls_id]} (no sample)" if cls_id < len(names) else "")
            continue
        img_path, boxes = chosen[cls_id]
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h_img, w_img = rgb.shape[:2]
        for b_cls, xc, yc, bw, bh in boxes:
            x1 = int((xc - bw / 2.0) * w_img)
            y1 = int((yc - bh / 2.0) * h_img)
            x2 = int((xc + bw / 2.0) * w_img)
            y2 = int((yc + bh / 2.0) * h_img)
            cv2.rectangle(rgb, (x1, y1), (x2, y2), (0, 230, 118), 3)
        ax.imshow(rgb)
        ax.set_title(f"[{cls_id}] {names[cls_id]}", fontsize=11, fontweight="bold")

    fig.suptitle("Sample Ground-Truth Bounding Boxes (12 Classes)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _build_warnings(splits_data: Dict[str, Dict[str, Any]]) -> List[str]:
    """Generate actionable domain-shift and imbalance diagnostics."""
    warnings: List[str] = []
    train = splits_data.get("train")
    if not train:
        return warnings

    macs = train.get("uuid_mac_nodes", {})
    real_macs = [k for k in macs.keys() if k != "unknown"]
    if len(real_macs) == 1:
        warnings.append(
            f"Single-source domain risk: 100% of train images share UUIDv1 MAC '{real_macs[0]}' "
            "(likely one person / one background / one shirt). Strong domain augmentations and "
            "team-captured webcam calibration/fine-tuning data (WBS 1.2 / 6.1) are recommended."
        )

    if train.get("multi_box_images_count", 0) == 0:
        warnings.append(
            "Single-hand centered dataset: train has 0 multi-box images, whereas 1:1 webcam gameplay "
            "places 1P (left) and 2P (right) simultaneously with smaller off-center hands."
        )

    ratio = train.get("imbalance_ratio")
    if ratio is not None and ratio > 2.0:
        counts = train["per_class_counts"]
        min_cls = min(counts, key=counts.get)
        max_cls = max(counts, key=counts.get)
        warnings.append(
            f"Class imbalance ({ratio}x): '{min_cls}' ({counts[min_cls]}) vs '{max_cls}' ({counts[max_cls]}). "
            "Monitor per-class recall for minority classes (hare, bird, rat) against NFR-01 (>= 0.80)."
        )

    if train.get("missing_labels_count", 0) > 0 or train.get("invalid_lines_count", 0) > 0:
        warnings.append(
            f"Label integrity issues in train: missing={train['missing_labels_count']}, "
            f"invalid_lines={train['invalid_lines_count']}."
        )
    return warnings


def _write_markdown_report(summary: Dict[str, Any], out_path: Path) -> None:
    """Write a readable Markdown summary of the dataset audit."""
    names: List[str] = summary["classes"]
    splits: Dict[str, Dict[str, Any]] = summary["splits"]
    split_order = [s for s in ("train", "val", "test") if s in splits]

    lines: List[str] = [
        "# Naruto Hand-Sign Dataset Diagnostic Report",
        "",
        f"- **Resolved YAML**: `{summary['resolved_yaml']}`",
        f"- **Classes ({len(names)})**: {', '.join(names)}",
        "",
        "## Split Overview",
        "",
        "| Split | Images | Labels | Boxes | Empty | Multi-Box | Invalid | Imbalance Ratio | Median Area |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in split_order:
        d = splits[s]
        med_area = d["bbox_area_stats"].get("median", "-")
        ratio = d["imbalance_ratio"] if d["imbalance_ratio"] is not None else "-"
        lines.append(
            f"| {s} | {d['images_count']} | {d['labels_count']} | {d['total_boxes']} | "
            f"{d['empty_labels_count']} | {d['multi_box_images_count']} | {d['invalid_lines_count']} | "
            f"{ratio} | {med_area} |"
        )

    lines.extend([
        "",
        "## Per-Class Distribution",
        "",
        "| ID | Class | Korean | " + " | ".join(s.capitalize() for s in split_order) + " | Total |",
        "|---:|---|---|" + "|".join("---:" for _ in split_order) + "|---:|",
    ])
    for idx, cls_name in enumerate(names):
        ko = KOREAN_CLASS_NAMES.get(cls_name, "-")
        row_counts = [splits[s]["per_class_counts"].get(cls_name, 0) for s in split_order]
        total = sum(row_counts)
        lines.append(
            f"| {idx} | {cls_name} | {ko} | "
            + " | ".join(str(c) for c in row_counts)
            + f" | {total} |"
        )

    if summary["warnings"]:
        lines.extend(["", "## Diagnostic Warnings (Why Real-World Webcam Accuracy Drops)", ""])
        for w in summary["warnings"]:
            lines.append(f"- **WARNING**: {w}")

    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_check(
    dataset_input: str | Path,
    out_dir: Path,
    resolved_yaml_path: Optional[Path] = None,
    no_plot: bool = False,
    brightness_samples: int = 300,
) -> Dict[str, Any]:
    """Run full dataset resolution, audit, reporting, and optional visualization."""
    resolved_yaml = resolve_data_yaml(dataset_input, out_path=resolved_yaml_path)
    names = load_class_names(resolved_yaml)
    split_dirs = get_split_dirs(resolved_yaml)

    splits_data: Dict[str, Dict[str, Any]] = {}
    for split_name, (img_dir, lbl_dir) in split_dirs.items():
        splits_data[split_name] = _audit_split(
            split_name, img_dir, lbl_dir, names, brightness_samples=brightness_samples
        )

    warnings = _build_warnings(splits_data)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "resolved_yaml": str(resolved_yaml),
        "num_classes": len(names),
        "classes": names,
        "splits": splits_data,
        "warnings": warnings,
    }

    json_path = out_dir / "dataset_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md_path = out_dir / "dataset_summary.md"
    _write_markdown_report(summary, md_path)

    if not no_plot:
        _plot_class_distribution(splits_data, names, out_dir / "class_distribution.png")
        sample_split = "train" if "train" in split_dirs else next(iter(split_dirs))
        img_dir, lbl_dir = split_dirs[sample_split]
        _plot_sample_grid(img_dir, lbl_dir, names, out_dir / "sample_grid.png")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Naruto YOLOv8 dataset and resolve data.yaml.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DEFAULT_DATASET_DIR),
        help="Path to dataset directory or data.yaml",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(PROJECT_ROOT / "results" / "dataset_report"),
        help="Output directory for summary JSON/MD and plots",
    )
    parser.add_argument(
        "--resolved-yaml",
        type=str,
        default=str(DEFAULT_RESOLVED_YAML),
        help="Destination path for resolved data_resolved.yaml",
    )
    parser.add_argument("--no-plot", action="store_true", help="Skip generating PNG plots")
    parser.add_argument(
        "--brightness-samples",
        type=int,
        default=300,
        help="Number of images per split to sample for brightness & resolution checks",
    )
    args = parser.parse_args()

    summary = run_check(
        dataset_input=args.dataset,
        out_dir=Path(args.out_dir),
        resolved_yaml_path=Path(args.resolved_yaml),
        no_plot=args.no_plot,
        brightness_samples=args.brightness_samples,
    )

    print(f"Resolved data YAML : {summary['resolved_yaml']}")
    print(f"Classes ({summary['num_classes']})     : {', '.join(summary['classes'])}")
    for split_name, d in summary["splits"].items():
        print(
            f"  [{split_name:5s}] imgs={d['images_count']:4d} lbls={d['labels_count']:4d} "
            f"boxes={d['total_boxes']:4d} empty={d['empty_labels_count']} "
            f"multi={d['multi_box_images_count']} imbalance={d['imbalance_ratio']}"
        )
    if summary["warnings"]:
        print("\nWarnings:")
        for w in summary["warnings"]:
            print(f"  - {w}")
    print(f"\nReport saved to    : {Path(args.out_dir).resolve()}")


if __name__ == "__main__":
    main()
