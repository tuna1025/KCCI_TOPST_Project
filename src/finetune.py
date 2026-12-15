"""Merge custom webcam captures with base dataset using background destruction & cross-domain mixing."""

from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import yaml

import cv2
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.compare_metrics import generate_comparison
from src.dataset_utils import (
    DEFAULT_DATASET_DIR,
    get_split_dirs,
    list_images,
    load_class_names,
    resolve_data_yaml,
)
from src.evaluate import evaluate_model


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _read_yolo_boxes(lbl_path: Path) -> List[Tuple[int, float, float, float, float]]:
    if not lbl_path.exists():
        return []
    boxes: List[Tuple[int, float, float, float, float]] = []
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        parts = ln.split()
        if len(parts) != 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            xc, yc, bw, bh = (float(v) for v in parts[1:])
            boxes.append((cls_id, xc, yc, bw, bh))
        except ValueError:
            continue
    return boxes


def _write_yolo_boxes(lbl_path: Path, boxes: List[Tuple[int, float, float, float, float]]) -> None:
    lines = [f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in boxes]
    lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _discover_custom_pairs(custom_dir: Path) -> List[Tuple[Path, Path, int]]:
    """Return list of (image_path, label_path, primary_class_id) from custom_dir."""
    img_dir = custom_dir / "images" if (custom_dir / "images").exists() else custom_dir
    lbl_dir = custom_dir / "labels" if (custom_dir / "labels").exists() else custom_dir

    pairs: List[Tuple[Path, Path, int]] = []
    for img_path in list_images(img_dir):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        boxes = _read_yolo_boxes(lbl_path)
        if not boxes:
            continue
        pairs.append((img_path, lbl_path, boxes[0][0]))
    return pairs


def _make_feathered_mask(h: int, w: int, feather_ratio: float = 0.14) -> np.ndarray:
    """Create smooth [0, 1] float32 mask (1.0 in core, cosine ramp to 0.0 at edges)."""
    h = max(1, h)
    w = max(1, w)
    fx = max(1, int(round(w * feather_ratio)))
    fy = max(1, int(round(h * feather_ratio)))

    wx = np.ones(w, dtype=np.float32)
    if fx * 2 < w:
        ramp_x = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fx, dtype=np.float32)))
        wx[:fx] = ramp_x
        wx[-fx:] = ramp_x[::-1]

    wy = np.ones(h, dtype=np.float32)
    if fy * 2 < h:
        ramp_y = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, fy, dtype=np.float32)))
        wy[:fy] = ramp_y
        wy[-fy:] = ramp_y[::-1]

    return np.outer(wy, wx).astype(np.float32)


def _random_synthetic_bg(h: int, w: int, rng: random.Random) -> np.ndarray:
    """Generate a random smooth gradient or noisy solid background canvas."""
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    if rng.random() < 0.6:
        c1 = np_rng.integers(25, 230, size=(3,)).astype(np.float32)
        c2 = np_rng.integers(25, 230, size=(3,)).astype(np.float32)
        if rng.random() < 0.5:
            t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        else:
            t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        canvas = c1 * (1.0 - t) + c2 * t
        canvas = np.broadcast_to(canvas, (h, w, 3)).copy()
    else:
        col = np_rng.integers(30, 225, size=(1, 1, 3)).astype(np.float32)
        canvas = np.broadcast_to(col, (h, w, 3)).copy()
    noise = np_rng.normal(0.0, 9.0, size=(h, w, 3)).astype(np.float32)
    return np.clip(canvas + noise, 0, 255).astype(np.uint8)


def _make_bg_destroyed(
    img_bgr: np.ndarray,
    boxes: List[Tuple[int, float, float, float, float]],
    rng: random.Random,
) -> np.ndarray:
    """Replace background outside hand bbox(es) so model ignores room/shirt context."""
    h, w = img_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    for _, xc, yc, bw, bh in boxes:
        ew = min(1.0, bw * 1.18)
        eh = min(1.0, bh * 1.18)
        x1 = max(0, int(round((xc - ew / 2.0) * w)))
        y1 = max(0, int(round((yc - eh / 2.0) * h)))
        x2 = min(w, int(round((xc + ew / 2.0) * w)))
        y2 = min(h, int(round((yc + eh / 2.0) * h)))
        if x2 > x1 and y2 > y1:
            patch = _make_feathered_mask(y2 - y1, x2 - x1, feather_ratio=0.14)
            mask[y1:y2, x1:x2] = np.maximum(mask[y1:y2, x1:x2], patch)

    mode = rng.random()
    if mode < 0.45:
        # Heavily blurred + hue/brightness shifted version of original background
        small = cv2.resize(img_bgr, (max(32, w // 8), max(32, h // 8)), interpolation=cv2.INTER_AREA)
        bg = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        bg = cv2.GaussianBlur(bg, (35, 35), 0)
        hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + rng.randint(15, 165)) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] + rng.randint(-40, 50), 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] + rng.randint(-45, 45), 0, 255)
        bg = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    else:
        bg = _random_synthetic_bg(h, w, rng)

    m3 = mask[..., None]
    out = img_bgr.astype(np.float32) * m3 + bg.astype(np.float32) * (1.0 - m3)
    return np.clip(out, 0, 255).astype(np.uint8)


def _extract_clean_bg(
    custom_img: np.ndarray,
    custom_boxes: List[Tuple[int, float, float, float, float]],
    target_size: Tuple[int, int] = (960, 540),
) -> np.ndarray:
    """Create a hand-free user-room canvas by inpainting out the hand bbox region."""
    tw, th = target_size
    resized = cv2.resize(custom_img, (tw, th), interpolation=cv2.INTER_AREA)
    # Inpaint on 0.5x canvas for speed and smooth fill
    sw, sh = tw // 2, th // 2
    small = cv2.resize(resized, (sw, sh), interpolation=cv2.INTER_AREA)
    mask = np.zeros((sh, sw), dtype=np.uint8)
    for _, xc, yc, bw, bh in custom_boxes:
        ew = min(1.0, bw * 1.30)
        eh = min(1.0, bh * 1.30)
        x1 = max(0, int(round((xc - ew / 2.0) * sw)))
        y1 = max(0, int(round((yc - eh / 2.0) * sh)))
        x2 = min(sw, int(round((xc + ew / 2.0) * sw)))
        y2 = min(sh, int(round((yc + eh / 2.0) * sh)))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255

    inpainted = cv2.inpaint(small, mask, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    return cv2.resize(inpainted, (tw, th), interpolation=cv2.INTER_LINEAR)


def _paste_hand_on_bg(
    src_img: np.ndarray,
    src_box: Tuple[int, float, float, float, float],
    bg_canvas: np.ndarray,
    rng: random.Random,
) -> Tuple[np.ndarray, Tuple[int, float, float, float, float]]:
    """Paste a hand crop from src_img onto bg_canvas with feathered edges and exact bbox."""
    src_h, src_w = src_img.shape[:2]
    cls_id, xc, yc, bw, bh = src_box

    hx1 = max(0, int(round((xc - bw / 2.0) * src_w)))
    hy1 = max(0, int(round((yc - bh / 2.0) * src_h)))
    hx2 = min(src_w, int(round((xc + bw / 2.0) * src_w)))
    hy2 = min(src_h, int(round((yc + bh / 2.0) * src_h)))
    hand_w = max(8, hx2 - hx1)
    hand_h = max(8, hy2 - hy1)

    pad_x = int(round(hand_w * 0.14))
    pad_y = int(round(hand_h * 0.14))
    cx1 = max(0, hx1 - pad_x)
    cy1 = max(0, hy1 - pad_y)
    cx2 = min(src_w, hx2 + pad_x)
    cy2 = min(src_h, hy2 + pad_y)

    crop = src_img[cy1:cy2, cx1:cx2]
    crop_h, crop_w = crop.shape[:2]

    rel_x1 = (hx1 - cx1) / float(crop_w)
    rel_y1 = (hy1 - cy1) / float(crop_h)
    rel_x2 = (hx2 - cx1) / float(crop_w)
    rel_y2 = (hy2 - cy1) / float(crop_h)

    if rng.random() < 0.5:
        crop = cv2.flip(crop, 1)
        rel_x1, rel_x2 = 1.0 - rel_x2, 1.0 - rel_x1

    # Mild brightness/contrast jitter to match ambient webcam lighting
    alpha = rng.uniform(0.85, 1.15)
    beta = rng.uniform(-18.0, 18.0)
    crop = np.clip(crop.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    bg_h, bg_w = bg_canvas.shape[:2]
    target_dim = rng.uniform(0.24, 0.48) * float(min(bg_h, bg_w))
    scale = target_dim / float(max(crop_w, crop_h))
    new_w = max(24, min(bg_w - 8, int(round(crop_w * scale))))
    new_h = max(24, min(bg_h - 8, int(round(crop_h * scale))))
    crop_rs = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    px = rng.randint(4, bg_w - new_w - 4)
    py = rng.randint(4, bg_h - new_h - 4)

    mask = _make_feathered_mask(new_h, new_w, feather_ratio=0.12)[..., None]
    out = bg_canvas.copy()
    roi = out[py : py + new_h, px : px + new_w].astype(np.float32)
    blended = crop_rs.astype(np.float32) * mask + roi * (1.0 - mask)
    out[py : py + new_h, px : px + new_w] = np.clip(blended, 0, 255).astype(np.uint8)

    bx1 = px + rel_x1 * new_w
    by1 = py + rel_y1 * new_h
    bx2 = px + rel_x2 * new_w
    by2 = py + rel_y2 * new_h

    out_xc = ((bx1 + bx2) / 2.0) / float(bg_w)
    out_yc = ((by1 + by2) / 2.0) / float(bg_h)
    out_bw = (bx2 - bx1) / float(bg_w)
    out_bh = (by2 - by1) / float(bg_h)
    return out, (cls_id, out_xc, out_yc, out_bw, out_bh)


def _save_preview_grid(
    samples: List[Tuple[np.ndarray, List[Tuple[int, float, float, float, float]], str]],
    names: List[str],
    out_path: Path,
) -> None:
    """Save a 3x4 sanity grid of synthetic / bg-destroyed samples with GT boxes."""
    if not samples:
        return
    cols, rows = 4, 3
    cell_w, cell_h = 320, 220
    canvas = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
    for idx, (img, boxes, tag) in enumerate(samples[: cols * rows]):
        r, c = divmod(idx, cols)
        vis = img.copy()
        ih, iw = vis.shape[:2]
        for cls_id, xc, yc, bw, bh in boxes:
            x1 = int((xc - bw / 2.0) * iw)
            y1 = int((yc - bh / 2.0) * ih)
            x2 = int((xc + bw / 2.0) * iw)
            y2 = int((yc + bh / 2.0) * ih)
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 230, 118), 3)
            cls_name = names[cls_id] if 0 <= cls_id < len(names) else str(cls_id)
            cv2.putText(vis, f"{cls_name} ({tag})", (max(6, x1), max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 118), 2)
        thumb = cv2.resize(vis, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        canvas[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = thumb
    cv2.imwrite(str(out_path), canvas)


def build_merged_dataset(
    base_dataset: str | Path,
    custom_dir: str | Path,
    merged_dir: str | Path,
    custom_repeat: int = 5,
    target_custom_per_class: int = 45,
    bg_destroy_ratio: float = 0.0,
    cross_domain_per_class: int = 0,
    custom_val_ratio: float = 0.15,
    allow_partial_classes: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build merged dataset with balanced custom sampling and optional bg-destroy / cross-domain mixing."""
    base_yaml = resolve_data_yaml(base_dataset)
    names = load_class_names(base_yaml)
    split_dirs = get_split_dirs(base_yaml)

    c_dir = Path(custom_dir)
    if not c_dir.is_absolute():
        c_dir = (PROJECT_ROOT / c_dir).resolve()
    if not c_dir.exists():
        raise FileNotFoundError(
            f"Custom data directory not found: {c_dir}. Run src/collect_data.py first."
        )

    custom_pairs = _discover_custom_pairs(c_dir)
    if not custom_pairs:
        raise RuntimeError(f"No labeled image pairs found in {c_dir}")

    present_cls_ids = {cls_id for _, _, cls_id in custom_pairs}
    missing_classes = [names[i] for i in range(len(names)) if i not in present_cls_ids]
    if missing_classes and not allow_partial_classes:
        raise RuntimeError(
            f"Partial-class cannibalization guard: {len(missing_classes)}/12 classes have 0 images in {c_dir}: "
            f"{missing_classes}. Collect ~25-35 frames per missing class using `src/collect_data.py --out-dir {c_dir.name}` "
            "(with Auto-Box tight hand tracking), or pass --allow-partial-classes to override."
        )

    m_dir = Path(merged_dir)
    if not m_dir.is_absolute():
        m_dir = (PROJECT_ROOT / m_dir).resolve()
    if m_dir.exists():
        shutil.rmtree(m_dir)

    for sub in ("train", "val", "test", "custom_val"):
        (m_dir / sub / "images").mkdir(parents=True, exist_ok=True)
        (m_dir / sub / "labels").mkdir(parents=True, exist_ok=True)

    # Link base train/val/test without modifying original dataset
    base_counts: Dict[str, int] = {}
    base_train_by_cls: Dict[int, List[Tuple[Path, Tuple[int, float, float, float, float]]]] = defaultdict(list)

    for split_name in ("train", "val", "test"):
        if split_name not in split_dirs:
            continue
        src_img_dir, src_lbl_dir = split_dirs[split_name]
        dst_img_dir = m_dir / split_name / "images"
        dst_lbl_dir = m_dir / split_name / "labels"
        cnt = 0
        for img_path in list_images(src_img_dir):
            _link_or_copy(img_path, dst_img_dir / img_path.name)
            lbl_path = src_lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                _link_or_copy(lbl_path, dst_lbl_dir / lbl_path.name)
                if split_name == "train":
                    boxes = _read_yolo_boxes(lbl_path)
                    if boxes:
                        base_train_by_cls[boxes[0][0]].append((img_path, boxes[0]))
            cnt += 1
        base_counts[split_name] = cnt

    # Deterministic per-class split for custom_train vs custom_val
    rng = random.Random(seed)
    by_cls: Dict[int, List[Tuple[Path, Path]]] = defaultdict(list)
    for img_p, lbl_p, cls_id in custom_pairs:
        by_cls[cls_id].append((img_p, lbl_p))

    custom_train_by_cls: Dict[int, List[Tuple[Path, Path]]] = {}
    custom_val: List[Tuple[Path, Path]] = []
    per_class_custom: Dict[str, Dict[str, int]] = {}

    for cls_id, items in sorted(by_cls.items()):
        items_sorted = sorted(items, key=lambda x: x[0].name)
        rng.shuffle(items_sorted)
        if len(items_sorted) >= 4 and custom_val_ratio > 0.0:
            n_val = max(1, round(len(items_sorted) * custom_val_ratio))
        else:
            n_val = 0
        val_part = items_sorted[:n_val]
        train_part = items_sorted[n_val:]
        custom_val.extend(val_part)
        custom_train_by_cls[cls_id] = train_part
        cls_label = names[cls_id] if 0 <= cls_id < len(names) else str(cls_id)
        per_class_custom[cls_label] = {"train_unique": len(train_part), "val_unique": len(val_part)}

    # Build clean user-room canvases only when cross_domain_per_class > 0
    all_custom_train = [pair for plist in custom_train_by_cls.values() for pair in plist]
    clean_room_canvases: List[np.ndarray] = []
    if cross_domain_per_class > 0:
        bg_source_pool = rng.sample(all_custom_train, min(24, len(all_custom_train)))
        for img_p, lbl_p in bg_source_pool:
            im = cv2.imread(str(img_p))
            boxes = _read_yolo_boxes(lbl_p)
            if im is not None and boxes:
                clean_room_canvases.append(_extract_clean_bg(im, boxes))

    preview_samples: Dict[int, Tuple[np.ndarray, List[Tuple[int, float, float, float, float]], str]] = {}

    # 1) Balanced custom train + background destruction
    custom_train_written = 0
    for cls_id, items in sorted(custom_train_by_cls.items()):
        if not items:
            continue
        if target_custom_per_class > 0:
            chosen_seq = [items[i % len(items)] for i in range(target_custom_per_class)]
        else:
            chosen_seq = [pair for pair in items for _ in range(max(1, custom_repeat))]

        cls_name = names[cls_id] if 0 <= cls_id < len(names) else str(cls_id)
        if cls_name in per_class_custom:
            per_class_custom[cls_name]["train_balanced"] = len(chosen_seq)

        for idx, (img_p, lbl_p) in enumerate(chosen_seq):
            stem = f"custom_{img_p.stem}_bal{idx:03d}"
            dst_img = m_dir / "train" / "images" / f"{stem}.jpg"
            dst_lbl = m_dir / "train" / "labels" / f"{stem}.txt"
            if rng.random() < bg_destroy_ratio:
                im = cv2.imread(str(img_p))
                boxes = _read_yolo_boxes(lbl_p)
                if im is not None and boxes:
                    aug_im = _make_bg_destroyed(im, boxes, rng)
                    cv2.imwrite(str(dst_img), aug_im)
                    _write_yolo_boxes(dst_lbl, boxes)
                    if cls_id not in preview_samples:
                        preview_samples[cls_id] = (aug_im, boxes, "bg_strip")
                    custom_train_written += 1
                    continue
            shutil.copy2(img_p, dst_img)
            shutil.copy2(lbl_p, dst_lbl)
            custom_train_written += 1

    # 2) Cross-domain mixing: paste ALL 12 classes onto cleaned user-room canvases & random backgrounds
    cross_domain_written = 0
    if cross_domain_per_class > 0:
        for cls_id in range(len(names)):
            src_pool = base_train_by_cls.get(cls_id, [])
            if not src_pool:
                continue
            for idx in range(cross_domain_per_class):
                src_img_p, src_box = rng.choice(src_pool)
                src_im = cv2.imread(str(src_img_p))
                if src_im is None:
                    continue
                if clean_room_canvases and rng.random() < 0.75:
                    bg_canvas = rng.choice(clean_room_canvases)
                else:
                    bg_canvas = _random_synthetic_bg(540, 960, rng)

                mixed_im, out_box = _paste_hand_on_bg(src_im, src_box, bg_canvas, rng)
                stem = f"bgmix_{names[cls_id]}_{idx:04d}"
                cv2.imwrite(str(m_dir / "train" / "images" / f"{stem}.jpg"), mixed_im)
                _write_yolo_boxes(m_dir / "train" / "labels" / f"{stem}.txt", [out_box])
                if cls_id not in preview_samples:
                    preview_samples[cls_id] = (mixed_im, [out_box], "bgmix")
                cross_domain_written += 1

    preview_path = m_dir / "bgmix_preview.png"
    _save_preview_grid([preview_samples[k] for k in sorted(preview_samples.keys())], names, preview_path)

    # Copy custom_val
    for img_p, lbl_p in custom_val:
        stem = f"custom_{img_p.stem}"
        shutil.copy2(img_p, m_dir / "custom_val" / "images" / f"{stem}{img_p.suffix}")
        shutil.copy2(lbl_p, m_dir / "custom_val" / "labels" / f"{stem}.txt")

    data_yaml_path = m_dir / "data.yaml"
    merged_cfg: Dict[str, Any] = {
        "path": m_dir.as_posix(),
        "train": "train/images",
        "val": "val/images",
        "nc": len(names),
        "names": list(names),
    }
    if "test" in base_counts:
        merged_cfg["test"] = "test/images"
    data_yaml_path.write_text(yaml.safe_dump(merged_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    custom_val_yaml_path: Optional[Path] = None
    if custom_val:
        custom_val_yaml_path = m_dir / "data_custom_val.yaml"
        cval_cfg = {
            "path": m_dir.as_posix(),
            "train": "train/images",
            "val": "custom_val/images",
            "nc": len(names),
            "names": list(names),
        }
        custom_val_yaml_path.write_text(yaml.safe_dump(cval_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    missing_classes = [n for n in names if n not in per_class_custom]

    return {
        "merged_dir": str(m_dir),
        "data_yaml": str(data_yaml_path),
        "custom_val_yaml": str(custom_val_yaml_path) if custom_val_yaml_path else None,
        "preview_png": str(preview_path),
        "base_counts": base_counts,
        "custom_total_found": len(custom_pairs),
        "custom_train_unique": len(all_custom_train),
        "custom_train_written": custom_train_written,
        "cross_domain_written": cross_domain_written,
        "clean_room_canvases": len(clean_room_canvases),
        "custom_val_count": len(custom_val),
        "total_train_images": base_counts.get("train", 0) + custom_train_written + cross_domain_written,
        "per_class_custom": per_class_custom,
        "missing_custom_classes": missing_classes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 with balanced 12-class webcam captures + base dataset.")
    parser.add_argument(
        "--weights",
        type=str,
        default=str(PROJECT_ROOT / "runs" / "train" / "v8n_640_domain_aug" / "weights" / "best.pt"),
        help="Starting checkpoint (.pt)",
    )
    parser.add_argument("--base-dataset", type=str, default=str(DEFAULT_DATASET_DIR), help="Base dataset directory")
    parser.add_argument("--custom-dir", type=str, default=str(PROJECT_ROOT / "custom_data"), help="Custom captures dir")
    parser.add_argument(
        "--merged-dir",
        type=str,
        default=str(PROJECT_ROOT / "datasets" / "merged_12cls"),
        help="Output merged dataset directory",
    )
    parser.add_argument("--run-name", type=str, default="v8n_640_12cls_ft", help="Training run name")
    parser.add_argument("--epochs", type=int, default=20, help="Fine-tuning epochs (default: 20)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--lr0", type=float, default=0.00025, help="Initial learning rate for fine-tuning")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--custom-repeat", type=int, default=5, help="Fallback repeat if --target-custom-per-class=0")
    parser.add_argument(
        "--target-custom-per-class",
        type=int,
        default=45,
        help="Balanced sample count per present custom class (default: 45)",
    )
    parser.add_argument(
        "--bg-destroy-ratio",
        type=float,
        default=0.0,
        help="Optional fraction of custom train frames with background destroyed (default: 0.0)",
    )
    parser.add_argument(
        "--cross-domain-per-class",
        type=int,
        default=0,
        help="Optional synthetic cross-domain images per class (default: 0)",
    )
    parser.add_argument("--custom-val-ratio", type=float, default=0.15, help="Holdout ratio for custom_val")
    parser.add_argument(
        "--allow-partial-classes",
        action="store_true",
        help="Allow fine-tuning even if some of the 12 classes have 0 custom captures (risks domain cannibalization)",
    )
    parser.add_argument("--device", type=str, default=None, help="Device ('0', 'cpu', etc.)")
    parser.add_argument("--prepare-only", action="store_true", help="Only build merged dataset and exit")
    parser.add_argument("--no-eval-after", action="store_true", help="Skip post-training evaluation & comparison")
    args = parser.parse_args()

    info = build_merged_dataset(
        base_dataset=args.base_dataset,
        custom_dir=args.custom_dir,
        merged_dir=args.merged_dir,
        custom_repeat=args.custom_repeat,
        target_custom_per_class=args.target_custom_per_class,
        bg_destroy_ratio=args.bg_destroy_ratio,
        cross_domain_per_class=args.cross_domain_per_class,
        custom_val_ratio=args.custom_val_ratio,
        allow_partial_classes=args.allow_partial_classes,
    )
    print(f"Merged dataset ready : {info['merged_dir']}")
    print(f"  Base train         : {info['base_counts'].get('train', 0)}")
    print(f"  Custom train (bal) : {info['custom_train_unique']} unique -> {info['custom_train_written']} (bg_destroy={args.bg_destroy_ratio})")
    print(f"  Cross-domain 12cls : {info['cross_domain_written']} (canvases={info['clean_room_canvases']})")
    print(f"  Total train images : {info['total_train_images']}")
    print(f"  Custom val holdout : {info['custom_val_count']}")
    print(f"  Per-class custom   : {info['per_class_custom']}")
    print(f"  Preview grid       : {info['preview_png']}")
    if info["missing_custom_classes"]:
        print(
            f"  Note: {len(info['missing_custom_classes'])} classes have 0 real webcam captures "
            f"({info['missing_custom_classes']}); cross-domain mixing covers them on your room bg, "
            "and adding real webcam captures later will boost them further."
        )

    if args.prepare_only:
        return

    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = (PROJECT_ROOT / weights_path).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Starting weights not found: {weights_path}")

    device = args.device if args.device is not None else ("0" if torch.cuda.is_available() else "cpu")
    project_dir = PROJECT_ROOT / "runs" / "train"
    eval_dir = PROJECT_ROOT / "results" / "eval"
    comp_dir = PROJECT_ROOT / "results" / "comparison"

    print(f"\n=== Fine-tuning [{args.run_name}] from {weights_path.name} (epochs={args.epochs}, lr0={args.lr0}) ===")
    model = YOLO(str(weights_path))
    t0 = time.time()
    model.train(
        data=info["data_yaml"],
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        project=str(project_dir),
        name=args.run_name,
        exist_ok=True,
        optimizer="AdamW",
        lr0=args.lr0,
        lrf=0.05,
        cos_lr=True,
        weight_decay=0.0005,
        patience=10,
        amp=True,
        seed=42,
        deterministic=True,
        hsv_h=0.03,
        hsv_s=0.8,
        hsv_v=0.6,
        degrees=15.0,
        translate=0.2,
        scale=0.6,
        shear=3.0,
        perspective=0.0005,
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        mixup=0.15,
        erasing=0.2,
        close_mosaic=min(5, max(1, args.epochs // 4)),
    )
    print(f"Finished fine-tuning in {(time.time() - t0) / 60.0:.2f} min")

    best_pt = project_dir / args.run_name / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = project_dir / args.run_name / "weights" / "last.pt"

    if not args.no_eval_after and best_pt.exists():
        for sp in ("val", "test"):
            res = evaluate_model(
                weights=best_pt,
                data_yaml=info["data_yaml"],
                split=sp,
                imgsz=args.imgsz,
                batch=args.batch,
                device=device,
                out_dir=eval_dir,
                run_name=args.run_name,
                eval_tag=sp,
            )
            print(f"  Eval [{sp}] -> mAP50={res['mAP50']:.4f} minR={res['min_class_recall']:.4f}({res['worst_class']})")

        if info["custom_val_yaml"]:
            cres = evaluate_model(
                weights=best_pt,
                data_yaml=info["custom_val_yaml"],
                split="val",
                imgsz=args.imgsz,
                batch=args.batch,
                device=device,
                out_dir=eval_dir,
                run_name=args.run_name,
                eval_tag="custom_val",
            )
            print(
                f"  Eval [custom_val] -> mAP50={cres['mAP50']:.4f} "
                f"minR={cres['min_class_recall']:.4f}({cres['worst_class']})"
            )

        comp = generate_comparison(eval_dir=eval_dir, out_dir=comp_dir)
        print(f"Updated comparison summary: {comp['summary_md']}")


if __name__ == "__main__":
    main()
