"""Build hand crops, train MobileNetV3-Small (12 hand signs + none), evaluate, and export ONNX."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import inspect
import json
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_utils import (
    DEFAULT_DATASET_DIR,
    NFR_CLASS_RECALL_TARGET,
    get_split_dirs,
    list_images,
    load_class_names,
    resolve_data_yaml,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
NONE_CLASS_NAME = "none"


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
            boxes.append((int(float(parts[0])), *(float(v) for v in parts[1:])))
        except ValueError:
            continue
    return boxes


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
    area_b = float(max(1, (bx2 - bx1) * (by2 - by1)))
    return inter / (area_a + area_b - inter)


def _extract_square_crop(
    img_bgr: np.ndarray,
    xc: float,
    yc: float,
    bw: float,
    bh: float,
    pad_scale: float = 1.35,
    out_size: int = 256,
) -> np.ndarray:
    """Extract a padded square crop centered on the GT hand box and resize to out_size."""
    h, w = img_bgr.shape[:2]
    side = int(round(max(bw * w, bh * h) * pad_scale))
    side = max(48, min(min(w, h), side))
    cx = int(round(xc * w))
    cy = int(round(yc * h))
    x1 = max(0, min(w - side, cx - side // 2))
    y1 = max(0, min(h - side, cy - side // 2))
    crop = img_bgr[y1 : y1 + side, x1 : x1 + side]
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


def _sample_none_crop(
    img_bgr: np.ndarray,
    gt_boxes: List[Tuple[int, float, float, float, float]],
    rng: random.Random,
    out_size: int = 256,
) -> Optional[np.ndarray]:
    """Sample a square background patch that has IoU < 0.05 with all GT hand boxes."""
    h, w = img_bgr.shape[:2]
    gt_px = [
        (
            int((xc - bw / 2.0) * w),
            int((yc - bh / 2.0) * h),
            int((xc + bw / 2.0) * w),
            int((yc + bh / 2.0) * h),
        )
        for _, xc, yc, bw, bh in gt_boxes
    ]
    for _ in range(25):
        side = int(round(rng.uniform(0.24, 0.50) * min(w, h)))
        if side >= min(w, h):
            continue
        x1 = rng.randint(0, w - side)
        y1 = rng.randint(0, h - side)
        cand = (x1, y1, x1 + side, y1 + side)
        if all(_bbox_iou(cand, g) < 0.05 for g in gt_px):
            patch = img_bgr[y1 : y1 + side, x1 : x1 + side]
            return cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    return None


def build_crop_dataset(
    base_dataset: Path,
    custom_dir: Path,
    crops_dir: Path,
    custom_val_ratio: float = 0.15,
    pad_scale: float = 1.35,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build 256x256 square hand-crop dataset (12 signs + none) across splits."""
    resolved_yaml = resolve_data_yaml(base_dataset)
    base_names = load_class_names(resolved_yaml)
    all_names = list(base_names) + [NONE_CLASS_NAME]
    none_id = len(base_names)
    split_dirs = get_split_dirs(resolved_yaml)

    if crops_dir.exists():
        shutil.rmtree(crops_dir)
    for sp in ("train", "val", "test", "custom_train", "custom_val"):
        (crops_dir / sp).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    manifests: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    none_targets = {"train": 360, "val": 90, "test": 50}

    # 1) Base Roboflow splits
    for sp in ("train", "val", "test"):
        if sp not in split_dirs:
            continue
        img_dir, lbl_dir = split_dirs[sp]
        img_list = list_images(img_dir)
        none_pool = list(img_list)
        rng.shuffle(none_pool)
        none_saved = 0

        for idx, img_p in enumerate(img_list):
            lbl_p = lbl_dir / f"{img_p.stem}.txt"
            boxes = _read_yolo_boxes(lbl_p)
            im = cv2.imread(str(img_p))
            if im is None:
                continue
            for b_idx, (cls_id, xc, yc, bw, bh) in enumerate(boxes):
                if not (0 <= cls_id < len(base_names)):
                    continue
                crop = _extract_square_crop(im, xc, yc, bw, bh, pad_scale=pad_scale)
                rel = f"{sp}/{base_names[cls_id]}_{img_p.stem}_{b_idx}.jpg"
                cv2.imwrite(str(crops_dir / rel), crop)
                manifests[sp].append((rel, cls_id))

            if none_saved < none_targets.get(sp, 0) and (idx % max(1, len(img_list) // max(1, none_targets[sp])) == 0):
                ncrop = _sample_none_crop(im, boxes, rng)
                if ncrop is not None:
                    rel = f"{sp}/none_{img_p.stem}.jpg"
                    cv2.imwrite(str(crops_dir / rel), ncrop)
                    manifests[sp].append((rel, none_id))
                    none_saved += 1

    # 2) Custom webcam 12-class captures
    if custom_dir.exists():
        c_img_dir = custom_dir / "images" if (custom_dir / "images").exists() else custom_dir
        c_lbl_dir = custom_dir / "labels" if (custom_dir / "labels").exists() else custom_dir
        by_cls: Dict[int, List[Tuple[Path, List[Tuple[int, float, float, float, float]]]]] = defaultdict(list)
        for img_p in list_images(c_img_dir):
            boxes = _read_yolo_boxes(c_lbl_dir / f"{img_p.stem}.txt")
            if boxes and 0 <= boxes[0][0] < len(base_names):
                by_cls[boxes[0][0]].append((img_p, boxes))

        for cls_id, items in sorted(by_cls.items()):
            items_sorted = sorted(items, key=lambda x: x[0].name)
            rng.shuffle(items_sorted)
            n_val = max(1, round(len(items_sorted) * custom_val_ratio)) if len(items_sorted) >= 4 else 0
            splits_map = {"custom_val": items_sorted[:n_val], "custom_train": items_sorted[n_val:]}
            for csp, subset in splits_map.items():
                none_target_c = 1 if csp == "custom_val" else 3
                none_c = 0
                for img_p, boxes in subset:
                    im = cv2.imread(str(img_p))
                    if im is None:
                        continue
                    _, xc, yc, bw, bh = boxes[0]
                    crop = _extract_square_crop(im, xc, yc, bw, bh, pad_scale=pad_scale)
                    rel = f"{csp}/{base_names[cls_id]}_{img_p.stem}.jpg"
                    cv2.imwrite(str(crops_dir / rel), crop)
                    manifests[csp].append((rel, cls_id))
                    if none_c < none_target_c:
                        ncrop = _sample_none_crop(im, boxes, rng)
                        if ncrop is not None:
                            nrel = f"{csp}/none_{img_p.stem}.jpg"
                            cv2.imwrite(str(crops_dir / nrel), ncrop)
                            manifests[csp].append((nrel, none_id))
                            none_c += 1

    meta = {
        "classes": all_names,
        "base_classes": base_names,
        "none_class": NONE_CLASS_NAME,
        "pad_scale": pad_scale,
        "manifests": {k: v for k, v in manifests.items()},
    }
    (crops_dir / "crops_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class CropDataset(Dataset):
    """Image classification dataset backed by pre-cropped hand patches."""

    def __init__(self, crops_dir: Path, samples: List[Tuple[str, int]], transform) -> None:
        self.crops_dir = crops_dir
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        rel, label = self.samples[idx]
        with Image.open(self.crops_dir / rel) as im:
            img = im.convert("RGB")
        return self.transform(img), label


def _build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def _compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    names: List[str],
) -> Dict[str, Any]:
    nc = len(names)
    cm = np.zeros((nc, nc), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    total = int(cm.sum())
    acc = float(np.trace(cm) / total) if total > 0 else 0.0

    per_class: List[Dict[str, Any]] = []
    for i, name in enumerate(names):
        tp = int(cm[i, i])
        support = int(cm[i, :].sum())
        pred_cnt = int(cm[:, i].sum())
        prec = float(tp / pred_cnt) if pred_cnt > 0 else 0.0
        rec = float(tp / support) if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        per_class.append(
            {
                "class_id": i,
                "class_name": name,
                "support": support,
                "precision": round(prec, 5),
                "recall": round(rec, 5),
                "f1": round(f1, 5),
            }
        )

    sign_rows = [r for r in per_class if r["class_name"] != NONE_CLASS_NAME and r["support"] > 0]
    macro_p = float(np.mean([r["precision"] for r in sign_rows])) if sign_rows else 0.0
    macro_r = float(np.mean([r["recall"] for r in sign_rows])) if sign_rows else 0.0
    macro_f1 = float(np.mean([r["f1"] for r in sign_rows])) if sign_rows else 0.0
    min_row = min(sign_rows, key=lambda r: r["recall"]) if sign_rows else per_class[0]

    confusions = []
    for gt_i in range(nc):
        for pr_i in range(nc):
            if gt_i != pr_i and cm[gt_i, pr_i] > 0:
                confusions.append(
                    {
                        "gt_class": names[gt_i],
                        "pred_class": names[pr_i],
                        "count": int(cm[gt_i, pr_i]),
                    }
                )
    confusions.sort(key=lambda r: -r["count"])

    return {
        "samples": total,
        "accuracy": round(acc, 5),
        "macro_precision_12cls": round(macro_p, 5),
        "macro_recall_12cls": round(macro_r, 5),
        "macro_f1_12cls": round(macro_f1, 5),
        "min_sign_recall": round(float(min_row["recall"]), 5),
        "worst_sign_class": min_row["class_name"],
        "per_class": per_class,
        "top_confusions": confusions[:15],
        "confusion_matrix": cm.tolist(),
    }


@torch.no_grad()
def _eval_pytorch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    names: List[str],
) -> Dict[str, Any]:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        logits = model(xb)
        preds = logits.argmax(dim=1).cpu().tolist()
        y_pred.extend(preds)
        y_true.extend(yb.tolist())
    return _compute_metrics(y_true, y_pred, names)


def _eval_onnx_cpu(
    onnx_path: Path,
    crops_dir: Path,
    samples: List[Tuple[str, int]],
    names: List[str],
    eval_tf,
) -> Tuple[Dict[str, Any], float]:
    """Evaluate exported ONNX model on CPUExecutionProvider and measure single-image latency."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    y_true: List[int] = []
    y_pred: List[int] = []
    latencies_ms: List[float] = []

    # Warmup
    dummy = np.zeros((1, 3, 224, 224), dtype=np.float32)
    for _ in range(10):
        sess.run(None, {in_name: dummy})

    for rel, label in samples:
        with Image.open(crops_dir / rel) as im:
            x = eval_tf(im.convert("RGB")).unsqueeze(0).numpy().astype(np.float32)
        t0 = time.perf_counter()
        out = sess.run(None, {in_name: x})[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        y_pred.append(int(np.argmax(out, axis=1)[0]))
        y_true.append(label)

    metrics = _compute_metrics(y_true, y_pred, names)
    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    return metrics, avg_ms


def _plot_confusion_matrix(cm: np.ndarray, names: List[str], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7.8))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.maximum(row_sums, 1))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(names)))
    ax.set_yticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Ground Truth")
    ax.set_title(title)

    for i in range(len(names)):
        for j in range(len(names)):
            val = int(cm[i, j])
            if val > 0:
                txt_col = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=txt_col, fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MobileNetV3-Small 1st-stage classifier and export ONNX.")
    parser.add_argument("--base-dataset", type=str, default=str(DEFAULT_DATASET_DIR))
    parser.add_argument("--custom-dir", type=str, default=str(PROJECT_ROOT / "custom_data_12cls"))
    parser.add_argument("--crops-dir", type=str, default=str(PROJECT_ROOT / "datasets" / "mobilenet_crops"))
    parser.add_argument("--runs-dir", type=str, default=str(PROJECT_ROOT / "runs" / "mobilenet"))
    parser.add_argument("--results-dir", type=str, default=str(PROJECT_ROOT / "results" / "mobilenet"))
    parser.add_argument("--export-dir", type=str, default=str(PROJECT_ROOT / "exports" / "mobilenet_v3_small"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--workers", type=int, default=0, help="DataLoader workers (0 recommended on Windows)")
    parser.add_argument("--custom-repeat", type=int, default=8, help="Oversampling factor for custom_train crops")
    parser.add_argument("--pad-scale", type=float, default=1.35, help="Square crop expansion factor around hand box")
    parser.add_argument("--skip-crop-prep", action="store_true", help="Reuse existing datasets/mobilenet_crops")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    crops_dir = Path(args.crops_dir)
    if not crops_dir.is_absolute():
        crops_dir = (PROJECT_ROOT / crops_dir).resolve()

    if args.skip_crop_prep and (crops_dir / "crops_manifest.json").exists():
        meta = json.loads((crops_dir / "crops_manifest.json").read_text(encoding="utf-8"))
        print(f"Reusing existing crop dataset: {crops_dir}")
    else:
        base_ds = Path(args.base_dataset)
        if not base_ds.is_absolute():
            base_ds = (PROJECT_ROOT / base_ds).resolve()
        custom_ds = Path(args.custom_dir)
        if not custom_ds.is_absolute():
            custom_ds = (PROJECT_ROOT / custom_ds).resolve()
        print(f"Building hand crops from {base_ds.name} + {custom_ds.name} -> {crops_dir}")
        meta = build_crop_dataset(base_ds, custom_ds, crops_dir, pad_scale=args.pad_scale)

    names: List[str] = meta["classes"]
    manifests: Dict[str, List[Tuple[str, int]]] = {
        k: [(r, int(c)) for r, c in v] for k, v in meta["manifests"].items()
    }

    train_samples = list(manifests.get("train", []))
    custom_train = manifests.get("custom_train", [])
    if custom_train and args.custom_repeat > 0:
        train_samples.extend(custom_train * args.custom_repeat)

    print(
        f"Crop counts | train={len(manifests.get('train', []))} + custom_train={len(custom_train)}x{args.custom_repeat} "
        f"(total={len(train_samples)}) | val={len(manifests.get('val', []))} | "
        f"test={len(manifests.get('test', []))} | custom_val={len(manifests.get('custom_val', []))}"
    )

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.72, 1.0)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(18),
        transforms.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda"

    train_loader = DataLoader(
        CropDataset(crops_dir, train_samples, train_tf),
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=use_amp,
    )
    eval_loaders: Dict[str, DataLoader] = {}
    for sp in ("val", "test", "custom_val"):
        if manifests.get(sp):
            eval_loaders[sp] = DataLoader(
                CropDataset(crops_dir, manifests[sp], eval_tf),
                batch_size=args.batch,
                shuffle=False,
                num_workers=args.workers,
                pin_memory=use_amp,
            )

    model = _build_model(num_classes=len(names), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_absolute():
        runs_dir = (PROJECT_ROOT / runs_dir).resolve()
    runs_dir.mkdir(parents=True, exist_ok=True)
    best_pt = runs_dir / "mobilenet_v3_small_best.pt"

    best_score = -1.0
    t_start = time.time()
    print(f"\nTraining MobileNetV3-Small on {device} for {args.epochs} epochs (13 classes = 12 signs + none)...")

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.item()) * xb.size(0)
            n_seen += xb.size(0)
        scheduler.step()

        val_res = _eval_pytorch(model, eval_loaders["val"], device, names)
        cval_acc = None
        if "custom_val" in eval_loaders:
            cval_res = _eval_pytorch(model, eval_loaders["custom_val"], device, names)
            cval_acc = cval_res["accuracy"]
            score = 0.5 * val_res["accuracy"] + 0.5 * cval_acc
        else:
            score = val_res["accuracy"]

        if score >= best_score:
            best_score = score
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": names,
                    "imgsz": 224,
                    "pad_scale": args.pad_scale,
                    "mean": IMAGENET_MEAN,
                    "std": IMAGENET_STD,
                },
                best_pt,
            )

        cval_str = f" custom_val_acc={cval_acc:.4f}" if cval_acc is not None else ""
        print(
            f"  Epoch {epoch:02d}/{args.epochs} | loss={loss_sum / max(1, n_seen):.4f} | "
            f"val_acc={val_res['accuracy']:.4f} val_minR={val_res['min_sign_recall']:.4f}{cval_str}",
            flush=True,
        )

    elapsed_min = (time.time() - t_start) / 60.0
    print(f"Training completed in {elapsed_min:.2f} min -> {best_pt}")

    # Load best checkpoint for final evaluation & ONNX export
    ckpt = torch.load(best_pt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = (PROJECT_ROOT / results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    pt_results: Dict[str, Dict[str, Any]] = {}
    for sp, loader in eval_loaders.items():
        res = _eval_pytorch(model, loader, device, names)
        pt_results[sp] = res
        with open(results_dir / f"per_class_{sp}.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["class_id", "class_name", "support", "precision", "recall", "f1"])
            writer.writeheader()
            writer.writerows(res["per_class"])
        _plot_confusion_matrix(
            np.array(res["confusion_matrix"], dtype=np.int64),
            names,
            f"MobileNetV3-Small Confusion Matrix ({sp}, acc={res['accuracy']:.4f})",
            results_dir / f"confusion_{sp}.png",
        )

    # Export static [1, 3, 224, 224] ONNX (opset 12)
    export_dir = Path(args.export_dir)
    if not export_dir.is_absolute():
        export_dir = (PROJECT_ROOT / export_dir).resolve()
    export_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = export_dir / "mobilenet_v3_small_224.onnx"

    model_cpu = model.to("cpu").eval()
    dummy_in = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    export_kwargs: Dict[str, Any] = {
        "export_params": True,
        "opset_version": 12,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["logits"],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model_cpu, dummy_in, str(onnx_path), **export_kwargs)
    onnx_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_proto)
    onnx_mb = round(onnx_path.stat().st_size / (1024.0 * 1024.0), 3)

    (export_dir / "classes.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    (export_dir / "preprocess_config.json").write_text(
        json.dumps(
            {
                "imgsz": 224,
                "mean": IMAGENET_MEAN,
                "std": IMAGENET_STD,
                "classes": names,
                "pad_scale": args.pad_scale,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Evaluate ONNX on CPU & measure FPS
    onnx_results: Dict[str, Dict[str, Any]] = {}
    cpu_latencies: List[float] = []
    for sp in ("val", "custom_val"):
        if manifests.get(sp):
            ores, avg_ms = _eval_onnx_cpu(onnx_path, crops_dir, manifests[sp], names, eval_tf)
            onnx_results[sp] = ores
            cpu_latencies.append(avg_ms)

    avg_cpu_ms = float(np.mean(cpu_latencies)) if cpu_latencies else 0.0
    avg_cpu_fps = (1000.0 / avg_cpu_ms) if avg_cpu_ms > 0.0 else 0.0

    summary_payload = {
        "model": "mobilenet_v3_small",
        "classes": names,
        "pt_path": str(best_pt),
        "onnx_path": str(onnx_path),
        "onnx_mb": onnx_mb,
        "cpu_onnx_ms": round(avg_cpu_ms, 3),
        "cpu_onnx_fps": round(avg_cpu_fps, 1),
        "pt_eval": {k: {kk: vv for kk, vv in v.items() if kk != "confusion_matrix"} for k, v in pt_results.items()},
        "onnx_eval": {k: {kk: vv for kk, vv in v.items() if kk != "confusion_matrix"} for k, v in onnx_results.items()},
    }
    (results_dir / "metrics.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    md_lines = [
        "# MobileNetV3-Small 1st-Stage Classifier Report (12 Signs + `none`)",
        "",
        f"- **Weights (PT)**: `{best_pt}`",
        f"- **ONNX Export**: `{onnx_path}` (`{onnx_mb} MB`, `[1, 3, 224, 224]`, opset 12)",
        f"- **PC CPU ONNX Speed**: `{avg_cpu_ms:.2f} ms/crop` (`{avg_cpu_fps:.1f} FPS`)",
        "",
        "## Split Summary (PyTorch)",
        "",
        "| Split | Samples | Top-1 Accuracy | Macro Precision (12cls) | Macro Recall (12cls) | Macro F1 (12cls) | Min Sign Recall (Worst) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for sp in ("val", "test", "custom_val"):
        if sp not in pt_results:
            continue
        r = pt_results[sp]
        md_lines.append(
            f"| {sp} | {r['samples']} | {r['accuracy']:.4f} | {r['macro_precision_12cls']:.4f} | "
            f"{r['macro_recall_12cls']:.4f} | {r['macro_f1_12cls']:.4f} | "
            f"{r['min_sign_recall']:.4f} ({r['worst_sign_class']}) |"
        )

    if onnx_results:
        md_lines.extend([
            "",
            "## PT vs ONNX Parity",
            "",
            "| Split | PT Accuracy | ONNX Accuracy | Drop |",
            "|---|---:|---:|---:|",
        ])
        for sp, ores in onnx_results.items():
            pt_acc = pt_results[sp]["accuracy"]
            drop = pt_acc - ores["accuracy"]
            md_lines.append(f"| {sp} | {pt_acc:.4f} | {ores['accuracy']:.4f} | {drop:+.5f} |")

    if "custom_val" in pt_results:
        md_lines.extend([
            "",
            "## Per-Class Performance (`custom_val` Real Webcam Holdout)",
            "",
            "| Class | Support | Precision | Recall | F1 |",
            "|---|---:|---:|---:|---:|",
        ])
        for row in pt_results["custom_val"]["per_class"]:
            md_lines.append(
                f"| {row['class_name']} | {row['support']} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |"
            )

    md_lines.append("")
    (results_dir / "summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    print("\n=== MobileNetV3-Small Summary ===")
    for sp, r in pt_results.items():
        print(
            f"  [{sp:10s}] acc={r['accuracy']:.4f} macroF1={r['macro_f1_12cls']:.4f} "
            f"minR={r['min_sign_recall']:.4f}({r['worst_sign_class']})"
        )
    print(f"  ONNX CPU   : {avg_cpu_ms:.2f} ms ({avg_cpu_fps:.1f} FPS), {onnx_mb} MB")
    print(f"  Report     : {results_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
