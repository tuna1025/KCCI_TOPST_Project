"""Benchmark 5 lightweight CNN classifiers for RPi 5 Stage 1 ROI classification."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
from torchvision import models
from torchvision.transforms import v2

from dataset_utils import PROJECT_ROOT


DEFAULT_ARCHS = [
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "shufflenet_v2_x1_0",
    "squeezenet1_1",
    "resnet18",
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_manifest(manifest_path: Path) -> Dict[str, Any]:
    with manifest_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def preload_resized_tensors(
    crops_dir: Path,
    manifests: Dict[str, List[Tuple[str, int]]],
    train_size: int,
    eval_size: int,
) -> Dict[str, torch.Tensor]:
    """Decode and resize each unique crop once into a CPU uint8 CHW tensor."""
    train_rels = {
        rel
        for split in ("train", "custom_train")
        for rel, _ in manifests.get(split, [])
    }
    eval_rels = {
        rel
        for split in ("val", "test", "custom_val")
        for rel, _ in manifests.get(split, [])
    }
    cache: Dict[str, torch.Tensor] = {}
    all_rels = sorted(train_rels | eval_rels)
    for rel in all_rels:
        target_size = train_size if rel in train_rels else eval_size
        with Image.open(crops_dir / rel) as im:
            rgb = im.convert("RGB").resize((target_size, target_size), Image.BILINEAR)
            arr = np.asarray(rgb, dtype=np.uint8)
            cache[rel] = torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()
    return cache


class TensorCacheDataset(Dataset):
    """Dataset serving pre-decoded uint8 tensors from CPU RAM."""

    def __init__(self, items: List[Tuple[str, int]], tensor_cache: Dict[str, torch.Tensor]) -> None:
        self.items = items
        self.tensor_cache = tensor_cache

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        rel, label = self.items[idx]
        return self.tensor_cache[rel], int(label)


def build_gpu_transforms(imgsz: int) -> Tuple[v2.Compose, v2.Compose]:
    train_tf = v2.Compose(
        [
            v2.ToDtype(torch.float32, scale=True),
            v2.RandomResizedCrop(imgsz, scale=(0.75, 1.0), ratio=(0.85, 1.15), antialias=True),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomRotation(degrees=15),
            v2.ColorJitter(brightness=0.35, contrast=0.35, saturation=0.35, hue=0.05),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            v2.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ]
    )
    eval_tf = v2.Compose(
        [
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize((imgsz, imgsz), antialias=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, eval_tf


def build_model(arch: str, num_classes: int) -> Tuple[nn.Module, float]:
    """Build pretrained torchvision classifier and return (model, recommended_lr)."""
    if arch == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model, 1e-3
    if arch == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model, 1e-3
    if arch == "shufflenet_v2_x1_0":
        model = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model, 1e-3
    if arch == "squeezenet1_1":
        model = models.squeezenet1_1(weights=models.SqueezeNet1_1_Weights.DEFAULT)
        model.classifier[1] = nn.Conv2d(512, num_classes, kernel_size=1)
        model.num_classes = num_classes
        return model, 3e-4
    if arch == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model, 1e-3
    raise ValueError(f"Unsupported architecture: {arch}")


def compute_metrics(preds: np.ndarray, labels: np.ndarray, classes: List[str]) -> Dict[str, Any]:
    total = len(labels)
    acc = float((preds == labels).mean()) if total > 0 else 0.0
    per_class: Dict[str, Dict[str, float]] = {}
    sign_f1s: List[float] = []
    sign_recalls: List[float] = []

    for idx, cls_name in enumerate(classes):
        tp = int(((preds == idx) & (labels == idx)).sum())
        fp = int(((preds == idx) & (labels != idx)).sum())
        fn = int(((preds != idx) & (labels == idx)).sum())
        support = int((labels == idx).sum())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[cls_name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
        if cls_name != "none" and support > 0:
            sign_f1s.append(f1)
            sign_recalls.append(recall)

    return {
        "accuracy": acc,
        "macro_f1_signs": float(np.mean(sign_f1s)) if sign_f1s else 0.0,
        "min_sign_recall": float(np.min(sign_recalls)) if sign_recalls else 0.0,
        "per_class": per_class,
        "count": total,
    }


@torch.no_grad()
def evaluate_pytorch(
    model: nn.Module,
    loader: DataLoader,
    eval_tf: v2.Compose,
    device: torch.device,
    classes: List[str],
) -> Tuple[Dict[str, Any], np.ndarray]:
    model.eval()
    all_preds: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_logits: List[np.ndarray] = []

    for x_u8, y in loader:
        x = eval_tf(x_u8.to(device, non_blocking=True))
        logits = model(x)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(y.numpy())
        all_logits.append(logits.cpu().numpy())

    preds_cat = np.concatenate(all_preds) if all_preds else np.array([], dtype=np.int64)
    labels_cat = np.concatenate(all_labels) if all_labels else np.array([], dtype=np.int64)
    logits_cat = np.concatenate(all_logits) if all_logits else np.empty((0, len(classes)), dtype=np.float32)
    return compute_metrics(preds_cat, labels_cat, classes), logits_cat


def export_onnx_model(model_cpu: nn.Module, onnx_path: Path, imgsz: int) -> None:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, imgsz, imgsz, dtype=torch.float32)
    export_kwargs: Dict[str, Any] = {
        "export_params": True,
        "opset_version": 12,
        "do_constant_folding": True,
        "input_names": ["images"],
        "output_names": ["logits"],
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model_cpu, dummy, str(onnx_path), **export_kwargs)
    checked = onnx.load(str(onnx_path))
    onnx.checker.check_model(checked)


def evaluate_and_benchmark_onnx(
    onnx_path: Path,
    eval_loaders: Dict[str, DataLoader],
    eval_tf: v2.Compose,
    classes: List[str],
    imgsz: int,
    warmup_iters: int = 15,
    bench_iters: int = 100,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, np.ndarray], float, float]:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    split_metrics: Dict[str, Dict[str, Any]] = {}
    split_logits: Dict[str, np.ndarray] = {}
    for split_name, loader in eval_loaders.items():
        preds_list: List[np.ndarray] = []
        labels_list: List[np.ndarray] = []
        logits_list: List[np.ndarray] = []
        for x_u8, y in loader:
            x_np = eval_tf(x_u8).numpy().astype(np.float32)
            # Exported with fixed batch=1 for RPi 5 single-crop inference.
            for idx in range(x_np.shape[0]):
                out = session.run(None, {input_name: x_np[idx : idx + 1]})[0]
                logits_list.append(out)
                preds_list.append(out.argmax(axis=1))
            labels_list.append(y.numpy())
        preds_cat = np.concatenate(preds_list)
        labels_cat = np.concatenate(labels_list)
        logits_cat = np.concatenate(logits_list)
        split_metrics[split_name] = compute_metrics(preds_cat, labels_cat, classes)
        split_logits[split_name] = logits_cat

    dummy_np = np.random.randn(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(warmup_iters):
        session.run(None, {input_name: dummy_np})

    t0 = time.perf_counter()
    for _ in range(bench_iters):
        session.run(None, {input_name: dummy_np})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / bench_iters
    fps = 1000.0 / elapsed_ms
    return split_metrics, split_logits, elapsed_ms, fps


def train_single_arch(
    arch: str,
    classes: List[str],
    train_loader: DataLoader,
    eval_loaders: Dict[str, DataLoader],
    train_tf: v2.Compose,
    eval_tf: v2.Compose,
    epochs: int,
    imgsz: int,
    device: torch.device,
    weights_dir: Path,
    export_dir: Path,
) -> Dict[str, Any]:
    print(f"\n[benchmark] === {arch} ({epochs} epochs) ===", flush=True)
    model, lr = build_model(arch, len(classes))
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)

    best_score = -1.0
    best_epoch = 0
    ckpt_path = weights_dir / arch / "best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for x_u8, y in train_loader:
            x = train_tf(x_u8.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
            seen += x.size(0)
        scheduler.step()

        val_m, _ = evaluate_pytorch(model, eval_loaders["val"], eval_tf, device, classes)
        custom_m, _ = evaluate_pytorch(model, eval_loaders["custom_val"], eval_tf, device, classes)
        score = 0.6 * custom_m["accuracy"] + 0.4 * val_m["accuracy"]
        if score >= best_score:
            best_score = score
            best_epoch = epoch
            torch.save(
                {
                    "arch": arch,
                    "epoch": epoch,
                    "classes": classes,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )

        if epoch in (1, 5, 10, epochs) or epoch % 5 == 0:
            print(
                f"  [{arch}] Epoch {epoch:02d}/{epochs:02d} | "
                f"loss={running_loss / max(seen, 1):.4f} | "
                f"val_acc={val_m['accuracy']:.4f} | custom_acc={custom_m['accuracy']:.4f}",
                flush=True,
            )

    train_sec = time.perf_counter() - t_start

    # Load best checkpoint for final PyTorch & ONNX evaluation.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    best_model_cpu, _ = build_model(arch, len(classes))
    best_model_cpu.load_state_dict(ckpt["state_dict"])
    best_model_gpu = best_model_cpu.to(device)

    pt_metrics: Dict[str, Dict[str, Any]] = {}
    pt_logits: Dict[str, np.ndarray] = {}
    for split_name, loader in eval_loaders.items():
        pt_metrics[split_name], pt_logits[split_name] = evaluate_pytorch(
            best_model_gpu, loader, eval_tf, device, classes
        )

    onnx_path = export_dir / f"{arch}_{imgsz}.onnx"
    best_model_cpu = best_model_cpu.cpu().eval()
    export_onnx_model(best_model_cpu, onnx_path, imgsz)
    onnx_size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)

    eval_tf_cpu = build_gpu_transforms(imgsz)[1]
    onnx_metrics, onnx_logits, onnx_cpu_ms, onnx_cpu_fps = evaluate_and_benchmark_onnx(
        onnx_path, eval_loaders, eval_tf_cpu, classes, imgsz
    )

    max_abs_diff = max(
        float(np.max(np.abs(pt_logits[s] - onnx_logits[s])))
        for s in eval_loaders
        if len(pt_logits[s]) > 0
    )

    result = {
        "arch": arch,
        "lr": lr,
        "params_m": params_m,
        "best_epoch": best_epoch,
        "train_sec": train_sec,
        "pt_val_acc": pt_metrics["val"]["accuracy"],
        "pt_test_acc": pt_metrics["test"]["accuracy"],
        "pt_custom_val_acc": pt_metrics["custom_val"]["accuracy"],
        "pt_test_macro_f1": pt_metrics["test"]["macro_f1_signs"],
        "pt_test_min_recall": pt_metrics["test"]["min_sign_recall"],
        "pt_custom_min_recall": pt_metrics["custom_val"]["min_sign_recall"],
        "onnx_val_acc": onnx_metrics["val"]["accuracy"],
        "onnx_test_acc": onnx_metrics["test"]["accuracy"],
        "onnx_custom_val_acc": onnx_metrics["custom_val"]["accuracy"],
        "onnx_acc_drop_test": onnx_metrics["test"]["accuracy"] - pt_metrics["test"]["accuracy"],
        "pt_onnx_max_diff": max_abs_diff,
        "onnx_cpu_ms": onnx_cpu_ms,
        "onnx_cpu_fps": onnx_cpu_fps,
        "onnx_size_mb": onnx_size_mb,
        "onnx_path": str(onnx_path),
        "test_per_class": pt_metrics["test"]["per_class"],
        "custom_per_class": pt_metrics["custom_val"]["per_class"],
    }
    print(
        f"  [{arch}] DONE | train={train_sec:.1f}s | test_acc={result['pt_test_acc']:.4f} | "
        f"custom_acc={result['pt_custom_val_acc']:.4f} | "
        f"ONNX={onnx_cpu_ms:.2f}ms ({onnx_cpu_fps:.1f} FPS) | {onnx_size_mb:.2f} MB",
        flush=True,
    )
    return result


def save_outputs(
    results: List[Dict[str, Any]],
    classes: List[str],
    out_dir: Path,
    epochs: int,
    batch_size: int,
    custom_repeat: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "summary.csv"
    md_path = out_dir / "summary.md"
    png_path = out_dir / "classifier_comparison.png"

    csv_fields = [
        "arch",
        "lr",
        "params_m",
        "best_epoch",
        "train_sec",
        "pt_val_acc",
        "pt_test_acc",
        "pt_custom_val_acc",
        "pt_test_macro_f1",
        "pt_test_min_recall",
        "pt_custom_min_recall",
        "onnx_val_acc",
        "onnx_test_acc",
        "onnx_custom_val_acc",
        "onnx_acc_drop_test",
        "pt_onnx_max_diff",
        "onnx_cpu_ms",
        "onnx_cpu_fps",
        "onnx_size_mb",
        "onnx_path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row[k] for k in csv_fields})

    lines = [
        "# Stage 1 Classifier Benchmark Summary (RPi 5 CPU Candidates)",
        "",
        f"- Dataset: `datasets/mobilenet_crops` (13 classes = 12 hand signs + `none`)",
        f"- Protocol: ImageNet pretrained backbone, `epochs={epochs}`, `batch={batch_size}`, `custom_repeat={custom_repeat}`, ONNX opset 12 (`1x3x224x224`, CPUExecutionProvider 4 threads, 15 warmup + 100 timed runs)",
        "",
        "## Overall Model Comparison",
        "",
        "| Model | Params (M) | ONNX (MB) | Val Acc | Test Acc | Custom Val Acc | Test Macro-F1 (12cls) | Test Min Recall | ONNX CPU ms | ONNX CPU FPS | Train (s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['arch']}` | {r['params_m']:.2f} | {r['onnx_size_mb']:.2f} | "
            f"{r['pt_val_acc']*100:.2f}% | {r['pt_test_acc']*100:.2f}% | {r['pt_custom_val_acc']*100:.2f}% | "
            f"{r['pt_test_macro_f1']*100:.2f}% | {r['pt_test_min_recall']*100:.2f}% | "
            f"{r['onnx_cpu_ms']:.2f} | {r['onnx_cpu_fps']:.1f} | {r['train_sec']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## PyTorch vs ONNX Parity Check",
            "",
            "| Model | PT Test Acc | ONNX Test Acc | Acc Drop | Max Abs Logit Diff |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for r in results:
        lines.append(
            f"| `{r['arch']}` | {r['pt_test_acc']*100:.2f}% | {r['onnx_test_acc']*100:.2f}% | "
            f"{r['onnx_acc_drop_test']*100:+.2f}% | {r['pt_onnx_max_diff']:.6f} |"
        )

    lines.extend(["", "## Per-Class Recall on Test Split", ""])
    header = "| Class | " + " | ".join(f"`{r['arch']}`" for r in results) + " |"
    sep = "|---|" + "|".join("---:" for _ in results) + "|"
    lines.extend([header, sep])
    for cls_name in classes:
        vals = " | ".join(f"{r['test_per_class'][cls_name]['recall']*100:.1f}%" for r in results)
        lines.append(f"| {cls_name} | {vals} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3-panel matplotlib comparison chart.
    archs = [r["arch"] for r in results]
    x = np.arange(len(archs))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), dpi=160)

    # Panel 1: Accuracy & Min Sign Recall (%)
    w = 0.25
    test_acc = [r["pt_test_acc"] * 100 for r in results]
    custom_acc = [r["pt_custom_val_acc"] * 100 for r in results]
    min_rec = [r["pt_test_min_recall"] * 100 for r in results]
    b1 = axes[0].bar(x - w, test_acc, width=w, label="Test Acc", color="#2563eb")
    b2 = axes[0].bar(x, custom_acc, width=w, label="Custom Val Acc", color="#10b981")
    b3 = axes[0].bar(x + w, min_rec, width=w, label="Test Min Sign Recall", color="#f59e0b")
    axes[0].set_title("Accuracy & Worst-Class Recall (%)")
    axes[0].set_ylim(0, 112)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(archs, rotation=20, ha="right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7)

    # Panel 2: ONNX CPU FPS
    fps_vals = [r["onnx_cpu_fps"] for r in results]
    colors_fps = ["#1d4ed8" if a == "mobilenet_v3_small" else "#64748b" for a in archs]
    bfps = axes[1].bar(x, fps_vals, width=0.55, color=colors_fps)
    axes[1].set_title("ONNX Runtime CPU Throughput (FPS)")
    axes[1].set_ylim(0, max(fps_vals) * 1.18)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(archs, rotation=20, ha="right", fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    for bar, r in zip(bfps, results):
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + max(fps_vals) * 0.02,
            f"{h:.1f}\n({r['onnx_cpu_ms']:.2f}ms)",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    # Panel 3: ONNX File Size (MB) & Params (M)
    w2 = 0.34
    size_mb = [r["onnx_size_mb"] for r in results]
    params_m = [r["params_m"] for r in results]
    bs = axes[2].bar(x - w2 / 2, size_mb, width=w2, label="ONNX Size (MB)", color="#8b5cf6")
    bp = axes[2].bar(x + w2 / 2, params_m, width=w2, label="Parameters (M)", color="#ec4899")
    axes[2].set_title("Model Footprint (ONNX MB / Params M)")
    axes[2].set_ylim(0, max(max(size_mb), max(params_m)) * 1.2)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(archs, rotation=20, ha="right", fontsize=8)
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].legend(fontsize=8)
    for bars in (bs, bp):
        for bar in bars:
            h = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    fig.suptitle("Stage 1 RPi 5 Classifier Benchmark Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark 5 Stage 1 ROI classifiers.")
    parser.add_argument("--crops-dir", type=Path, default=PROJECT_ROOT / "datasets" / "mobilenet_crops")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "datasets" / "mobilenet_crops" / "crops_manifest.json")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "benchmark_classifiers")
    parser.add_argument("--export-dir", type=Path, default=PROJECT_ROOT / "exports" / "benchmark_classifiers")
    parser.add_argument("--weights-dir", type=Path, default=PROJECT_ROOT / "runs" / "benchmark_classifiers")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--custom-repeat", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", default=DEFAULT_ARCHS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[benchmark] device={device} | models={args.models}", flush=True)

    manifest = load_manifest(args.manifest)
    classes: List[str] = manifest["classes"]
    manifests: Dict[str, List[Tuple[str, int]]] = manifest["manifests"]

    t_cache = time.perf_counter()
    tensor_cache = preload_resized_tensors(args.crops_dir, manifests, train_size=256, eval_size=args.imgsz)
    print(
        f"[benchmark] pre-decoded {len(tensor_cache)} unique crop tensors into RAM "
        f"({time.perf_counter() - t_cache:.2f}s)",
        flush=True,
    )

    train_tf, eval_tf = build_gpu_transforms(args.imgsz)
    train_items = list(manifests["train"]) + list(manifests.get("custom_train", [])) * args.custom_repeat
    train_ds = TensorCacheDataset(train_items, tensor_cache)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, pin_memory=pin)
    eval_loaders = {
        split: DataLoader(
            TensorCacheDataset(list(manifests[split]), tensor_cache),
            batch_size=args.batch,
            shuffle=False,
            num_workers=0,
            pin_memory=pin,
        )
        for split in ("val", "test", "custom_val")
    }

    results: List[Dict[str, Any]] = []
    for arch in args.models:
        res = train_single_arch(
            arch=arch,
            classes=classes,
            train_loader=train_loader,
            eval_loaders=eval_loaders,
            train_tf=train_tf,
            eval_tf=eval_tf,
            epochs=args.epochs,
            imgsz=args.imgsz,
            device=device,
            weights_dir=args.weights_dir,
            export_dir=args.export_dir,
        )
        results.append(res)

    save_outputs(
        results=results,
        classes=classes,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch,
        custom_repeat=args.custom_repeat,
    )
    print(f"\n[benchmark] saved summary outputs to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
