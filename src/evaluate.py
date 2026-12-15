"""Model evaluation CLI and library for YOLOv8 (.pt and .onnx) on Naruto dataset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_utils import (
    DEFAULT_DATASET_DIR,
    NFR_CLASS_RECALL_TARGET,
    NFR_MAP50_TARGET,
    load_class_names,
    resolve_data_yaml,
)


def _infer_run_name(weights_path: Path) -> str:
    """Derive a readable run name from weights path."""
    if weights_path.parent.name == "weights" and weights_path.parent.parent.name:
        return f"{weights_path.parent.parent.name}_{weights_path.stem}"
    return weights_path.stem


def _infer_pt_imgsz(weights_path: Path, model: YOLO) -> int:
    """Infer training imgsz from model overrides or sibling args.yaml."""
    ov_imgsz = getattr(model, "overrides", {}).get("imgsz")
    if isinstance(ov_imgsz, int):
        return ov_imgsz
    if isinstance(ov_imgsz, (list, tuple)) and ov_imgsz:
        return int(ov_imgsz[0])
    args_yaml = weights_path.parent.parent / "args.yaml"
    if args_yaml.exists():
        try:
            with open(args_yaml, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            if "imgsz" in cfg:
                val = cfg["imgsz"]
                return int(val[0]) if isinstance(val, (list, tuple)) else int(val)
        except Exception:
            pass
    return 640


def _inspect_onnx_input(onnx_path: Path) -> Tuple[Optional[int], Optional[int]]:
    """Return static (batch, imgsz) from an ONNX model input tensor if fixed."""
    model_proto = onnx.load(str(onnx_path))
    if not model_proto.graph.input:
        return None, None
    dims = model_proto.graph.input[0].type.tensor_type.shape.dim
    b = dims[0].dim_value if len(dims) >= 1 and dims[0].dim_value > 0 else None
    h = dims[2].dim_value if len(dims) >= 3 and dims[2].dim_value > 0 else None
    return (int(b) if b else None), (int(h) if h else None)


def _resolve_device(requested: Optional[str], is_onnx: bool) -> str:
    """Select an appropriate device string for .pt or .onnx evaluation."""
    if is_onnx:
        providers = ort.get_available_providers()
        if requested and requested.lower() != "cpu" and "CUDAExecutionProvider" in providers:
            return requested
        if "CUDAExecutionProvider" in providers and requested is None:
            return "0"
        return "cpu"
    if requested is not None:
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def evaluate_model(
    weights: str | Path,
    data_yaml: str | Path = DEFAULT_DATASET_DIR,
    split: str = "val",
    imgsz: Optional[int] = None,
    batch: int = 16,
    conf: float = 0.001,
    iou: float = 0.6,
    device: Optional[str] = None,
    out_dir: str | Path = PROJECT_ROOT / "results" / "eval",
    run_name: Optional[str] = None,
    eval_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a .pt or .onnx YOLOv8 model and write JSON/CSV/MD metric artifacts."""
    weights_path = Path(weights)
    if not weights_path.is_absolute():
        weights_path = (PROJECT_ROOT / weights_path).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    resolved_yaml = resolve_data_yaml(data_yaml)
    names = load_class_names(resolved_yaml)
    nc = len(names)

    is_onnx = weights_path.suffix.lower() == ".onnx"
    eval_device = _resolve_device(device, is_onnx=is_onnx)

    if is_onnx:
        onnx_batch, onnx_imgsz = _inspect_onnx_input(weights_path)
        effective_batch = onnx_batch if onnx_batch is not None else batch
        effective_imgsz = imgsz if imgsz is not None else (onnx_imgsz if onnx_imgsz is not None else 640)
        model = YOLO(str(weights_path), task="detect")
    else:
        model = YOLO(str(weights_path))
        effective_batch = batch
        effective_imgsz = imgsz if imgsz is not None else _infer_pt_imgsz(weights_path, model)

    eff_run_name = run_name or _infer_run_name(weights_path)
    eff_tag = eval_tag or split
    out_root = Path(out_dir)
    if not out_root.is_absolute():
        out_root = (PROJECT_ROOT / out_root).resolve()
    run_out_dir = out_root / eff_run_name
    run_out_dir.mkdir(parents=True, exist_ok=True)

    yolo_plot_dir = run_out_dir / f"yolo_plots_{eff_tag}"
    metrics = model.val(
        data=str(resolved_yaml),
        split=split,
        imgsz=effective_imgsz,
        batch=effective_batch,
        conf=conf,
        iou=iou,
        device=eval_device,
        plots=True,
        project=str(run_out_dir),
        name=f"yolo_plots_{eff_tag}",
        exist_ok=True,
        verbose=False,
    )

    box = metrics.box
    mp = float(box.mp)
    mr = float(box.mr)
    map50 = float(box.map50)
    map50_95 = float(box.map)
    f1 = (2.0 * mp * mr / (mp + mr)) if (mp + mr) > 0.0 else 0.0

    # Map per-class metrics over all nc classes (unseen classes default to 0.0)
    per_class_rows: List[Dict[str, Any]] = [
        {
            "class_id": i,
            "class_name": names[i],
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "ap50": 0.0,
            "ap50_95": 0.0,
            "recall_pass": False,
        }
        for i in range(nc)
    ]

    ap_cls_idx = [int(c) for c in np.atleast_1d(box.ap_class_index).tolist()] if len(box.ap_class_index) else []
    for pos, cls_id in enumerate(ap_cls_idx):
        if 0 <= cls_id < nc:
            cp, cr, cap50, cap = box.class_result(pos)
            cp_f, cr_f, cap50_f, cap_f = float(cp), float(cr), float(cap50), float(cap)
            cf1 = (2.0 * cp_f * cr_f / (cp_f + cr_f)) if (cp_f + cr_f) > 0.0 else 0.0
            per_class_rows[cls_id] = {
                "class_id": cls_id,
                "class_name": names[cls_id],
                "precision": round(cp_f, 5),
                "recall": round(cr_f, 5),
                "f1": round(cf1, 5),
                "ap50": round(cap50_f, 5),
                "ap50_95": round(cap_f, 5),
                "recall_pass": cr_f >= NFR_CLASS_RECALL_TARGET,
            }

    min_row = min(per_class_rows, key=lambda r: r["recall"])
    failed_recall_classes = [r["class_name"] for r in per_class_rows if not r["recall_pass"]]
    nfr01_pass = (map50 >= NFR_MAP50_TARGET) and (min_row["recall"] >= NFR_CLASS_RECALL_TARGET)

    speed = dict(getattr(metrics, "speed", {}) or {})
    pre_ms = float(speed.get("preprocess", 0.0))
    inf_ms = float(speed.get("inference", 0.0))
    post_ms = float(speed.get("postprocess", 0.0))
    total_ms = pre_ms + inf_ms + post_ms
    total_fps = (1000.0 / total_ms) if total_ms > 0.0 else 0.0
    inf_fps = (1000.0 / inf_ms) if inf_ms > 0.0 else 0.0
    weights_mb = round(weights_path.stat().st_size / (1024.0 * 1024.0), 3)

    # Extract confusion matrix: matrix[pred_idx, gt_idx], index nc = background
    top_confusions: List[Dict[str, Any]] = []
    cm_obj = getattr(metrics, "confusion_matrix", None)
    if cm_obj is not None and getattr(cm_obj, "matrix", None) is not None:
        mat = np.asarray(cm_obj.matrix, dtype=np.float64)
        cm_labels = names + ["background"]
        col_sums = mat.sum(axis=0)
        n_dim = min(mat.shape[0], len(cm_labels))
        for gt_idx in range(n_dim):
            gt_total = float(col_sums[gt_idx])
            for pred_idx in range(n_dim):
                if pred_idx == gt_idx:
                    continue
                cnt = float(mat[pred_idx, gt_idx])
                if cnt <= 0.0:
                    continue
                rate = (cnt / gt_total) if gt_total > 0.0 else 0.0
                top_confusions.append(
                    {
                        "gt_class": cm_labels[gt_idx],
                        "pred_class": cm_labels[pred_idx],
                        "count": int(round(cnt)),
                        "gt_col_rate": round(rate, 4),
                        "is_background_error": (gt_idx == nc or pred_idx == nc),
                    }
                )
        # Sort class-to-class confusions first by count desc, then all confusions
        top_confusions.sort(key=lambda r: (r["is_background_error"], -r["count"], -r["gt_col_rate"]))
        top_confusions = top_confusions[:15]

    result: Dict[str, Any] = {
        "run_name": eff_run_name,
        "eval_tag": eff_tag,
        "split": split,
        "weights_path": str(weights_path),
        "weights_format": "onnx" if is_onnx else "pt",
        "weights_mb": weights_mb,
        "imgsz": effective_imgsz,
        "batch": effective_batch,
        "device": eval_device,
        "mAP50": round(map50, 5),
        "mAP50_95": round(map50_95, 5),
        "precision": round(mp, 5),
        "recall": round(mr, 5),
        "f1": round(f1, 5),
        "min_class_recall": round(float(min_row["recall"]), 5),
        "worst_class": min_row["class_name"],
        "failed_recall_classes": failed_recall_classes,
        "nfr01_pass": nfr01_pass,
        "speed_ms": {
            "preprocess": round(pre_ms, 3),
            "inference": round(inf_ms, 3),
            "postprocess": round(post_ms, 3),
            "total": round(total_ms, 3),
        },
        "fps": round(total_fps, 2),
        "inference_only_fps": round(inf_fps, 2),
        "per_class": per_class_rows,
        "top_confusions": top_confusions,
        "yolo_plots_dir": str(yolo_plot_dir),
    }

    # Write outputs
    metrics_json_path = run_out_dir / f"metrics_{eff_tag}.json"
    metrics_json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    per_class_csv_path = run_out_dir / f"per_class_{eff_tag}.csv"
    with open(per_class_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["class_id", "class_name", "precision", "recall", "f1", "ap50", "ap50_95", "recall_pass"],
        )
        writer.writeheader()
        writer.writerows(per_class_rows)

    conf_csv_path = run_out_dir / f"confusion_top_pairs_{eff_tag}.csv"
    with open(conf_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["gt_class", "pred_class", "count", "gt_col_rate", "is_background_error"],
        )
        writer.writeheader()
        writer.writerows(top_confusions)

    report_md_path = run_out_dir / f"report_{eff_tag}.md"
    _write_eval_markdown(result, report_md_path)

    return result


def _write_eval_markdown(res: Dict[str, Any], out_path: Path) -> None:
    """Write single-run evaluation report in Markdown."""
    badge = "PASS" if res["nfr01_pass"] else "FAIL"
    lines = [
        f"# Evaluation Report: `{res['run_name']}` ({res['eval_tag']})",
        "",
        f"- **Weights**: `{res['weights_path']}` ({res['weights_format'].upper()}, {res['weights_mb']} MB)",
        f"- **Split / ImgSz / Batch / Device**: `{res['split']}` / `{res['imgsz']}` / `{res['batch']}` / `{res['device']}`",
        f"- **NFR-01 Status** (mAP50 >= {NFR_MAP50_TARGET} & Min Recall >= {NFR_CLASS_RECALL_TARGET}): **{badge}**",
        "",
        "## Headline Metrics",
        "",
        "| mAP50 | mAP50-95 | Precision | Recall | F1 | Min Class Recall (Worst) | Total FPS | Inf FPS |",
        "|---:|---:|---:|---:|---:|---|---:|---:|",
        f"| {res['mAP50']:.4f} | {res['mAP50_95']:.4f} | {res['precision']:.4f} | {res['recall']:.4f} | "
        f"{res['f1']:.4f} | {res['min_class_recall']:.4f} ({res['worst_class']}) | {res['fps']:.1f} | {res['inference_only_fps']:.1f} |",
        "",
        "## Per-Class Metrics",
        "",
        "| ID | Class | Precision | Recall | F1 | AP50 | AP50-95 | Recall >= 0.80 |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in res["per_class"]:
        ok = "PASS" if r["recall_pass"] else "FAIL (!)"
        lines.append(
            f"| {r['class_id']} | {r['class_name']} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['f1']:.4f} | {r['ap50']:.4f} | {r['ap50_95']:.4f} | {ok} |"
        )

    lines.extend(["", "## Top Confused Pairs (R-03 Analysis)", ""])
    if res["top_confusions"]:
        lines.append("| Ground Truth | Predicted | Count | GT Rate | Background Error |")
        lines.append("|---|---|---:|---:|---|")
        for c in res["top_confusions"]:
            lines.append(
                f"| {c['gt_class']} | {c['pred_class']} | {c['count']} | {c['gt_col_rate']:.3f} | {c['is_background_error']} |"
            )
    else:
        lines.append("No off-diagonal confusions recorded.")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _discover_weights(runs_dir: Path) -> List[Path]:
    """Find all best.pt checkpoints under a runs directory."""
    return sorted(runs_dir.glob("*/weights/best.pt"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 .pt or .onnx weights on Naruto dataset.")
    parser.add_argument("--weights", nargs="*", default=[], help="One or more .pt / .onnx weight paths")
    parser.add_argument("--runs-dir", type=str, default=None, help="Auto-discover */weights/best.pt under directory")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATASET_DIR), help="Dataset dir or data.yaml")
    parser.add_argument("--split", choices=["val", "test", "both"], default="val", help="Split(s) to evaluate")
    parser.add_argument("--eval-tag", type=str, default=None, help="Custom evaluation tag (defaults to split name)")
    parser.add_argument("--imgsz", type=int, default=None, help="Override inference image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size for .pt evaluation")
    parser.add_argument("--conf", type=float, default=0.001, help="Confidence threshold for val")
    parser.add_argument("--iou", type=float, default=0.6, help="NMS IoU threshold for val")
    parser.add_argument("--device", type=str, default=None, help="Device ('0', 'cpu', etc.)")
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "results" / "eval"), help="Output directory")
    args = parser.parse_args()

    weight_paths: List[Path] = [Path(w) for w in args.weights]
    if args.runs_dir:
        rdir = Path(args.runs_dir)
        if not rdir.is_absolute():
            rdir = (PROJECT_ROOT / rdir).resolve()
        weight_paths.extend(_discover_weights(rdir))

    if not weight_paths:
        parser.error("Provide at least one path via --weights or --runs-dir.")

    splits = ["val", "test"] if args.split == "both" else [args.split]
    for wp in weight_paths:
        for sp in splits:
            tag = args.eval_tag if (args.eval_tag and len(splits) == 1) else sp
            res = evaluate_model(
                weights=wp,
                data_yaml=args.data,
                split=sp,
                imgsz=args.imgsz,
                batch=args.batch,
                conf=args.conf,
                iou=args.iou,
                device=args.device,
                out_dir=args.out_dir,
                eval_tag=tag,
            )
            status = "PASS" if res["nfr01_pass"] else "FAIL"
            print(
                f"[{status}] {res['run_name']} ({res['eval_tag']}) | "
                f"mAP50={res['mAP50']:.4f} mAP50-95={res['mAP50_95']:.4f} "
                f"P={res['precision']:.4f} R={res['recall']:.4f} "
                f"minR={res['min_class_recall']:.4f}({res['worst_class']}) "
                f"FPS={res['fps']:.1f}"
            )


if __name__ == "__main__":
    main()
