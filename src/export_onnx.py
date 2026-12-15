"""Export YOLOv8 .pt to static ONNX, build calibration set, and verify PT-vs-ONNX parity."""

from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import random
import shutil
import sys
from typing import Any, Dict, List, Optional

import onnx
from ultralytics import YOLO
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_utils import (
    DEFAULT_DATASET_DIR,
    NFR_QUANT_DROP_MAX,
    get_split_dirs,
    list_images,
    load_class_names,
    resolve_data_yaml,
)
from src.evaluate import _infer_pt_imgsz, evaluate_model


def _infer_run_name(weights_path: Path) -> str:
    if weights_path.parent.name == "weights" and weights_path.parent.parent.name:
        return weights_path.parent.parent.name
    return weights_path.stem


def _tensor_shape_list(tensor_info: onnx.ValueInfoProto) -> List[Any]:
    dims = []
    for d in tensor_info.type.tensor_type.shape.dim:
        if d.dim_value > 0:
            dims.append(int(d.dim_value))
        elif d.dim_param:
            dims.append(str(d.dim_param))
        else:
            dims.append("?")
    return dims


def _build_calibration_set(
    resolved_yaml: Path,
    calib_split: str,
    calib_per_class: int,
    calib_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Sample stratified images per class for TOPST AI-G quantization calibration."""
    split_key = "val" if calib_split == "valid" else calib_split
    split_dirs = get_split_dirs(resolved_yaml)
    if split_key not in split_dirs:
        raise FileNotFoundError(
            f"Split '{calib_split}' not found in {resolved_yaml}. Available: {list(split_dirs.keys())}"
        )

    names = load_class_names(resolved_yaml)
    images_dir, labels_dir = split_dirs[split_key]
    by_class: Dict[int, List[Path]] = defaultdict(list)

    for img_path in list_images(images_dir):
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        with open(lbl_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if not lines:
            continue
        first_cls = int(float(lines[0].split()[0]))
        if 0 <= first_cls < len(names):
            by_class[first_cls].append(img_path)

    if calib_dir.exists():
        shutil.rmtree(calib_dir)
    calib_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    selected_paths: List[Path] = []
    per_class_counts: Dict[str, int] = {}

    for cls_id, cls_name in enumerate(names):
        candidates = sorted(by_class.get(cls_id, []))
        k = min(calib_per_class, len(candidates))
        chosen = rng.sample(candidates, k) if k < len(candidates) else candidates
        per_class_counts[cls_name] = len(chosen)
        for src_img in chosen:
            dst_name = f"{cls_id:02d}_{cls_name}_{src_img.name}"
            dst_img = calib_dir / dst_name
            shutil.copy2(src_img, dst_img)
            selected_paths.append(dst_img)

    return {
        "source_split": split_key,
        "total_images": len(selected_paths),
        "per_class_counts": per_class_counts,
        "selected_files": [p.name for p in selected_paths],
        "classes": names,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLOv8 .pt to ONNX and prepare AI-G handoff bundle.")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .pt weights")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATASET_DIR), help="Dataset dir or data.yaml")
    parser.add_argument("--imgsz", type=int, default=None, help="Input size (auto-inferred from model/args.yaml)")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version (default: 12)")
    simplify_group = parser.add_mutually_exclusive_group()
    simplify_group.add_argument("--simplify", action="store_true", help="Force ONNX simplify")
    simplify_group.add_argument("--no-simplify", action="store_true", help="Disable ONNX simplify")
    parser.add_argument("--calib-split", type=str, default="valid", help="Split to sample calibration images from")
    parser.add_argument("--calib-per-class", type=int, default=15, help="Images per class for calibration")
    parser.add_argument("--out-dir", type=str, default=None, help="Output handoff directory (default: exports/<run_name>)")
    parser.add_argument("--verify-split", choices=["val", "test"], default="val", help="Split for PT-vs-ONNX check")
    parser.add_argument("--no-verify", action="store_true", help="Skip PT-vs-ONNX parity evaluation")
    parser.add_argument("--device", type=str, default=None, help="Device for PT verification ('0' or 'cpu')")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = (PROJECT_ROOT / weights_path).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    resolved_yaml = resolve_data_yaml(args.data)
    run_name = _infer_run_name(weights_path)
    out_dir = Path(args.out_dir) if args.out_dir else (PROJECT_ROOT / "exports" / run_name)
    if not out_dir.is_absolute():
        out_dir = (PROJECT_ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path))
    imgsz = args.imgsz if args.imgsz is not None else _infer_pt_imgsz(weights_path, model)

    if args.simplify:
        use_simplify = True
    elif args.no_simplify:
        use_simplify = False
    else:
        use_simplify = importlib.util.find_spec("onnxslim") is not None

    print(f"Exporting {weights_path} -> ONNX (imgsz={imgsz}, opset={args.opset}, batch=1, simplify={use_simplify})")
    exported_raw = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            opset=args.opset,
            dynamic=False,
            simplify=use_simplify,
            batch=1,
        )
    )

    target_onnx = out_dir / f"{run_name}_imgsz{imgsz}_opset{args.opset}.onnx"
    shutil.copy2(exported_raw, target_onnx)

    # Validate ONNX graph and inspect tensor IO
    onnx_model = onnx.load(str(target_onnx))
    onnx.checker.check_model(onnx_model)
    inputs_info = [
        {"name": inp.name, "shape": _tensor_shape_list(inp)} for inp in onnx_model.graph.input
    ]
    outputs_info = [
        {"name": out.name, "shape": _tensor_shape_list(out)} for out in onnx_model.graph.output
    ]
    onnx_mb = round(target_onnx.stat().st_size / (1024.0 * 1024.0), 3)
    print(f"ONNX validated : {target_onnx} ({onnx_mb} MB)")
    print(f"  Inputs       : {inputs_info}")
    print(f"  Outputs      : {outputs_info}")

    # Build calibration set (FR-04 / IF-01)
    calib_dir = out_dir / "calibration_images"
    calib_info = _build_calibration_set(
        resolved_yaml=resolved_yaml,
        calib_split=args.calib_split,
        calib_per_class=args.calib_per_class,
        calib_dir=calib_dir,
    )
    calib_list_path = out_dir / "calibration_list.txt"
    calib_list_path.write_text(
        "\n".join(f"calibration_images/{fn}" for fn in calib_info["selected_files"]) + "\n",
        encoding="utf-8",
    )
    classes_txt_path = out_dir / "classes.txt"
    classes_txt_path.write_text("\n".join(calib_info["classes"]) + "\n", encoding="utf-8")
    print(f"Calibration set: {calib_info['total_images']} images -> {calib_dir}")

    # Parity verification (NFR-04)
    parity_report: Optional[Dict[str, Any]] = None
    if not args.no_verify:
        verify_dir = out_dir / "verify_eval"
        pt_res = evaluate_model(
            weights=weights_path,
            data_yaml=resolved_yaml,
            split=args.verify_split,
            imgsz=imgsz,
            batch=16,
            device=args.device,
            out_dir=verify_dir,
            run_name=f"{run_name}_pt",
            eval_tag=args.verify_split,
        )
        onnx_res = evaluate_model(
            weights=target_onnx,
            data_yaml=resolved_yaml,
            split=args.verify_split,
            imgsz=imgsz,
            batch=1,
            device=args.device,
            out_dir=verify_dir,
            run_name=f"{run_name}_onnx",
            eval_tag=args.verify_split,
        )
        delta_map50 = round(float(pt_res["mAP50"]) - float(onnx_res["mAP50"]), 5)
        delta_min_recall = round(float(pt_res["min_class_recall"]) - float(onnx_res["min_class_recall"]), 5)
        parity_pass = delta_map50 <= NFR_QUANT_DROP_MAX
        parity_report = {
            "split": args.verify_split,
            "pt_mAP50": pt_res["mAP50"],
            "onnx_mAP50": onnx_res["mAP50"],
            "delta_mAP50": delta_map50,
            "pt_min_class_recall": pt_res["min_class_recall"],
            "onnx_min_class_recall": onnx_res["min_class_recall"],
            "delta_min_class_recall": delta_min_recall,
            "nfr04_drop_limit": NFR_QUANT_DROP_MAX,
            "parity_pass": parity_pass,
        }
        print(
            f"Parity [{args.verify_split}]: PT mAP50={pt_res['mAP50']:.4f} vs "
            f"ONNX mAP50={onnx_res['mAP50']:.4f} (drop={delta_map50:+.5f}, "
            f"limit<={NFR_QUANT_DROP_MAX}) -> {'PASS' if parity_pass else 'FAIL'}"
        )

    export_report = {
        "run_name": run_name,
        "source_pt": str(weights_path),
        "exported_onnx": str(target_onnx),
        "onnx_mb": onnx_mb,
        "imgsz": imgsz,
        "opset": args.opset,
        "simplify": use_simplify,
        "inputs": inputs_info,
        "outputs": outputs_info,
        "calibration": {
            "dir": str(calib_dir),
            "list_file": str(calib_list_path),
            "classes_file": str(classes_txt_path),
            "source_split": calib_info["source_split"],
            "total_images": calib_info["total_images"],
            "per_class_counts": calib_info["per_class_counts"],
        },
        "parity": parity_report,
    }

    report_json = out_dir / "export_report.json"
    report_json.write_text(json.dumps(export_report, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest_lines = [
        f"# TOPST AI-G Handoff Manifest: `{run_name}`",
        "",
        f"- **ONNX File**: `{target_onnx.name}` ({onnx_mb} MB)",
        f"- **Source PT**: `{weights_path}`",
        f"- **Input Size / Opset / Simplify**: `{imgsz}x{imgsz}` (static batch=1) / opset `{args.opset}` / `{use_simplify}`",
        f"- **ONNX Inputs**: `{inputs_info}`",
        f"- **ONNX Outputs**: `{outputs_info}`",
        f"- **Calibration Images**: `{calib_info['total_images']}` images in `calibration_images/` (`calibration_list.txt`, `classes.txt`)",
    ]
    if parity_report is not None:
        manifest_lines.extend([
            "",
            f"## PT vs ONNX Parity (`{parity_report['split']}`)",
            "",
            "| Metric | PyTorch (.pt) | ONNX (.onnx) | Drop (PT - ONNX) | Status |",
            "|---|---:|---:|---:|---|",
            f"| mAP50 | {parity_report['pt_mAP50']:.4f} | {parity_report['onnx_mAP50']:.4f} | "
            f"{parity_report['delta_mAP50']:+.5f} | {'PASS' if parity_report['parity_pass'] else 'FAIL'} (<= {NFR_QUANT_DROP_MAX}) |",
            f"| Min Class Recall | {parity_report['pt_min_class_recall']:.4f} | {parity_report['onnx_min_class_recall']:.4f} | "
            f"{parity_report['delta_min_class_recall']:+.5f} | - |",
        ])
    manifest_lines.extend([
        "",
        "## AI-G Quantization Notes (FR-04 / NFR-04)",
        "",
        "1. Copy this folder (`*.onnx`, `calibration_images/`, `calibration_list.txt`, `classes.txt`) to the AI-G conversion environment.",
        "2. Also capture real classroom/demo webcam images (WBS 1.2 / 6.1) and mix them into calibration if lighting differs from Roboflow.",
        "3. After AI-G NPU quantization, verify NFR-04 (`mAP50` drop <= 0.05) and NFR-02 (`FPS >= 10`).",
        "",
    ])
    (out_dir / "handoff_manifest.md").write_text("\n".join(manifest_lines), encoding="utf-8")


if __name__ == "__main__":
    main()
