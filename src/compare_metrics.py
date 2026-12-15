"""Aggregate and visualize multi-experiment YOLOv8 evaluation metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_utils import NFR_CLASS_RECALL_TARGET, NFR_MAP50_TARGET


def _load_metric_files(
    eval_dir: Path,
    split_filter: Optional[str] = None,
    tag_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Recursively load metrics_*.json files under eval_dir."""
    records: List[Dict[str, Any]] = []
    for path in sorted(eval_dir.rglob("metrics_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if split_filter and data.get("split") != split_filter:
            continue
        if tag_filter and data.get("eval_tag") != tag_filter:
            continue
        records.append(data)

    records.sort(
        key=lambda r: (
            str(r.get("eval_tag", "")),
            -float(r.get("mAP50", 0.0)),
            -float(r.get("min_class_recall", 0.0)),
        )
    )
    return records


def _display_label(rec: Dict[str, Any]) -> str:
    return f"{rec['run_name']} [{rec['eval_tag']}]"


def _write_summary_csv(records: List[Dict[str, Any]], out_path: Path) -> None:
    fieldnames = [
        "run_name",
        "eval_tag",
        "split",
        "weights_format",
        "imgsz",
        "weights_mb",
        "mAP50",
        "mAP50_95",
        "precision",
        "recall",
        "f1",
        "min_class_recall",
        "worst_class",
        "failed_recall_classes",
        "nfr01_pass",
        "fps",
        "inference_only_fps",
        "total_ms",
        "weights_path",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "run_name": r["run_name"],
                    "eval_tag": r["eval_tag"],
                    "split": r["split"],
                    "weights_format": r["weights_format"],
                    "imgsz": r["imgsz"],
                    "weights_mb": r["weights_mb"],
                    "mAP50": r["mAP50"],
                    "mAP50_95": r["mAP50_95"],
                    "precision": r["precision"],
                    "recall": r["recall"],
                    "f1": r["f1"],
                    "min_class_recall": r["min_class_recall"],
                    "worst_class": r["worst_class"],
                    "failed_recall_classes": ", ".join(r.get("failed_recall_classes", [])),
                    "nfr01_pass": r["nfr01_pass"],
                    "fps": r["fps"],
                    "inference_only_fps": r["inference_only_fps"],
                    "total_ms": r.get("speed_ms", {}).get("total", 0.0),
                    "weights_path": r["weights_path"],
                }
            )


def _write_summary_md(records: List[Dict[str, Any]], out_path: Path) -> None:
    lines: List[str] = [
        "# Model Performance Comparison Summary",
        "",
        f"- **NFR-01 Target**: `mAP50 >= {NFR_MAP50_TARGET:.2f}` AND every class `Recall >= {NFR_CLASS_RECALL_TARGET:.2f}`",
        "",
        "## Overall Leaderboard",
        "",
        "| Model | Tag | ImgSz | Format | MB | mAP50 | mAP50-95 | Precision | Recall | F1 | Min Recall (Worst) | Total FPS | NFR-01 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in records:
        badge = "PASS" if r["nfr01_pass"] else "FAIL"
        lines.append(
            f"| `{r['run_name']}` | {r['eval_tag']} | {r['imgsz']} | {r['weights_format'].upper()} | "
            f"{r['weights_mb']:.2f} | {r['mAP50']:.4f} | {r['mAP50_95']:.4f} | {r['precision']:.4f} | "
            f"{r['recall']:.4f} | {r['f1']:.4f} | {r['min_class_recall']:.4f} ({r['worst_class']}) | "
            f"{r['fps']:.1f} | **{badge}** |"
        )

    # Collect ordered class list from the first record
    class_names = [c["class_name"] for c in records[0].get("per_class", [])]
    if class_names:
        col_headers = [_display_label(r) for r in records]

        lines.extend([
            "",
            f"## Per-Class Recall Matrix (`(!)` marks < {NFR_CLASS_RECALL_TARGET:.2f})",
            "",
            "| Class | " + " | ".join(col_headers) + " |",
            "|---|" + "|".join("---:" for _ in records) + "|",
        ])
        for cls_name in class_names:
            vals = []
            for r in records:
                entry = next((c for c in r.get("per_class", []) if c["class_name"] == cls_name), None)
                if entry is None:
                    vals.append("-")
                else:
                    rec_val = float(entry["recall"])
                    mark = " (!)" if rec_val < NFR_CLASS_RECALL_TARGET else ""
                    vals.append(f"{rec_val:.3f}{mark}")
            lines.append(f"| {cls_name} | " + " | ".join(vals) + " |")

        lines.extend([
            "",
            "## Per-Class AP50 Matrix",
            "",
            "| Class | " + " | ".join(col_headers) + " |",
            "|---|" + "|".join("---:" for _ in records) + "|",
        ])
        for cls_name in class_names:
            vals = []
            for r in records:
                entry = next((c for c in r.get("per_class", []) if c["class_name"] == cls_name), None)
                vals.append(f"{float(entry['ap50']):.3f}" if entry is not None else "-")
            lines.append(f"| {cls_name} | " + " | ".join(vals) + " |")

    lines.extend(["", "## Top 5 Confused Pairs per Model (R-03)", ""])
    for r in records:
        lines.append(f"### `{_display_label(r)}`")
        top5 = [c for c in r.get("top_confusions", []) if not c.get("is_background_error", False)][:5]
        if not top5:
            top5 = r.get("top_confusions", [])[:5]
        if not top5:
            lines.append("- No confusions recorded.")
        else:
            for c in top5:
                lines.append(
                    f"- GT `{c['gt_class']}` -> Pred `{c['pred_class']}`: "
                    f"{c['count']} ({c['gt_col_rate']*100:.1f}% of GT)"
                )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def _plot_overall_comparison(records: List[Dict[str, Any]], out_path: Path) -> None:
    labels = [_display_label(r) for r in records]
    x = np.arange(len(records))

    metric_specs = [
        ("mAP50", "mAP50", "#1f77b4"),
        ("mAP50_95", "mAP50-95", "#4c9ed9"),
        ("precision", "Precision", "#2ca02c"),
        ("recall", "Recall", "#ff7f0e"),
        ("min_class_recall", "Min Class Recall", "#d62728"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(max(12, len(records) * 2.6 + 4), 5.8), gridspec_kw={"width_ratios": [2.2, 1.2]})

    width = 0.8 / len(metric_specs)
    for idx, (key, title, color) in enumerate(metric_specs):
        vals = [float(r.get(key, 0.0)) for r in records]
        offset = (idx - (len(metric_specs) - 1) / 2.0) * width
        bars = ax1.bar(x + offset, vals, width=width, label=title, color=color)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax1.axhline(NFR_MAP50_TARGET, color="#1f77b4", linestyle="--", linewidth=1.2, label=f"NFR-01 mAP50 ({NFR_MAP50_TARGET})")
    ax1.axhline(NFR_CLASS_RECALL_TARGET, color="#d62728", linestyle=":", linewidth=1.3, label=f"NFR-01 Min Recall ({NFR_CLASS_RECALL_TARGET})")
    ax1.set_ylim(0.0, 1.12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylabel("Score")
    ax1.set_title("Detection Accuracy Metrics vs NFR-01 Thresholds")
    ax1.grid(axis="y", linestyle="--", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=7.5, ncol=2)

    fps_vals = [float(r.get("fps", 0.0)) for r in records]
    mb_vals = [float(r.get("weights_mb", 0.0)) for r in records]
    bars_fps = ax2.bar(x - 0.18, fps_vals, width=0.36, color="#3182ce", label="Total FPS")
    for b, v in zip(bars_fps, fps_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + max(fps_vals, default=1) * 0.015, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    ax2.set_ylabel("Total FPS (val)", color="#3182ce")
    ax2.tick_params(axis="y", labelcolor="#3182ce")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
    ax2.set_title("Speed (FPS) & Model Size (MB)")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)

    ax2_r = ax2.twinx()
    bars_mb = ax2_r.bar(x + 0.18, mb_vals, width=0.36, color="#ed8936", label="Size (MB)")
    for b, v in zip(bars_mb, mb_vals):
        ax2_r.text(b.get_x() + b.get_width() / 2.0, v + max(mb_vals, default=1) * 0.015, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax2_r.set_ylabel("Weights Size (MB)", color="#dd6b20")
    ax2_r.tick_params(axis="y", labelcolor="#dd6b20")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_recall_heatmap(records: List[Dict[str, Any]], out_path: Path) -> None:
    class_names = [c["class_name"] for c in records[0].get("per_class", [])]
    if not class_names:
        return

    mat = np.zeros((len(class_names), len(records)), dtype=np.float64)
    for col_idx, r in enumerate(records):
        lookup = {c["class_name"]: float(c["recall"]) for c in r.get("per_class", [])}
        for row_idx, cls_name in enumerate(class_names):
            mat[row_idx, col_idx] = lookup.get(cls_name, 0.0)

    col_labels = [_display_label(r) for r in records]
    fig_w = max(7.5, len(records) * 1.9 + 2.5)
    fig_h = max(6.0, len(class_names) * 0.45 + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Class Recall")

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=20, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_yticklabels(class_names, fontsize=9.5)

    for row_idx in range(len(class_names)):
        for col_idx in range(len(records)):
            val = mat[row_idx, col_idx]
            txt_color = "white" if val < 0.45 or val > 0.88 else "black"
            marker = " *" if val < NFR_CLASS_RECALL_TARGET else ""
            ax.text(
                col_idx,
                row_idx,
                f"{val:.3f}{marker}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=8.5,
                fontweight="bold" if val < NFR_CLASS_RECALL_TARGET else "normal",
            )

    ax.set_title(f"Per-Class Recall Heatmap (* indicates < {NFR_CLASS_RECALL_TARGET:.2f} NFR-01 threshold)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_comparison(
    eval_dir: str | Path,
    out_dir: str | Path,
    split_filter: Optional[str] = None,
    tag_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Load metrics_*.json files under eval_dir and generate comparison CSV/MD/PNGs."""
    eval_path = Path(eval_dir)
    if not eval_path.is_absolute():
        eval_path = (PROJECT_ROOT / eval_path).resolve()
    out_path = Path(out_dir)
    if not out_path.is_absolute():
        out_path = (PROJECT_ROOT / out_path).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    records = _load_metric_files(eval_path, split_filter=split_filter, tag_filter=tag_filter)
    if not records:
        raise FileNotFoundError(f"No metrics_*.json files found under {eval_path}")

    csv_path = out_path / "summary.csv"
    md_path = out_path / "summary.md"
    overall_png = out_path / "overall_comparison.png"
    heatmap_png = out_path / "per_class_recall_heatmap.png"

    _write_summary_csv(records, csv_path)
    _write_summary_md(records, md_path)
    _plot_overall_comparison(records, overall_png)
    _plot_recall_heatmap(records, heatmap_png)

    return {
        "count": len(records),
        "records": records,
        "summary_csv": str(csv_path),
        "summary_md": str(md_path),
        "overall_png": str(overall_png),
        "heatmap_png": str(heatmap_png),
    }


def _print_table(records: List[Dict[str, Any]]) -> None:
    header = (
        f"{'Run Name':30s} {'Tag':6s} {'Img':>4s} {'mAP50':>7s} {'mAP95':>7s} "
        f"{'P':>6s} {'R':>6s} {'MinR(Class)':>16s} {'FPS':>6s} {'NFR01':>6s}"
    )
    print(header)
    print("-" * len(header))
    for r in records:
        min_str = f"{r['min_class_recall']:.3f}({r['worst_class']})"
        badge = "PASS" if r["nfr01_pass"] else "FAIL"
        print(
            f"{r['run_name'][:30]:30s} {r['eval_tag'][:6]:6s} {r['imgsz']:4d} "
            f"{r['mAP50']:7.4f} {r['mAP50_95']:7.4f} {r['precision']:6.4f} "
            f"{r['recall']:6.4f} {min_str:>16s} {r['fps']:6.1f} {badge:>6s}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare YOLOv8 evaluation metrics across runs.")
    parser.add_argument("--eval-dir", type=str, default=str(PROJECT_ROOT / "results" / "eval"))
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "results" / "comparison"))
    parser.add_argument("--split", type=str, default=None, help="Optional split filter (val/test)")
    parser.add_argument("--eval-tag", type=str, default=None, help="Optional eval_tag filter")
    args = parser.parse_args()

    res = generate_comparison(
        eval_dir=args.eval_dir,
        out_dir=args.out_dir,
        split_filter=args.split,
        tag_filter=args.eval_tag,
    )
    _print_table(res["records"])
    print(f"\nComparison artifacts saved to: {Path(args.out_dir).resolve()}")


if __name__ == "__main__":
    main()
