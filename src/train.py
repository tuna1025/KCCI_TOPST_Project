"""Multi-experiment YOLOv8 training & automatic evaluation orchestrator."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any, Dict, List
import yaml

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.compare_metrics import generate_comparison
from src.dataset_utils import DEFAULT_DATASET_DIR, resolve_data_yaml
from src.evaluate import evaluate_model


def _load_experiments_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Experiment config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if "experiments" not in cfg or not isinstance(cfg["experiments"], dict):
        raise ValueError(f"Invalid experiments.yaml structure in {config_path}")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLOv8 experiments and compare metrics.")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "experiments.yaml"),
        help="Path to experiments YAML config",
    )
    parser.add_argument(
        "--exp",
        nargs="+",
        default=["v8n_640_domain_aug"],
        help="Experiment preset name(s) or 'all'",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DEFAULT_DATASET_DIR),
        help="Dataset directory or data.yaml",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=str(PROJECT_ROOT / "runs" / "train"),
        help="Training output project directory",
    )
    parser.add_argument(
        "--eval-dir",
        type=str,
        default=str(PROJECT_ROOT / "results" / "eval"),
        help="Evaluation output directory",
    )
    parser.add_argument(
        "--comparison-dir",
        type=str,
        default=str(PROJECT_ROOT / "results" / "comparison"),
        help="Comparison summary & charts directory",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size")
    parser.add_argument("--imgsz", type=int, default=None, help="Override image size")
    parser.add_argument("--fraction", type=float, default=1.0, help="Dataset fraction (0.0-1.0) for smoke tests")
    parser.add_argument("--device", type=str, default=None, help="Device ('0', 'cpu', etc.)")
    parser.add_argument("--workers", type=int, default=None, help="Override DataLoader workers")
    parser.add_argument("--resume", action="store_true", help="Resume from last.pt if present")
    parser.add_argument("--no-eval-after", action="store_true", help="Skip automatic evaluation & comparison")
    parser.add_argument(
        "--eval-splits",
        nargs="+",
        default=["val", "test"],
        choices=["val", "test"],
        help="Splits to evaluate after each training run",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (PROJECT_ROOT / cfg_path).resolve()
    full_cfg = _load_experiments_config(cfg_path)
    common_cfg: Dict[str, Any] = dict(full_cfg.get("common", {}) or {})
    all_exps: Dict[str, Dict[str, Any]] = full_cfg["experiments"]

    if len(args.exp) == 1 and args.exp[0].lower() == "all":
        selected_exps = list(all_exps.keys())
    else:
        unknown = [e for e in args.exp if e not in all_exps]
        if unknown:
            raise ValueError(
                f"Unknown experiment(s): {unknown}. Available: {list(all_exps.keys())}"
            )
        selected_exps = args.exp

    resolved_data_yaml = resolve_data_yaml(args.dataset)
    project_dir = Path(args.project)
    if not project_dir.is_absolute():
        project_dir = (PROJECT_ROOT / project_dir).resolve()
    eval_dir = Path(args.eval_dir)
    if not eval_dir.is_absolute():
        eval_dir = (PROJECT_ROOT / eval_dir).resolve()
    comp_dir = Path(args.comparison_dir)
    if not comp_dir.is_absolute():
        comp_dir = (PROJECT_ROOT / comp_dir).resolve()

    device = args.device if args.device is not None else ("0" if torch.cuda.is_available() else "cpu")

    print(f"Resolved dataset : {resolved_data_yaml}")
    print(f"Device           : {device}")
    print(f"Experiments      : {selected_exps}")

    succeeded_runs: List[str] = []

    for exp_name in selected_exps:
        exp_cfg = dict(common_cfg)
        exp_cfg.update(all_exps[exp_name])
        exp_desc = exp_cfg.pop("description", "")
        model_name = str(exp_cfg.pop("model", "yolov8n.pt"))

        if args.epochs is not None:
            exp_cfg["epochs"] = args.epochs
        if args.batch is not None:
            exp_cfg["batch"] = args.batch
        if args.imgsz is not None:
            exp_cfg["imgsz"] = args.imgsz
        if args.workers is not None:
            exp_cfg["workers"] = args.workers

        exp_cfg["data"] = str(resolved_data_yaml)
        exp_cfg["project"] = str(project_dir)
        exp_cfg["name"] = exp_name
        exp_cfg["exist_ok"] = True
        exp_cfg["device"] = device
        exp_cfg["fraction"] = args.fraction

        run_dir = project_dir / exp_name
        run_dir.mkdir(parents=True, exist_ok=True)
        resolved_exp_yaml = run_dir / "exp_config_resolved.yaml"
        resolved_exp_yaml.write_text(
            yaml.safe_dump({"experiment": exp_name, "description": exp_desc, "model": model_name, **exp_cfg}, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        print(f"\n=== Training [{exp_name}] ({exp_desc}) ===")
        print(f"Model={model_name} | imgsz={exp_cfg.get('imgsz')} | epochs={exp_cfg.get('epochs')} | batch={exp_cfg.get('batch')} | fraction={args.fraction}")

        last_pt = run_dir / "weights" / "last.pt"
        if args.resume and last_pt.exists():
            print(f"Resuming from {last_pt}")
            model = YOLO(str(last_pt))
            train_kwargs = {"resume": True, "device": device}
        else:
            model = YOLO(model_name)
            train_kwargs = exp_cfg

        t0 = time.time()
        model.train(**train_kwargs)
        elapsed = time.time() - t0
        print(f"Finished [{exp_name}] in {elapsed / 60.0:.2f} min")

        best_pt = run_dir / "weights" / "best.pt"
        target_weights = best_pt if best_pt.exists() else (last_pt if last_pt.exists() else None)
        if target_weights is None:
            print(f"WARNING: No weights found for {exp_name} under {run_dir / 'weights'}")
            continue

        succeeded_runs.append(exp_name)

        if not args.no_eval_after:
            eval_imgsz = int(exp_cfg.get("imgsz", 640))
            eval_batch = int(exp_cfg.get("batch", 16))
            for sp in args.eval_splits:
                res = evaluate_model(
                    weights=target_weights,
                    data_yaml=resolved_data_yaml,
                    split=sp,
                    imgsz=eval_imgsz,
                    batch=eval_batch,
                    device=device,
                    out_dir=eval_dir,
                    run_name=exp_name,
                    eval_tag=sp,
                )
                status = "PASS" if res["nfr01_pass"] else "FAIL"
                print(
                    f"  Eval [{sp}] -> [{status}] mAP50={res['mAP50']:.4f} "
                    f"minR={res['min_class_recall']:.4f}({res['worst_class']}) FPS={res['fps']:.1f}"
                )

    if not args.no_eval_after and succeeded_runs:
        comp = generate_comparison(eval_dir=eval_dir, out_dir=comp_dir)
        print("\n=== Comparison Generated ===")
        print(f"  Summary MD   : {comp['summary_md']}")
        print(f"  Summary CSV  : {comp['summary_csv']}")
        print(f"  Overall Chart: {comp['overall_png']}")
        print(f"  Recall Map   : {comp['heatmap_png']}")


if __name__ == "__main__":
    main()
