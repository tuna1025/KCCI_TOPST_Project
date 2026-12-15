"""Interactive webcam collector that saves raw frames and YOLO bounding-box labels."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset_utils import DEFAULT_DATASET_DIR, load_class_names, resolve_data_yaml


def _clamp_box(xc: float, yc: float, box_h: float, frame_w: int, frame_h: int) -> Tuple[float, float, float, float]:
    """Compute clamped normalized (xc, yc, bw, bh) for a square pixel guide box."""
    side_px = max(32.0, min(float(frame_w), float(frame_h)) * box_h)
    bw = min(0.95, side_px / float(frame_w))
    bh = min(0.95, side_px / float(frame_h))
    xc = max(bw / 2.0, min(1.0 - bw / 2.0, xc))
    yc = max(bh / 2.0, min(1.0 - bh / 2.0, yc))
    return xc, yc, bw, bh


def _save_sample(
    raw_frame,
    images_dir: Path,
    labels_dir: Path,
    cls_id: int,
    cls_name: str,
    xc: float,
    yc: float,
    bw: float,
    bh: float,
) -> Tuple[Path, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    stem = f"{cls_name}_{stamp}"
    img_path = images_dir / f"{stem}.jpg"
    lbl_path = labels_dir / f"{stem}.txt"
    cv2.imwrite(str(img_path), raw_frame)
    lbl_path.write_text(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
    return img_path, lbl_path


def _scan_existing_counts(labels_dir: Path, names: List[str]) -> Dict[str, int]:
    """Scan existing YOLO label files to count saved samples per class."""
    counts: Dict[str, int] = {n: 0 for n in names}
    if not labels_dir.exists():
        return counts
    for lbl_path in labels_dir.glob("*.txt"):
        try:
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                continue
            cls_id = int(float(lines[0].split()[0]))
            if 0 <= cls_id < len(names):
                counts[names[cls_id]] += 1
        except Exception:
            continue
    return counts


def _draw_progress_strip(
    vis,
    names: List[str],
    disk_counts: Dict[str, int],
    active_idx: int,
    target_per_class: int,
) -> None:
    """Draw a compact bottom strip showing total saved counts for all 12 classes."""
    h, w = vis.shape[:2]
    strip_h = 56
    cv2.rectangle(vis, (0, h - strip_h), (w, h), (20, 24, 34), -1)

    n_cls = len(names)
    per_row = (n_cls + 1) // 2
    cell_w = max(80, (w - 20) // per_row)
    for idx, cls_name in enumerate(names):
        row = idx // per_row
        col = idx % per_row
        x = 12 + col * cell_w
        y = (h - strip_h + 20) + row * 24
        cnt = disk_counts.get(cls_name, 0)
        is_active = idx == active_idx
        if cnt >= target_per_class:
            color = (110, 235, 130)
        elif cnt > 0:
            color = (70, 195, 255)
        else:
            color = (100, 110, 245)

        if is_active:
            cv2.rectangle(vis, (x - 4, y - 16), (x + cell_w - 8, y + 6), (60, 75, 110), 1)
            prefix = ">"
        else:
            prefix = " "
        cv2.putText(
            vis,
            f"{prefix}{cls_name}:{cnt}",
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            2 if is_active else 1,
        )


def main() -> None:
    default_auto_weights = PROJECT_ROOT / "runs" / "train" / "v8n_640_domain_aug" / "weights" / "best.pt"
    parser = argparse.ArgumentParser(description="Collect labeled webcam images for Naruto hand-sign fine-tuning.")
    parser.add_argument("--cls", type=str, default=None, help="Starting class name (default: fewest saved)")
    parser.add_argument("--target-per-class", type=int, default=35, help="Target sample count per class (default: 35)")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET_DIR), help="Base dataset for class names")
    parser.add_argument("--out-dir", type=str, default=str(PROJECT_ROOT / "custom_data"), help="Output directory")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    parser.add_argument("--box-scale", type=float, default=0.38, help="Manual guide box size ratio (0.15-0.85)")
    parser.add_argument("--burst-interval", type=float, default=0.35, help="Seconds between burst captures")
    parser.add_argument(
        "--auto-box-weights",
        type=str,
        default=str(default_auto_weights) if default_auto_weights.exists() else None,
        help="Detector weights for class-agnostic tight hand Auto-Box tracking",
    )
    parser.add_argument("--auto-box-conf", type=float, default=0.25, help="Confidence threshold for Auto-Box (default: 0.25)")
    parser.add_argument("--manual-only", action="store_true", help="Disable Auto-Box and start in Manual-Box mode")
    args = parser.parse_args()

    resolved_yaml = resolve_data_yaml(args.dataset)
    names = load_class_names(resolved_yaml)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (PROJECT_ROOT / out_dir).resolve()
    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    disk_counts = _scan_existing_counts(labels_dir, names)
    if args.cls is not None:
        if args.cls not in names:
            raise ValueError(f"Unknown class '{args.cls}'. Valid classes: {names}")
        cls_idx = names.index(args.cls)
    else:
        cls_idx = min(range(len(names)), key=lambda i: (disk_counts.get(names[i], 0), i))

    auto_model = None
    auto_device = "cpu"
    auto_mode = False
    if not args.manual_only and args.auto_box_weights:
        wp = Path(args.auto_box_weights)
        if not wp.is_absolute():
            wp = (PROJECT_ROOT / wp).resolve()
        if wp.exists():
            import torch
            from ultralytics import YOLO

            auto_device = "0" if torch.cuda.is_available() else "cpu"
            auto_model = YOLO(str(wp))
            auto_mode = True
            print(f"Auto-Box tracker : {wp.name} (conf>={args.auto_box_conf}, device={auto_device})")
        else:
            print(f"Auto-Box weights not found ({wp}); using Manual-Box mode.")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam index {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    xc, yc = 0.50, 0.52
    box_scale = max(0.15, min(0.85, args.box_scale))
    burst_on = False
    last_burst_t = 0.0
    flash_until = 0.0
    saved_history: List[Tuple[Path, Path, str]] = []
    session_counts: Counter[str] = Counter()

    print(f"Collector output : {out_dir}")
    print(f"Existing counts  : {disk_counts}")
    print(f"Starting class   : [{cls_idx}] {names[cls_idx]} (saved={disk_counts[names[cls_idx]]}/{args.target_per_class})")
    print("Controls:")
    print("  [SPACE] capture 1 frame | [b] toggle burst | [t] toggle AUTO/MANUAL box | [z] undo last")
    print("  [n/p] next/prev class   | [c] reset box to center")
    print("  [w/a/s/d] move box      | [+/-] resize box | [q/ESC] quit")

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok:
                break

            h, w = raw_frame.shape[:2]
            has_valid_box = True
            save_xc, save_yc, save_bw, save_bh = _clamp_box(xc, yc, box_scale, w, h)

            if auto_mode and auto_model is not None:
                det_res = auto_model.predict(
                    source=raw_frame,
                    imgsz=640,
                    conf=args.auto_box_conf,
                    device=auto_device,
                    verbose=False,
                )[0]
                if det_res.boxes is not None and len(det_res.boxes) > 0:
                    best_i = int(det_res.boxes.conf.argmax())
                    bx1, by1, bx2, by2 = det_res.boxes.xyxy[best_i].cpu().numpy().tolist()
                    bx1 = max(0.0, min(float(w - 1), bx1))
                    by1 = max(0.0, min(float(h - 1), by1))
                    bx2 = max(bx1 + 4.0, min(float(w), bx2))
                    by2 = max(by1 + 4.0, min(float(h), by2))
                    save_xc = ((bx1 + bx2) / 2.0) / float(w)
                    save_yc = ((by1 + by2) / 2.0) / float(h)
                    save_bw = (bx2 - bx1) / float(w)
                    save_bh = (by2 - by1) / float(h)
                    has_valid_box = True
                else:
                    has_valid_box = False

            x1 = int((save_xc - save_bw / 2.0) * w)
            y1 = int((save_yc - save_bh / 2.0) * h)
            x2 = int((save_xc + save_bw / 2.0) * w)
            y2 = int((save_yc + save_bh / 2.0) * h)

            now = time.perf_counter()
            if burst_on and has_valid_box and (now - last_burst_t >= args.burst_interval):
                img_p, lbl_p = _save_sample(
                    raw_frame, images_dir, labels_dir, cls_idx, names[cls_idx], save_xc, save_yc, save_bw, save_bh
                )
                saved_history.append((img_p, lbl_p, names[cls_idx]))
                session_counts[names[cls_idx]] += 1
                disk_counts[names[cls_idx]] = disk_counts.get(names[cls_idx], 0) + 1
                last_burst_t = now
                flash_until = now + 0.12

            vis = raw_frame.copy()
            if auto_mode:
                if has_valid_box:
                    box_color = (0, 255, 255) if now < flash_until else (255, 220, 40)
                    cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 3)
                    cv2.putText(vis, f"AUTO-BOX -> {names[cls_idx]}", (x1, max(105, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)
                else:
                    cv2.putText(vis, "AUTO-BOX: No hand detected (skip burst) | press [t] for MANUAL", (16, 118), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (90, 100, 255), 2)
            else:
                box_color = (0, 255, 255) if now < flash_until else (0, 230, 118)
                cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 3)
                cv2.putText(vis, f"MANUAL-BOX -> {names[cls_idx]}", (x1, max(105, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

            cv2.rectangle(vis, (0, 0), (w, 86), (20, 24, 34), -1)
            burst_txt = "ON" if burst_on else "OFF"
            mode_txt = "AUTO" if auto_mode else "MANUAL"
            cur_name = names[cls_idx]
            cv2.putText(
                vis,
                f"Class [{cls_idx}]: {cur_name} ({disk_counts.get(cur_name, 0)}/{args.target_per_class}) | Mode(t): {mode_txt} | Burst(b): {burst_txt}",
                (14, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.66,
                (100, 240, 160) if burst_on else (240, 240, 240),
                2,
            )
            cv2.putText(
                vis,
                "[SPACE] save | [b] burst | [t] auto/manual | [n/p] class | [wasd/+/-] manual box | [z] undo | [q] quit",
                (14, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (190, 200, 220),
                1,
            )
            _draw_progress_strip(vis, names, disk_counts, cls_idx, args.target_per_class)

            cv2.imshow("Naruto Hand-Sign Data Collector", vis)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == 32:  # SPACE
                if not has_valid_box:
                    print("Skipped SPACE: no hand box detected in AUTO-BOX mode (press 't' for MANUAL).")
                else:
                    img_p, lbl_p = _save_sample(
                        raw_frame, images_dir, labels_dir, cls_idx, names[cls_idx], save_xc, save_yc, save_bw, save_bh
                    )
                    saved_history.append((img_p, lbl_p, names[cls_idx]))
                    session_counts[names[cls_idx]] += 1
                    disk_counts[names[cls_idx]] = disk_counts.get(names[cls_idx], 0) + 1
                    flash_until = time.perf_counter() + 0.15
                    print(f"Saved [{names[cls_idx]}] total={disk_counts[names[cls_idx]]}: {img_p.name}")
            elif key == ord("t"):
                if auto_model is None and not auto_mode:
                    print("Auto-Box model not loaded; staying in MANUAL mode.")
                else:
                    auto_mode = not auto_mode
                    print(f"Box mode switched to: {'AUTO-BOX' if auto_mode else 'MANUAL-BOX'}")
            elif key == ord("b"):
                burst_on = not burst_on
                last_burst_t = 0.0
                print(f"Burst capture: {'ON' if burst_on else 'OFF'}")
            elif key == ord("n"):
                cls_idx = (cls_idx + 1) % len(names)
            elif key == ord("p"):
                cls_idx = (cls_idx - 1) % len(names)
            elif key == ord("c"):
                xc, yc = 0.50, 0.55
            elif key == ord("w"):
                yc -= 0.02
            elif key == ord("s"):
                yc += 0.02
            elif key == ord("a"):
                xc -= 0.02
            elif key == ord("d"):
                xc += 0.02
            elif key in (ord("="), ord("+")):
                box_scale = min(0.85, box_scale + 0.03)
            elif key == ord("-"):
                box_scale = max(0.15, box_scale - 0.03)
            elif key == ord("z"):
                if saved_history:
                    img_p, lbl_p, c_name = saved_history.pop()
                    img_p.unlink(missing_ok=True)
                    lbl_p.unlink(missing_ok=True)
                    session_counts[c_name] = max(0, session_counts[c_name] - 1)
                    disk_counts[c_name] = max(0, disk_counts.get(c_name, 0) - 1)
                    print(f"Undid last sample: {img_p.name}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nCollection summary:")
    for c_name, cnt in sorted(session_counts.items()):
        if cnt > 0:
            print(f"  {c_name}: {cnt}")
    print(f"Total saved this session: {sum(session_counts.values())} -> {out_dir}")


if __name__ == "__main__":
    main()
