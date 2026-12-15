"""Live single-camera webcam tester implementing 5-frame confirmation and frame capture."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Optional, Tuple

import cv2
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class PlayerTracker:
    """Track consecutive confident frames for a single camera/player (FR-07)."""

    player_label: str
    confirm_frames: int
    current_cls: Optional[str] = None
    streak: int = 0
    last_conf: float = 0.0
    confirmed_cls: Optional[str] = None
    confirmed_conf: float = 0.0

    def update(self, pred_cls: Optional[str], pred_conf: float) -> bool:
        """Update streak with current frame's top detection. Returns True if newly confirmed."""
        if pred_cls is None:
            self.current_cls = None
            self.streak = 0
            self.last_conf = 0.0
            return False

        if pred_cls == self.current_cls:
            self.streak += 1
        else:
            self.current_cls = pred_cls
            self.streak = 1
        self.last_conf = pred_conf

        if self.streak >= self.confirm_frames:
            newly_confirmed = (self.confirmed_cls != pred_cls)
            self.confirmed_cls = pred_cls
            self.confirmed_conf = pred_conf
            return newly_confirmed
        return False

    def reset(self) -> None:
        self.current_cls = None
        self.streak = 0
        self.last_conf = 0.0
        self.confirmed_cls = None
        self.confirmed_conf = 0.0


def _resolve_device(requested: Optional[str], is_onnx: bool) -> str:
    if is_onnx:
        providers = ort.get_available_providers()
        if requested and requested.lower() != "cpu" and "CUDAExecutionProvider" in providers:
            return requested
        if requested is None and "CUDAExecutionProvider" in providers:
            return "0"
        return "cpu"
    if requested is not None:
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def _infer_onnx_imgsz(weights_path: Path) -> Optional[int]:
    try:
        m = onnx.load(str(weights_path))
        dims = m.graph.input[0].type.tensor_type.shape.dim
        if len(dims) >= 3 and dims[2].dim_value > 0:
            return int(dims[2].dim_value)
    except Exception:
        pass
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Live single-camera webcam debugger for Naruto hand-sign model.")
    parser.add_argument("--weights", type=str, required=True, help="Path to .pt or .onnx model")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    parser.add_argument("--imgsz", type=int, default=640, help="Model inference image size")
    parser.add_argument("--conf", type=float, default=0.6, help="Confidence threshold (FR-07 default: 0.6)")
    parser.add_argument("--confirm-frames", type=int, default=5, help="Consecutive frames to confirm (FR-07: 5)")
    parser.add_argument("--device", type=str, default=None, help="Device ('0', 'cpu', etc.)")
    parser.add_argument("--save-dir", type=str, default=str(PROJECT_ROOT / "captures"), help="Directory for 's' captures")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = (PROJECT_ROOT / weights_path).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    is_onnx = weights_path.suffix.lower() == ".onnx"
    device = _resolve_device(args.device, is_onnx=is_onnx)
    imgsz = args.imgsz
    if is_onnx:
        onnx_imgsz = _infer_onnx_imgsz(weights_path)
        if onnx_imgsz is not None:
            imgsz = onnx_imgsz
        model = YOLO(str(weights_path), task="detect")
    else:
        model = YOLO(str(weights_path))

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam index {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    save_dir = Path(args.save_dir)
    if not save_dir.is_absolute():
        save_dir = (PROJECT_ROOT / save_dir).resolve()

    tracker = PlayerTracker("PLAYER", confirm_frames=args.confirm_frames)

    print(f"Loaded {weights_path.name} (camera={args.camera}, imgsz={imgsz}, device={device}, conf>={args.conf}, streak={args.confirm_frames})")
    print("Controls: [s] save raw+annotated frame | [r] reset confirmed state | [q/ESC] quit")

    prev_t = time.perf_counter()
    fps_smooth = 0.0

    try:
        while True:
            ok, raw_frame = cap.read()
            if not ok:
                break

            frame = raw_frame.copy()
            h, w = frame.shape[:2]

            results = model.predict(
                source=raw_frame,
                imgsz=imgsz,
                conf=args.conf,
                device=device,
                verbose=False,
            )

            best_det: Tuple[Optional[str], float] = (None, 0.0)
            res0 = results[0]
            names = res0.names

            if res0.boxes is not None and len(res0.boxes) > 0:
                xyxy = res0.boxes.xyxy.cpu().numpy()
                confs = res0.boxes.conf.cpu().numpy()
                clss = res0.boxes.cls.cpu().numpy().astype(int)

                for box, c_val, cls_id in zip(xyxy, confs, clss):
                    x1, y1, x2, y2 = (int(v) for v in box)
                    cls_name = str(names.get(int(cls_id), cls_id)) if isinstance(names, dict) else str(names[int(cls_id)])

                    if float(c_val) > best_det[1]:
                        best_det = (cls_name, float(c_val))

                    color = (0, 230, 118)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        frame,
                        f"{cls_name} {c_val:.2f}",
                        (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        color,
                        2,
                    )

            if tracker.update(*best_det):
                print(f"[CONFIRMED] {tracker.confirmed_cls} (conf={tracker.confirmed_conf:.2f})")

            now_t = time.perf_counter()
            inst_fps = 1.0 / max(1e-6, now_t - prev_t)
            prev_t = now_t
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.9 * fps_smooth + 0.1 * inst_fps)

            # HUD overlay
            cv2.rectangle(frame, (0, 0), (w, 95), (20, 24, 34), -1)
            cv2.putText(
                frame,
                f"FPS: {fps_smooth:.1f} | cam={args.camera} imgsz={imgsz} conf>={args.conf}",
                (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (230, 230, 230),
                2,
            )

            live_txt = (
                f"Live: {tracker.current_cls or '-'} ({tracker.streak}/{args.confirm_frames}) | "
                f"Confirmed: {tracker.confirmed_cls or '-'}"
            )
            cv2.putText(frame, live_txt, (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 235, 140), 2)

            bar_w = min(360, max(120, w - 30))
            fill_w = int(bar_w * min(1.0, tracker.streak / max(1, args.confirm_frames)))
            cv2.rectangle(frame, (15, 68), (15 + bar_w, 82), (70, 75, 90), -1)
            cv2.rectangle(frame, (15, 68), (15 + fill_w, 82), (0, 230, 118), -1)

            cv2.imshow("Naruto Hand-Sign Webcam Debugger", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                tracker.reset()
                print("Reset confirmed state.")
            if key == ord("s"):
                save_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                raw_path = save_dir / f"raw_{stamp}.jpg"
                ann_path = save_dir / f"ann_{stamp}.jpg"
                cv2.imwrite(str(raw_path), raw_frame)
                cv2.imwrite(str(ann_path), frame)
                print(f"Saved capture: {raw_path.name}, {ann_path.name}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
