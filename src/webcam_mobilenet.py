"""Live ROI webcam tester for MobileNetV3-Small ONNX/PT classifier (PC & RPi 5 compatible)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class SignTracker:
    confirm_frames: int
    current_cls: Optional[str] = None
    streak: int = 0
    confirmed_cls: Optional[str] = None
    confirmed_conf: float = 0.0

    def update(self, pred_cls: Optional[str], pred_conf: float) -> bool:
        if pred_cls is None:
            self.current_cls = None
            self.streak = 0
            return False
        if pred_cls == self.current_cls:
            self.streak += 1
        else:
            self.current_cls = pred_cls
            self.streak = 1
        if self.streak >= self.confirm_frames:
            newly = self.confirmed_cls != pred_cls
            self.confirmed_cls = pred_cls
            self.confirmed_conf = pred_conf
            return newly
        return False

    def reset(self) -> None:
        self.current_cls = None
        self.streak = 0
        self.confirmed_cls = None
        self.confirmed_conf = 0.0


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits)
    e = np.exp(z)
    return e / np.sum(e)


def _preprocess_roi(roi_bgr: np.ndarray, imgsz: int = 224) -> np.ndarray:
    rgb = cv2.cvtColor(cv2.resize(roi_bgr, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


def _load_classes(weights_path: Path, classes_arg: Optional[str]) -> List[str]:
    if classes_arg:
        p = Path(classes_arg)
        if not p.is_absolute():
            p = (PROJECT_ROOT / p).resolve()
        return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    sibling = weights_path.parent / "classes.txt"
    if sibling.exists():
        return [ln.strip() for ln in sibling.read_text(encoding="utf-8").splitlines() if ln.strip()]
    raise FileNotFoundError("Could not locate classes.txt; pass --classes explicitly.")


def main() -> None:
    default_onnx = PROJECT_ROOT / "exports" / "mobilenet_v3_small" / "mobilenet_v3_small_224.onnx"
    parser = argparse.ArgumentParser(description="Live ROI webcam test for MobileNetV3-Small classifier.")
    parser.add_argument("--weights", type=str, default=str(default_onnx), help="Path to .onnx (or .pt) checkpoint")
    parser.add_argument("--classes", type=str, default=None, help="Path to classes.txt (auto-detected if sibling)")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--box-scale", type=float, default=0.42, help="Square ROI guide size ratio (0.2-0.85)")
    parser.add_argument("--conf", type=float, default=0.70, help="Confidence threshold (default: 0.70)")
    parser.add_argument("--confirm-frames", type=int, default=5, help="Consecutive frames to confirm (FR-07: 5)")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_absolute():
        weights_path = (PROJECT_ROOT / weights_path).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    is_onnx = weights_path.suffix.lower() == ".onnx"
    if is_onnx:
        names = _load_classes(weights_path, args.classes)
        sess = ort.InferenceSession(str(weights_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        imgsz = 224
    else:
        import torch
        from torchvision.models import mobilenet_v3_small
        import torch.nn as nn

        ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        names = list(ckpt["classes"])
        imgsz = int(ckpt.get("imgsz", 224))
        pt_model = mobilenet_v3_small(weights=None)
        pt_model.classifier[-1] = nn.Linear(pt_model.classifier[-1].in_features, len(names))
        pt_model.load_state_dict(ckpt["state_dict"])
        pt_model.eval()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam index {args.camera}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    xc, yc = 0.50, 0.52
    box_scale = max(0.20, min(0.85, args.box_scale))
    tracker = SignTracker(confirm_frames=args.confirm_frames)

    print(f"Loaded {weights_path.name} ({'ONNX CPU' if is_onnx else 'PyTorch CPU'}), classes={len(names)}")
    print("Controls: [wasd] move ROI | [+/-] resize ROI | [c] center | [r] reset | [q/ESC] quit")

    prev_t = time.perf_counter()
    fps_smooth = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            side = max(48, int(round(min(w, h) * box_scale)))
            cx = max(side // 2, min(w - side // 2, int(round(xc * w))))
            cy = max(side // 2, min(h - side // 2, int(round(yc * h))))
            x1, y1 = cx - side // 2, cy - side // 2
            x2, y2 = x1 + side, y1 + side

            roi = frame[y1:y2, x1:x2]
            t_inf0 = time.perf_counter()
            inp = _preprocess_roi(roi, imgsz=imgsz)
            if is_onnx:
                logits = sess.run(None, {in_name: inp})[0][0]
            else:
                import torch
                with torch.no_grad():
                    logits = pt_model(torch.from_numpy(inp)).numpy()[0]
            inf_ms = (time.perf_counter() - t_inf0) * 1000.0

            probs = _softmax(logits)
            top_i = int(np.argmax(probs))
            top_name = names[top_i]
            top_conf = float(probs[top_i])

            active_cls = top_name if (top_name != "none" and top_conf >= args.conf) else None
            if tracker.update(active_cls, top_conf):
                print(f"[CONFIRMED] {tracker.confirmed_cls} (conf={tracker.confirmed_conf:.2f})")

            now_t = time.perf_counter()
            inst_fps = 1.0 / max(1e-6, now_t - prev_t)
            prev_t = now_t
            fps_smooth = inst_fps if fps_smooth == 0.0 else (0.9 * fps_smooth + 0.1 * inst_fps)

            box_col = (0, 230, 118) if active_cls else (140, 140, 160)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_col, 3)

            cv2.rectangle(frame, (0, 0), (w, 92), (20, 24, 34), -1)
            cv2.putText(
                frame,
                f"MobileNetV3-Small ({'ONNX' if is_onnx else 'PT'}) | Loop FPS: {fps_smooth:.1f} | Inf: {inf_ms:.1f} ms",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (230, 230, 230),
                2,
            )
            cv2.putText(
                frame,
                f"ROI Pred: {top_name} ({top_conf:.2f}) | Streak: {tracker.streak}/{args.confirm_frames} | Confirmed: {tracker.confirmed_cls or '-'}",
                (14, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (100, 240, 140) if active_cls else (180, 190, 210),
                2,
            )

            bar_w = 240
            fill_w = int(bar_w * min(1.0, tracker.streak / max(1, args.confirm_frames)))
            cv2.rectangle(frame, (14, 70), (14 + bar_w, 82), (70, 75, 90), -1)
            cv2.rectangle(frame, (14, 70), (14 + fill_w, 82), (0, 230, 118), -1)

            cv2.imshow("MobileNetV3-Small ROI Hand-Sign Tester", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("r"):
                tracker.reset()
            elif key == ord("c"):
                xc, yc = 0.50, 0.52
            elif key == ord("w"):
                yc = max(0.1, yc - 0.02)
            elif key == ord("s"):
                yc = min(0.9, yc + 0.02)
            elif key == ord("a"):
                xc = max(0.1, xc - 0.02)
            elif key == ord("d"):
                xc = min(0.9, xc + 0.02)
            elif key in (ord("="), ord("+")):
                box_scale = min(0.85, box_scale + 0.03)
            elif key == ord("-"):
                box_scale = max(0.20, box_scale - 0.03)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
