"""Fast D3-G -> TOPST AI-G 2nd-stage NPU verifier using /dev/shm + SSH ControlMaster.

Eliminates the ~3.3s scp + ssh + scp overhead by:
1. Reusing an SSH ControlMaster socket on POSIX/Linux hosts (D3-G).
2. Streaming PNG bytes over SSH stdin straight into AI-G RAM (/dev/shm/aig_in.png).
3. Skipping result PNG retrieval and parsing tcnnapp stdout directly.
4. Correcting Enlight's +1 class offset (yolo_detector.c: cls = r1->cls[i] + 1).
"""

from __future__ import annotations

import argparse
import io
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

CLASSES: List[str] = [
    "bird",
    "boar",
    "dog",
    "dragon",
    "hare",
    "horse",
    "monkey",
    "ox",
    "ram",
    "rat",
    "snake",
    "tiger",
]

_OBJ_PATTERN = re.compile(
    r"x1\s+y1\s+x2\s+y2\s*=\s*"
    r"([-+]?\d+(?:\.\d+)?)\s+"
    r"([-+]?\d+(?:\.\d+)?)\s+"
    r"([-+]?\d+(?:\.\d+)?)\s+"
    r"([-+]?\d+(?:\.\d+)?)\s+"
    r"class:\s*(\d+)\s+"
    r"score:\s*([-+]?\d+(?:\.\d+)?)"
)

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def parse_tcnnapp_output(log_text: str, conf_min: float = 0.0) -> List[Dict[str, Any]]:
    """Parse tcnnapp detection lines and fix Enlight 1-based class indexing."""
    detections: List[Dict[str, Any]] = []
    for m in _OBJ_PATTERN.finditer(log_text):
        x1, y1, x2, y2 = (float(m.group(i)) for i in range(1, 5))
        raw_cls = int(m.group(5))
        raw_score = float(m.group(6))
        conf = raw_score / 100.0 if raw_score > 1.0 else raw_score
        if conf < conf_min:
            continue
        cls_idx = raw_cls - 1  # yolo_detector.c outputs r1->cls[i] + 1
        if 0 <= cls_idx < len(CLASSES):
            cls_name = CLASSES[cls_idx]
        else:
            cls_name = f"unknown_{raw_cls}"
        detections.append(
            {
                "class_name": cls_name,
                "class_id": cls_idx,
                "raw_class_id": raw_cls,
                "conf": round(conf, 4),
                "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            }
        )
    detections.sort(key=lambda d: d["conf"], reverse=True)
    return detections


def encode_png_bytes(
    image_source: Union[str, Path, bytes, np.ndarray],
    size: Tuple[int, int] = (640, 640),
) -> bytes:
    """Letterbox image to target size and swap BGR->RGB for Enlight tcnnapp (-i file)."""
    img: Optional[np.ndarray] = None
    if isinstance(image_source, (str, Path)):
        path = Path(image_source)
        arr = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Failed to decode image file: {path}")
    elif isinstance(image_source, (bytes, bytearray)):
        arr = np.frombuffer(bytes(image_source), dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode raw image bytes")
    elif isinstance(image_source, np.ndarray):
        img = image_source
    else:
        raise TypeError(f"Unsupported image_source type: {type(image_source)}")

    tw, th = size
    h, w = img.shape[:2]
    scale = min(tw / float(w), th / float(h))
    nw, nh = int(round(w * scale)), int(round(h * scale))
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    pad_x, pad_y = (tw - nw) // 2, (th - nh) // 2
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

    # tcnnapp reads PNG via OpenCV (BGR) and passes raw channels to Enlight (trained RGB).
    swapped = np.ascontiguousarray(canvas[:, :, ::-1])
    ok, buf = cv2.imencode(".png", swapped, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if ok:
        return buf.tobytes()

    # Pillow fallback if OpenCV PNG codec is unavailable (canvas is BGR -> saves channel-swapped).
    from PIL import Image

    bio = io.BytesIO()
    Image.fromarray(canvas).save(bio, format="PNG")
    return bio.getvalue()


class AIGVerifier:
    """Persistent SSH/RAM-disk client for fast Stage 2 TOPST AI-G verification."""

    def __init__(
        self,
        host: str = "10.10.16.135",
        user: str = "root",
        model_dir: str = "/home/root/naruto_12cls_quantized/",
        imgsz: int = 640,
        exit_delay: float = 0.35,
        timeout: float = 10.0,
        use_control_master: Optional[bool] = None,
    ) -> None:
        self.host = host
        self.user = user
        self.model_dir = model_dir if model_dir.endswith("/") else model_dir + "/"
        self.imgsz = int(imgsz)
        self.exit_delay = float(exit_delay)
        self.timeout = float(timeout)
        self.use_control_master = (os.name != "nt") if use_control_master is None else bool(use_control_master)
        self.control_path = f"/tmp/aig_ssh_{self.host.replace('.', '_')}.sock"

    def _base_ssh_cmd(self) -> List[str]:
        cmd = [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=4",
            "-o", "StrictHostKeyChecking=no",
        ]
        if self.use_control_master:
            cmd.extend([
                "-o", "ControlMaster=auto",
                "-o", f"ControlPath={self.control_path}",
                "-o", "ControlPersist=120s",
            ])
        cmd.append(f"{self.user}@{self.host}")
        return cmd

    def start_master(self) -> bool:
        """Warm up a background SSH ControlMaster connection (POSIX/Linux D3-G)."""
        if not self.use_control_master:
            return False
        res = subprocess.run(
            [*self._base_ssh_cmd(), "true"],
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        return res.returncode == 0

    def close(self) -> None:
        """Close the cached SSH ControlMaster connection if active."""
        if not self.use_control_master:
            return
        subprocess.run(
            ["ssh", "-O", "exit", "-o", f"ControlPath={self.control_path}", f"{self.user}@{self.host}"],
            capture_output=True,
            text=True,
            timeout=5.0,
        )

    def verify(
        self,
        image_source: Union[str, Path, bytes, np.ndarray],
        conf_min: float = 0.45,
    ) -> Dict[str, Any]:
        """Run a single fast AI-G NPU verification call and return parsed detections."""
        t0 = time.perf_counter()
        try:
            png_bytes = encode_png_bytes(image_source, size=(self.imgsz, self.imgsz))
        except Exception as exc:
            return {
                "ok": False,
                "top_class": None,
                "top_conf": 0.0,
                "detections": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": f"encode_error: {exc}",
            }

        delay_us = max(50_000, int(round(self.exit_delay * 1_000_000)))
        q_model = shlex.quote(self.model_dir)
        remote_cmd = (
            "cat > /dev/shm/aig_in.png && "
            f"(usleep {delay_us} 2>/dev/null || sleep 1; echo x) | "
            f"tcnnapp -n {q_model} -i file -p /dev/shm/aig_in.png "
            f"-w {self.imgsz} -h {self.imgsz} -o file -P /dev/shm/aig_out.png -g off -u off 2>&1"
        )

        try:
            proc = subprocess.run(
                [*self._base_ssh_cmd(), remote_cmd],
                input=png_bytes,
                capture_output=True,
                timeout=self.timeout,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            out_text = (proc.stdout or b"").decode("utf-8", errors="replace")
            if proc.returncode != 0 and not out_text.strip():
                err_text = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
                return {
                    "ok": False,
                    "top_class": None,
                    "top_conf": 0.0,
                    "detections": [],
                    "elapsed_ms": elapsed_ms,
                    "error": err_text or f"ssh exited {proc.returncode}",
                }

            detections = parse_tcnnapp_output(out_text, conf_min=conf_min)
            top = detections[0] if detections else None
            return {
                "ok": True,
                "top_class": top["class_name"] if top else None,
                "top_conf": top["conf"] if top else 0.0,
                "detections": detections,
                "elapsed_ms": elapsed_ms,
                "error": None if proc.returncode == 0 else f"exit={proc.returncode}",
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "top_class": None,
                "top_conf": 0.0,
                "detections": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": f"timeout after {self.timeout}s",
            }
        except Exception as exc:
            return {
                "ok": False,
                "top_class": None,
                "top_conf": 0.0,
                "detections": [],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "error": str(exc),
            }

    def cross_validate(
        self,
        stage1_class: str,
        stage1_conf: float,
        image_source: Union[str, Path, bytes, np.ndarray],
        conf_min: float = 0.45,
    ) -> Dict[str, Any]:
        """Compare Stage 1 (RPi 5) class against Stage 2 (AI-G NPU) verification."""
        res = self.verify(image_source, conf_min=conf_min)
        stage2_class = res["top_class"]
        agreed = bool(res["ok"] and stage2_class is not None and stage2_class == stage1_class)
        return {
            "confirmed": agreed,
            "agreed": agreed,
            "final_class": stage2_class if agreed else None,
            "stage1_class": stage1_class,
            "stage1_conf": round(float(stage1_conf), 4),
            "stage2_class": stage2_class,
            "stage2_conf": res["top_conf"],
            "detections": res["detections"],
            "elapsed_ms": res["elapsed_ms"],
            "error": res["error"],
        }


def _run_self_test() -> None:
    sample_bird = "1 object is detected\nx1 y1 x2 y2 = 222.6464 155.9405 447.9003 510.2376 class:    1 score:  82.3134\n"
    sample_hare = "1 object is detected\nx1 y1 x2 y2 = 221.7859 141.7203 504.4052 424.4450 class:    5 score:  50.0000\n"
    sample_tiger = "1 object is detected\nx1 y1 x2 y2 = 257.9274 102.1372 398.2385 382.4716 class:   12 score:  61.0458\n"

    bird_det = parse_tcnnapp_output(sample_bird, conf_min=0.45)
    hare_det = parse_tcnnapp_output(sample_hare, conf_min=0.45)
    tiger_det = parse_tcnnapp_output(sample_tiger, conf_min=0.45)

    assert bird_det[0]["class_name"] == "bird" and bird_det[0]["class_id"] == 0
    assert abs(bird_det[0]["conf"] - 0.8231) < 1e-3
    assert hare_det[0]["class_name"] == "hare" and hare_det[0]["class_id"] == 4
    assert abs(hare_det[0]["conf"] - 0.5) < 1e-3
    assert tiger_det[0]["class_name"] == "tiger" and tiger_det[0]["class_id"] == 11
    assert abs(tiger_det[0]["conf"] - 0.6105) < 1e-3

    print("[self-test] PASS: bird(1->0:bird), hare(5->4:hare), tiger(12->11:tiger) parsed accurately.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="D3-G -> TOPST AI-G 2nd-stage verifier")
    parser.add_argument("--self-test", action="store_true", help="Run offline parser unit tests")
    parser.add_argument("--host", default="10.10.16.135")
    parser.add_argument("--user", default="root")
    parser.add_argument("--model-dir", default="/home/root/naruto_12cls_quantized/")
    parser.add_argument("--image", type=str, default=None, help="Image path to verify on AI-G")
    parser.add_argument("--stage1-class", type=str, default=None, help="Optional Stage 1 prediction for cross-validation")
    parser.add_argument("--stage1-conf", type=float, default=0.90)
    parser.add_argument("--conf-min", type=float, default=0.45)
    parser.add_argument("--exit-delay", type=float, default=0.35)
    parser.add_argument("--repeat", type=int, default=1, help="Number of calls for latency benchmark")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.self_test:
        _run_self_test()
        if not args.image:
            return

    if not args.image:
        raise SystemExit("Pass --image <path> or --self-test")

    verifier = AIGVerifier(
        host=args.host,
        user=args.user,
        model_dir=args.model_dir,
        exit_delay=args.exit_delay,
    )
    if verifier.use_control_master:
        verifier.start_master()

    try:
        latencies: List[float] = []
        last_res: Dict[str, Any] = {}
        for idx in range(max(1, args.repeat)):
            if args.stage1_class:
                res = verifier.cross_validate(args.stage1_class, args.stage1_conf, args.image, conf_min=args.conf_min)
            else:
                res = verifier.verify(args.image, conf_min=args.conf_min)
            last_res = res
            latencies.append(res["elapsed_ms"])
            print(f"[{idx + 1}/{args.repeat}] {res}")
        if len(latencies) > 1:
            print(
                f"Latency summary ({len(latencies)} runs): "
                f"avg={sum(latencies)/len(latencies):.1f} ms | "
                f"min={min(latencies):.1f} ms | max={max(latencies):.1f} ms"
            )
        if not last_res.get("ok", last_res.get("confirmed", False)):
            raise SystemExit(1)
    finally:
        verifier.close()


if __name__ == "__main__":
    main()
