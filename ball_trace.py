"""Trace ball detections around frame 60 and list every rejected detection."""
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from demo import BallFilter  # noqa: E402
from ml_manager.ml_manager import MLManager  # noqa: E402

CLIP = ROOT / "baseline_clip.mp4"
TRACE = range(40, 101, 4)   # frames to print in full


def main():
    ml = MLManager()
    flt = BallFilter()
    cap = cv2.VideoCapture(str(CLIP))
    rejected = []
    idx = 0
    prev = None

    print("frame |   raw (x, y)    | step px | result")
    while True:
        ok, frame = cap.read()
        if not ok or idx >= 400:
            break
        idx += 1
        _, ball, _ = ml.detect_all(frame, conf_threshold=0.25, iou_threshold=0.45)
        if not ball:
            if idx in TRACE:
                print(f"{idx:5d} |      none       |         |")
            prev = None
            continue

        x, y = ball.bbox.center
        step = None if prev is None else ((x - prev[0]) ** 2 + (y - prev[1]) ** 2) ** 0.5
        prev = (x, y)
        accepted = flt.accept((x, y), idx)
        if not accepted:
            rejected.append((idx, round(x), round(y)))
        if idx in TRACE:
            step_txt = "   -  " if step is None else f"{step:6.1f}"
            print(f"{idx:5d} | ({x:6.0f},{y:6.0f}) | {step_txt}  | {'ok' if accepted else 'REJECTED'}")
    cap.release()

    print("\nRejected detections (frame, x, y):")
    print(rejected)


if __name__ == "__main__":
    main()