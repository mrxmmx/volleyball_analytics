"""Run the ball filter over the baseline clip and report what it rejects and why."""
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from demo import BallFilter, scan_static_ball_spots  # noqa: E402
from ml_manager.ml_manager import MLManager  # noqa: E402

CLIP = ROOT / "baseline_clip.mp4"


def main():
    ml = MLManager()
    spots = scan_static_ball_spots(ml, CLIP)
    print("Static spots found:", [(round(x), round(y)) for x, y in spots])

    flt = BallFilter(static_spots=spots)
    cap = cv2.VideoCapture(str(CLIP))
    idx = raw = accepted = 0
    reasons = {"spot": 0, "jump": 0}
    jumps = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        _, ball, _ = ml.detect_all(frame, conf_threshold=0.25, iou_threshold=0.45)
        if not ball:
            continue
        raw += 1
        x, y = ball.bbox.center
        if flt.accept((x, y), idx):
            accepted += 1
        else:
            reasons[flt.last_reason] += 1
            if flt.last_reason == "jump":
                jumps.append((idx, round(x), round(y)))
    cap.release()

    print(f"\nFrames: {idx}")
    print(f"Raw ball detections: {raw}")
    print(f"Accepted: {accepted}")
    print(f"Rejected on a static spot: {reasons['spot']}")
    print(f"Rejected as a jump:        {reasons['jump']}")
    print(f"Jump rejections (frame, x, y): {jumps[:40]}")


if __name__ == "__main__":
    main()