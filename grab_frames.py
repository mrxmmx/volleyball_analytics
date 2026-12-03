"""Save frames from a video: python grab_frames.py VIDEO START END STEP"""
import sys
from pathlib import Path

import cv2

video, start, end, step = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
out_dir = Path("output/grab")
out_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(video)
for idx in range(start, end + 1, step):
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    if ok:
        cv2.imwrite(str(out_dir / f"f{idx}.jpg"), cv2.resize(frame, (1280, 720)))
        print("saved", idx)
cap.release()
