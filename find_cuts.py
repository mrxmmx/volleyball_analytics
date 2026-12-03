"""List the frames with the largest change from the previous frame (scene cuts)."""
import sys

import cv2

clip = sys.argv[1] if len(sys.argv) > 1 else "baseline_clip.mp4"
cap = cv2.VideoCapture(clip)

prev, idx, rows = None, 0, []
while True:
    ok, frame = cap.read()
    if not ok:
        break
    small = cv2.resize(frame, (160, 90))
    if prev is not None:
        diff = float(cv2.absdiff(small, prev).mean())
        rows.append((diff, idx))
    prev = small
    idx += 1
cap.release()

rows.sort(reverse=True)
print("frame index | mean pixel change vs previous frame")
for diff, i in rows[:8]:
    print(f"{i:11d} | {diff:6.1f}")
print("median change:", round(sorted(r[0] for r in rows)[len(rows) // 2], 2))