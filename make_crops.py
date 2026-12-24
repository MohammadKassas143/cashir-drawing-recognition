"""Cut the drawer area out of every frame and sort it into open/closed folders for training.

    uv run make_crops.py VIDEO --roi x1,y1,x2,y2 --open 15.3-18.75,40-42

--open lists the seconds the drawer is open; every other frame is labelled closed.
Leave out --roi to drag a box over the drawer on the first frame and print it.
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2

p = argparse.ArgumentParser()
p.add_argument("video")
p.add_argument("--roi", help="drawer area as x1,y1,x2,y2")
p.add_argument("--open", default="", help="open spans in seconds, e.g. 15.3-18.75,40-42")
p.add_argument("--out", default="crops")
a = p.parse_args()

cap = cv2.VideoCapture(a.video)
if not cap.isOpened():
    exit(f"Error: could not open {a.video}")

if not a.roi:
    x, y, w, h = cv2.selectROI("Drag a box over the drawer, then press Enter", cap.read()[1])
    print(f"--roi {x},{y},{x + w},{y + h}")
    exit()

x1, y1, x2, y2 = map(int, a.roi.split(","))
spans = [tuple(map(float, s.split("-"))) for s in a.open.split(",") if s]
fps = cap.get(cv2.CAP_PROP_FPS)
stem = Path(a.video).stem.replace(" ", "_")
counts = Counter()

i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    label = "open" if any(s <= i / fps <= e for s, e in spans) else "closed"
    # ponytail: every 5th frame to val leaks near-duplicates; hold out whole videos once there are several
    split = "val" if i % 5 == 0 else "train"
    folder = Path(a.out, split, label)
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"{stem}_{i:05d}.jpg"), frame[y1:y2, x1:x2])
    counts[f"{split}/{label}"] += 1
    i += 1

print(dict(sorted(counts.items())))
