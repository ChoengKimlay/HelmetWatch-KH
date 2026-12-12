"""For our own Phnom Penh clips: find and track motorcycles, and make a labelling sheet.

NOT TESTED in the smoke test (needs `pip install ultralytics`, which downloads
YOLO weights on first use). Run it on a machine with a GPU if possible.

    python scripts/run_tracker.py --videos data/raw/kh/clips --out data/raw/kh

Writes:
    <out>/tracks.csv           video_id, frame_id, track_id, x, y, w, h, label (empty)
    <out>/previews/*.jpg       3 crops (start, middle, end) per track, for labelling
    <out>/labels_todo.csv      one row per track: fill in driver and passengers
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

COCO_MOTORCYCLE = 3   # class id of "motorcycle" in COCO, used by YOLO models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="yolov8m.pt", help="any Ultralytics detection model")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--min_frames", type=int, default=8)
    args = ap.parse_args()
    from ultralytics import YOLO          # imported here so the rest of the repo works without it

    out = Path(args.out)
    (out / "previews").mkdir(parents=True, exist_ok=True)
    model = YOLO(args.model)
    rows = []
    for video in sorted(Path(args.videos).glob("*.mp4")):
        vid = video.stem
        # persist=True keeps track ids across frames; ByteTrack is built into Ultralytics.
        for f, res in enumerate(model.track(source=str(video), stream=True, persist=True,
                                            classes=[COCO_MOTORCYCLE], conf=args.conf,
                                            tracker="bytetrack.yaml", verbose=False)):
            if res.boxes is None or res.boxes.id is None:
                continue
            for (x0, y0, x1, y1), tid in zip(res.boxes.xyxy.tolist(), res.boxes.id.int().tolist()):
                # A motorcycle box often cuts off the riders' heads, so grow it upwards.
                h = y1 - y0
                y0 = max(0.0, y0 - 0.6 * h)
                rows.append(dict(video_id=vid, frame_id=f, track_id=tid, x=x0, y=y0,
                                 w=x1 - x0, h=y1 - y0, label=""))
        print(f"[tracker] {vid} done")

    tracks = pd.DataFrame(rows)
    counts = tracks.groupby(["video_id", "track_id"]).size()
    keep = counts[counts >= args.min_frames].index
    tracks = tracks.set_index(["video_id", "track_id"]).loc[keep].reset_index()
    tracks.to_csv(out / "tracks.csv", index=False)

    # Preview strip per track so a person can label it quickly.
    todo = []
    for vid, g in tracks.groupby("video_id"):
        cap = cv2.VideoCapture(str(Path(args.videos) / f"{vid}.mp4"))
        frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        for tid, t in g.groupby("track_id"):
            picks = t.iloc[[0, len(t) // 2, len(t) - 1]]
            tiles = []
            for r in picks.itertuples():
                fr = frames[r.frame_id]
                c = fr[int(r.y):int(r.y + r.h), int(r.x):int(r.x + r.w)]
                tiles.append(cv2.resize(c, (160, 200)) if c.size else np.zeros((200, 160, 3), np.uint8))
            name = f"{vid}__{tid}.jpg"
            cv2.imwrite(str(out / "previews" / name), np.hstack(tiles))
            todo.append(dict(video_id=vid, track_id=tid, preview=f"previews/{name}",
                             driver="", passengers="", skip=""))
    pd.DataFrame(todo).to_csv(out / "labels_todo.csv", index=False)
    print(f"{len(todo)} tracks to label in {out / 'labels_todo.csv'}")


if __name__ == "__main__":
    main()
