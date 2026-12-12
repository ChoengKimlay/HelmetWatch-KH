"""Make a tiny fake dataset in the same raw format as HELMET, for the smoke test.

Each fake clip shows coloured "motorcycles" (rectangles) moving across the
frame, each with a "head" on top: a dark grey disc means helmet, a skin-tone
disc means no helmet. In some frames the head is hidden, so a model that
looks at several frames has an advantage, as in real traffic.

This data says nothing about real accuracy; it only checks that the whole
pipeline (prepare -> train -> evaluate -> compare) runs without errors.

    python scripts/make_synthetic.py --out data/raw/synthetic
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/synthetic")
    ap.add_argument("--videos", type=int, default=12)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--tracks", type=int, default=4, help="motorcycles per video")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    (out / "video").mkdir(parents=True, exist_ok=True)
    (out / "annotation").mkdir(parents=True, exist_ok=True)
    W, H = 320, 180
    split_rows = []

    for v in range(args.videos):
        vid = f"syn_{v:03d}"
        writer = cv2.VideoWriter(str(out / "video" / f"{vid}.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
        bikes = []
        for t in range(args.tracks):
            d_helmet = bool(rng.random() < 0.6)
            p1 = None if rng.random() < 0.6 else bool(rng.random() < 0.5)
            label = "D" + ("Helmet" if d_helmet else "NoHelmet")
            if p1 is not None:
                label += "P1" + ("Helmet" if p1 else "NoHelmet")
            bikes.append(dict(tid=t + 1, x=float(rng.uniform(0, W - 40)), y=float(rng.uniform(40, H - 50)),
                              vx=float(rng.uniform(-4, 4)), w=30, h=40, d=d_helmet, p1=p1, label=label,
                              color=tuple(int(c) for c in rng.integers(40, 220, 3))))
        ann = []
        for f in range(args.frames):
            frame = np.full((H, W, 3), 110, np.uint8)
            for b in bikes:
                b["x"] = float(np.clip(b["x"] + b["vx"], 0, W - b["w"]))
                x, y, w, h = int(b["x"]), int(b["y"]), b["w"], b["h"]
                cv2.rectangle(frame, (x, y + 15), (x + w, y + h), b["color"], -1)
                hidden = rng.random() < 0.3                  # occlusion in some frames
                if not hidden:
                    head = (60, 60, 60) if b["d"] else (140, 180, 225)     # BGR
                    cv2.circle(frame, (x + 10, y + 9), 7, head, -1)
                    if b["p1"] is not None:
                        head = (60, 60, 60) if b["p1"] else (140, 180, 225)
                        cv2.circle(frame, (x + 22, y + 10), 6, head, -1)
                ann.append(dict(video_id=vid, frame_id=f + 1, track_id=b["tid"],
                                x=x, y=y, w=w, h=h, label=b["label"]))
            writer.write(frame)
        writer.release()
        pd.DataFrame(ann).to_csv(out / "annotation" / f"{vid}.csv", index=False)
        split = "train" if v < int(0.6 * args.videos) else ("val" if v < int(0.8 * args.videos) else "test")
        split_rows.append({"video_id": vid, "split": split})

    pd.DataFrame(split_rows).to_csv(out / "data_split.csv", index=False)
    print(f"wrote {args.videos} fake clips to {out}")


if __name__ == "__main__":
    main()
