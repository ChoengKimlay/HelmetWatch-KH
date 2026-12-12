"""Turn the filled-in labelling sheet into a HELMET-style annotation CSV.

How to fill labels_todo.csv (one row per track, look at the preview image):
    driver      h = helmet, n = no helmet
    passengers  e.g. "P1:h" or "P1:n P2:h" (blank if none; P0 = child in front)
    skip        y if the track is not a motorcycle or the head is never visible

    python scripts/merge_labels.py --dir data/raw/kh
Writes <dir>/annotations.csv, ready for scripts/prepare_data.py.
"""
import argparse
from pathlib import Path

import pandas as pd

import _path  # noqa: F401
from helmetwatch.labels import make_label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    tracks = pd.read_csv(d / "tracks.csv")
    sheet = pd.read_csv(d / "labels_todo.csv", dtype=str).fillna("")
    labels = {}
    for r in sheet.itertuples():
        if r.skip.strip().lower().startswith("y") or r.driver.strip().lower() not in ("h", "n"):
            continue
        passengers = {}
        for item in r.passengers.split():
            pos, status = item.split(":")
            passengers[pos.strip().upper()] = status.strip().lower() == "h"
        labels[(r.video_id, int(r.track_id))] = make_label(r.driver.strip().lower() == "h", passengers)
    tracks["label"] = [labels.get((v, int(t))) for v, t in zip(tracks.video_id, tracks.track_id)]
    tracks = tracks.dropna(subset=["label"])
    tracks.to_csv(d / "annotations.csv", index=False)
    print(f"{len(labels)} labelled tracks -> {d / 'annotations.csv'}")


if __name__ == "__main__":
    main()
