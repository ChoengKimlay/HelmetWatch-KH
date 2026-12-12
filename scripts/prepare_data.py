"""Step 1: cut HELMET (or Phnom Penh) tracks into crop sequences.

    python scripts/prepare_data.py --config configs/default.yaml --out data/prepared/helmet

For our own clips, point the data.* settings at the Phnom Penh files, e.g.
    --set data.annotations=data/raw/kh/annotations.csv data.videos=data/raw/kh/clips \
          data.split_file=data/raw/kh/split.csv data.frame_index_base=0 --source kh
"""
import argparse

import _path  # noqa: F401
from helmetwatch.annotations import load_annotations, load_split
from helmetwatch.prepare import prepare_dataset
from helmetwatch.utils import load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", required=True, help="output folder for crops and index.csv")
    ap.add_argument("--source", default="helmet", help="tag stored in index.csv (helmet | kh)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)["data"]

    boxes = load_annotations(cfg["annotations"], cfg.get("columns"))
    print(f"Loaded {len(boxes)} boxes from {boxes.video_id.nunique()} videos")
    sc = cfg.get("split_columns", {})
    split_of = load_split(cfg["split_file"], sc.get("video", "video_id"), sc.get("split", "split"))
    index = prepare_dataset(boxes, cfg["videos"], args.out, split_of,
                            crop_size=cfg["crop_size"], pad=cfg["crop_pad"],
                            min_frames=cfg["min_frames"], frame_index_base=cfg["frame_index_base"],
                            video_pattern=cfg["video_pattern"], source=args.source)
    if index.empty:
        print("No tracks written: check frame_index_base, video_pattern and column names.")
        return
    print(index.groupby("split")[["y_driver", "y_all"]].agg(["count", "mean"]).round(3))


if __name__ == "__main__":
    main()
