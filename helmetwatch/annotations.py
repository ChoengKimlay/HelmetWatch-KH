"""Read box annotations and group them into motorcycle tracks.

ASSUMPTION (check after downloading HELMET): annotation.zip holds one or
more CSV files with one row per box and these columns:

    video_id, frame_id, track_id, x, y, w, h, label

(x, y) is the top-left corner in pixels of the 1920x1080 frame. If the real
files use other column names, change ``data.columns`` in the config rather
than this code. Our own Phnom Penh clips are written in the same format by
scripts/merge_labels.py.
"""
from collections import Counter
from pathlib import Path
from typing import Dict, List

import pandas as pd

STANDARD_COLUMNS = ["video_id", "frame_id", "track_id", "x", "y", "w", "h", "label"]


def load_annotations(path: str, columns: Dict[str, str] = None) -> pd.DataFrame:
    """Load one CSV, or every CSV inside a folder, into one table with standard column names.

    ``columns`` maps our standard name -> the name used in the file,
    e.g. {"frame_id": "frame", "label": "class"}.
    """
    columns = columns or {}
    p = Path(path)
    files: List[Path] = sorted(p.rglob("*.csv")) if p.is_dir() else [p]
    if not files:
        raise FileNotFoundError(f"No annotation CSV found under {path}")

    frames = []
    for f in files:
        df = pd.read_csv(f)
        df.columns = [c.strip() for c in df.columns]
        rename = {v: k for k, v in columns.items() if v in df.columns}
        df = df.rename(columns=rename)
        # Some exports keep one CSV per video and leave the video id out of the
        # rows; in that case the file name is used as the video id.
        if "video_id" not in df.columns:
            df["video_id"] = f.stem
        missing = [c for c in STANDARD_COLUMNS if c not in df.columns]
        if missing:
            raise KeyError(
                f"{f.name} is missing columns {missing}. Found {list(df.columns)}. "
                "Set data.columns in the config to map them."
            )
        frames.append(df[STANDARD_COLUMNS])

    out = pd.concat(frames, ignore_index=True)
    out["video_id"] = out["video_id"].astype(str)
    out["frame_id"] = out["frame_id"].astype(int)
    out["track_id"] = out["track_id"].astype(int)
    for c in ("x", "y", "w", "h"):
        out[c] = out[c].astype(float)
    return out


def build_tracks(boxes: pd.DataFrame, min_frames: int = 1) -> pd.DataFrame:
    """Group box rows into one row per (video_id, track_id).

    A track's label is the label carried by most of its frames (annotators
    sometimes change the label when a rider becomes visible later).
    Tracks shorter than ``min_frames`` are dropped.
    """
    rows = []
    for (vid, tid), g in boxes.groupby(["video_id", "track_id"], sort=True):
        g = g.sort_values("frame_id")
        if len(g) < min_frames:
            continue
        label = Counter(g["label"].astype(str)).most_common(1)[0][0]
        rows.append({
            "video_id": vid,
            "track_id": int(tid),
            "n_frames": len(g),
            "first_frame": int(g["frame_id"].iloc[0]),
            "last_frame": int(g["frame_id"].iloc[-1]),
            "label": label,
        })
    return pd.DataFrame(rows)


def load_split(path: str, video_col: str = "video_id", split_col: str = "split") -> Dict[str, str]:
    """Read the official train/val/test split as {video_id: split}.

    ASSUMPTION: data_split.csv has one row per clip with a video id column and
    a split column holding train / val / test (names set in the config).
    """
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    mapping = {"validation": "val", "valid": "val", "training": "train", "testing": "test"}
    return {
        str(v): mapping.get(str(s).strip().lower(), str(s).strip().lower())
        for v, s in zip(df[video_col], df[split_col])
    }
