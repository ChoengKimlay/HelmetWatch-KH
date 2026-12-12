"""Cut every motorcycle track out of its video into a small crop sequence.

Output (one folder per dataset):

    <out_dir>/crops/<video_id>__<track_id>.npz   uint8 array "frames" [N, S, S, 3] (RGB)
    <out_dir>/index.csv                          one row per track with labels and split

Doing this once means training never has to decode 1080p video, so a
free Colab or Kaggle GPU is enough.
"""
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import pandas as pd

from .annotations import build_tracks
from .labels import all_riders_target, driver_target


def square_crop(frame: np.ndarray, x: float, y: float, w: float, h: float,
                size: int, pad: float = 0.15) -> np.ndarray:
    """Crop a box enlarged by ``pad`` on each side, made square, resized to size x size.

    The box is made square around its centre so the aspect ratio of the
    riders is kept; parts outside the frame are filled with black.
    """
    H, W = frame.shape[:2]
    cx, cy = x + w / 2.0, y + h / 2.0
    side = max(w, h) * (1.0 + 2 * pad)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + int(round(side)), y0 + int(round(side))
    # Pad the frame so crops near the border still have the right size.
    px0, py0 = max(0, -x0), max(0, -y0)
    px1, py1 = max(0, x1 - W), max(0, y1 - H)
    crop = frame[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    if px0 or py0 or px1 or py1:
        crop = cv2.copyMakeBorder(crop, py0, py1, px0, px1, cv2.BORDER_CONSTANT, value=0)
    if crop.size == 0:
        return np.zeros((size, size, 3), np.uint8)
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def find_video(video_dir: Path, video_id: str, pattern: str) -> Optional[Path]:
    """Locate the video file for ``video_id`` using the config pattern, e.g. "{video_id}.mp4"."""
    p = video_dir / pattern.format(video_id=video_id)
    if p.exists():
        return p
    hits = list(video_dir.rglob(pattern.format(video_id=video_id)))
    return hits[0] if hits else None


def prepare_dataset(boxes: pd.DataFrame, video_dir: str, out_dir: str,
                    split_of: Dict[str, str], crop_size: int = 112, pad: float = 0.15,
                    min_frames: int = 8, frame_index_base: int = 0,
                    video_pattern: str = "{video_id}.mp4", source: str = "helmet") -> pd.DataFrame:
    """Write crop sequences and index.csv; return the index table.

    ``frame_index_base`` is 1 if the annotation counts frames from 1.
    ``split_of`` maps video_id -> "train" / "val" / "test"; videos missing from
    it are skipped (with a warning) so test data never leaks into training.
    """
    video_dir, out_dir = Path(video_dir), Path(out_dir)
    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    tracks = build_tracks(boxes, min_frames=min_frames)
    index_rows = []

    for vid, vid_boxes in boxes.groupby("video_id", sort=True):
        if vid not in split_of:
            print(f"[prepare] {vid}: not in split file, skipped")
            continue
        path = find_video(video_dir, vid, video_pattern)
        if path is None:
            print(f"[prepare] {vid}: video file not found, skipped")
            continue
        keep = set(tracks.loc[tracks.video_id == vid, "track_id"])
        if not keep:
            continue
        by_frame = {f: g for f, g in vid_boxes[vid_boxes.track_id.isin(keep)].groupby("frame_id")}
        crops: Dict[int, list] = {t: [] for t in keep}

        cap = cv2.VideoCapture(str(path))
        frame_no = frame_index_base
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_no in by_frame:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                for r in by_frame[frame_no].itertuples():
                    crops[r.track_id].append(square_crop(rgb, r.x, r.y, r.w, r.h, crop_size, pad))
            frame_no += 1
        cap.release()

        for t in sorted(keep):
            seq = crops[t]
            if len(seq) < min_frames:
                continue
            row = tracks[(tracks.video_id == vid) & (tracks.track_id == t)].iloc[0]
            name = f"{vid}__{t}.npz"
            np.savez_compressed(out_dir / "crops" / name, frames=np.stack(seq))
            index_rows.append({
                "track_uid": f"{vid}__{t}", "source": source, "video_id": vid,
                "track_id": t, "split": split_of[vid], "n_frames": len(seq),
                "label": row.label, "y_driver": driver_target(row.label),
                "y_all": all_riders_target(row.label), "path": f"crops/{name}",
            })
        print(f"[prepare] {vid}: {sum(1 for r in index_rows if r['video_id'] == vid)} tracks")

    index = pd.DataFrame(index_rows)
    index.to_csv(out_dir / "index.csv", index=False)
    return index
