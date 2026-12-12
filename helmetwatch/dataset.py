"""PyTorch Dataset that turns one prepared track into a fixed-length clip.

Each item is (clip, target, track_uid) where clip is a float tensor
[T, 3, S, S], normalised with ImageNet statistics.

Frame sampling (Wang et al., TSN):
* training: split the track into T equal segments and pick one random
  frame from each, so every epoch sees slightly different views;
* evaluation: take the middle frame of each segment (deterministic).
Tracks shorter than T simply repeat frames.
"""
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def sample_indices(n: int, t: int, train: bool, rng: np.random.Generator) -> np.ndarray:
    """Pick ``t`` frame indices out of ``n`` with segment-based sampling."""
    edges = np.linspace(0, n, t + 1)
    if train:
        idx = [int(rng.uniform(a, max(a + 1e-6, b))) for a, b in zip(edges[:-1], edges[1:])]
    else:
        idx = [int((a + b) / 2) for a, b in zip(edges[:-1], edges[1:])]
    return np.clip(np.array(idx), 0, n - 1)


class TrackSequenceDataset(Dataset):
    """Reads <root>/index.csv and the .npz crop files written by prepare.py.

    Args:
        roots: one or more prepared dataset folders (e.g. HELMET and Phnom Penh).
        split: "train", "val" or "test".
        target: "y_all" (all riders, primary task) or "y_driver" (driver only).
        seq_len: T, number of frames per clip.
        train: turns on random sampling and augmentation.
    """

    def __init__(self, roots: List[str], split: str, target: str = "y_all",
                 seq_len: int = 16, train: bool = False, seed: int = 0,
                 max_tracks: Optional[int] = None):
        tables = []
        for root in roots:
            df = pd.read_csv(Path(root) / "index.csv")
            df["root"] = str(root)
            tables.append(df)
        df = pd.concat(tables, ignore_index=True)
        df = df[(df["split"] == split) & df[target].notna()].reset_index(drop=True)
        if max_tracks:
            df = df.sample(n=min(max_tracks, len(df)), random_state=seed).reset_index(drop=True)
        self.df, self.target, self.seq_len, self.train = df, target, seq_len, train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def labels(self) -> np.ndarray:
        """All targets, used for class weights and balanced sampling."""
        return self.df[self.target].astype(int).to_numpy()

    def _augment(self, clip: torch.Tensor) -> torch.Tensor:
        """Same random change for every frame, so the motion stays consistent."""
        if self.rng.random() < 0.5:                       # horizontal flip
            clip = clip.flip(-1)
        b = 1.0 + self.rng.uniform(-0.2, 0.2)             # brightness
        c = 1.0 + self.rng.uniform(-0.2, 0.2)             # contrast
        mean = clip.mean(dim=(1, 2, 3), keepdim=True)
        clip = ((clip - mean) * c + mean) * b
        # Small random shift (up to 8 % of the side), filled by edge pixels.
        s = clip.shape[-1]
        m = int(0.08 * s)
        if m > 0:
            dx, dy = self.rng.integers(-m, m + 1, size=2)
            clip = torch.roll(clip, shifts=(int(dy), int(dx)), dims=(-2, -1))
        return clip.clamp(0, 1)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        frames = np.load(Path(row["root"]) / row["path"])["frames"]      # [N, S, S, 3] uint8
        idx = sample_indices(len(frames), self.seq_len, self.train, self.rng)
        clip = torch.from_numpy(frames[idx]).permute(0, 3, 1, 2).float() / 255.0
        if self.train:
            clip = self._augment(clip)
        clip = (clip - IMAGENET_MEAN) / IMAGENET_STD
        return clip, int(row[self.target]), row["track_uid"]
