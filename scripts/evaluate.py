"""Step 3: evaluate a checkpoint on one split and save metrics + per-track predictions.

    python scripts/evaluate.py --ckpt runs/cnn_lstm/best.pt --split test
    python scripts/evaluate.py --ckpt runs/cnn_lstm/best.pt --split test \
        --set data.prepared=[data/prepared/kh] --tag kh_zero_shot

Writes <ckpt folder>/eval_<tag>.json and preds_<tag>.csv (for error analysis).
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

import _path  # noqa: F401
from helmetwatch.dataset import TrackSequenceDataset
from helmetwatch.metrics import classification_report
from helmetwatch.models import build_model, count_parameters
from helmetwatch.utils import get_device, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default=None, help="name for the output files (default: split)")
    ap.add_argument("--set", nargs="*", default=[], help="overrides on top of the saved config")
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg = ckpt["config"]
    # Apply overrides (e.g. evaluate on another dataset) on top of the training config.
    if args.set:
        import tempfile, yaml
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            yaml.safe_dump(cfg, f)
        cfg = load_config(f.name, args.set)
    device = get_device(cfg["device"])
    cfg["model"]["pretrained"] = False          # weights come from the checkpoint
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    dc = cfg["data"]
    ds = TrackSequenceDataset(dc["prepared"], split=args.split, target=dc["target"],
                              seq_len=dc["seq_len"], train=False, seed=cfg["seed"])
    dl = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                    num_workers=cfg["train"]["num_workers"])

    rows, t_model = [], 0.0
    with torch.no_grad():
        for x, y, uid in dl:
            x = x.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            prob = torch.softmax(model(x), dim=1)[:, 1]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_model += time.perf_counter() - t0
            for u, yy, p in zip(uid, y.tolist(), prob.tolist()):
                rows.append({"track_uid": u, "y_true": yy, "p_no_helmet": p, "y_pred": int(p >= 0.5)})

    preds = pd.DataFrame(rows)
    report = classification_report(preds.y_true, preds.y_pred)
    report.update({"model": cfg["model"]["name"], "split": args.split, "datasets": dc["prepared"],
                   "params_million": round(count_parameters(model) / 1e6, 2),
                   "ms_per_track": round(1000 * t_model / max(1, len(preds)), 2),
                   "device": str(device)})
    tag = args.tag or args.split
    out = Path(args.ckpt).parent
    preds.to_csv(out / f"preds_{tag}.csv", index=False)
    with open(out / f"eval_{tag}.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report[k] for k in ("model", "n", "accuracy", "macro_f1", "no_helmet_recall",
                                             "params_million", "ms_per_track")}))


if __name__ == "__main__":
    main()
