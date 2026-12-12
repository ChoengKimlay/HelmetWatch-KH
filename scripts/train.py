"""Step 2: train one model and keep the checkpoint with the best validation macro F1.

    python scripts/train.py --config configs/default.yaml --set model.name=frame_cnn
    python scripts/train.py --config configs/default.yaml --set model.name=cnn_lstm
    python scripts/train.py --config configs/default.yaml --set model.name=cnn_gru

Fine-tuning on Phnom Penh data starts from a HELMET checkpoint:
    python scripts/train.py --init runs/cnn_lstm/best.pt \
        --set data.prepared=[data/prepared/kh] train.epochs=10 train.lr=1e-4 train.out_dir=runs_kh
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import _path  # noqa: F401
from helmetwatch.dataset import TrackSequenceDataset
from helmetwatch.metrics import classification_report
from helmetwatch.models import build_model, count_parameters, set_backbone_trainable
from helmetwatch.utils import ensure_dir, get_device, load_config, set_seed


@torch.no_grad()
def evaluate(model, loader, device):
    """Return (report dict, mean loss) on a loader."""
    model.eval()
    ys, ps, losses = [], [], []
    ce = nn.CrossEntropyLoss()
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        losses.append(ce(logits, y).item())
        ys.extend(y.tolist())
        ps.extend(logits.argmax(1).tolist())
    return classification_report(ys, ps), float(np.mean(losses)) if losses else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--init", default=None, help="checkpoint to start from (fine-tuning)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    dc, mc, tc = cfg["data"], cfg["model"], cfg["train"]
    run_dir = ensure_dir(Path(tc["out_dir"]) / mc["name"])

    # ---- data -------------------------------------------------------------
    ds_kw = dict(roots=dc["prepared"], target=dc["target"], seq_len=dc["seq_len"],
                 seed=cfg["seed"], max_tracks=dc.get("max_tracks"))
    train_ds = TrackSequenceDataset(split="train", train=True, **ds_kw)
    val_ds = TrackSequenceDataset(split="val", train=False, **ds_kw)
    print(f"train tracks: {len(train_ds)}  val tracks: {len(val_ds)}  device: {device}")
    loader_kw = dict(batch_size=tc["batch_size"], num_workers=tc["num_workers"],
                     pin_memory=device.type == "cuda")
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > tc["batch_size"], **loader_kw)
    val_dl = DataLoader(val_ds, shuffle=False, **loader_kw)

    # ---- model --------------------------------------------------------------
    model = build_model(mc).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device)["model"])
        print(f"initialised from {args.init}")
    print(f"{mc['name']}: {count_parameters(model) / 1e6:.2f} M parameters")

    # Class weights = inverse frequency, so the rarer class counts as much in the loss.
    weight = None
    if tc["class_weights"]:
        counts = np.bincount(train_ds.labels(), minlength=2).astype(float)
        weight = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
        print(f"class counts {counts.tolist()} -> weights {weight.tolist()}")
    criterion = nn.CrossEntropyLoss(weight=weight)

    # Two parameter groups: a smaller learning rate for the pretrained CNN.
    bb_names = ("backbone.",) if hasattr(model, "backbone") else ("net.",)
    bb = [p for n, p in model.named_parameters() if n.startswith(bb_names) and not n.startswith("net.fc")]
    rest = [p for n, p in model.named_parameters() if not (n.startswith(bb_names) and not n.startswith("net.fc"))]
    opt = torch.optim.AdamW([{"params": bb, "lr": tc["backbone_lr"]},
                             {"params": rest, "lr": tc["lr"]}], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, tc["epochs"]))
    use_amp = tc["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # ---- training loop ----------------------------------------------------
    best_f1, bad_epochs, history = -1.0, 0, []
    for epoch in range(1, tc["epochs"] + 1):
        # Warm-up: keep the CNN frozen for the first epochs so the new head and
        # RNN settle before the pretrained features are changed.
        set_backbone_trainable(model, epoch > tc["freeze_backbone_epochs"])
        model.train()
        t0, losses = time.time(), []
        for x, y, _ in train_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)   # keeps RNN training stable
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        sched.step()

        report, val_loss = evaluate(model, val_dl, device)
        rec = {"epoch": epoch, "train_loss": float(np.mean(losses)) if losses else 0.0,
               "val_loss": val_loss, "val_macro_f1": report["macro_f1"],
               "val_acc": report["accuracy"], "val_no_helmet_recall": report["no_helmet_recall"],
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(json.dumps(rec))

        if report["macro_f1"] > best_f1:
            best_f1, bad_epochs = report["macro_f1"], 0
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch}, run_dir / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= tc["patience"]:
                print(f"early stop at epoch {epoch}")
                break

    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"best val macro F1 {best_f1:.4f}; checkpoint {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
