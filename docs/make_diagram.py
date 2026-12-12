import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "DejaVu Sans"
fig, ax = plt.subplots(figsize=(16, 9.6))
ax.set_xlim(0, 160); ax.set_ylim(-7, 90); ax.axis("off")

C = {"data": ("#E8F1FB", "#2B6CB0"), "prep": ("#EAF7EE", "#2F855A"),
     "model": ("#FDF3E7", "#C05621"), "eval": ("#F3EEFB", "#6B46C1"), "out": ("#FDECEC", "#C53030")}

def box(x, y, w, h, title, body, kind, fs=10.5):
    fc, ec = C[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                fc=fc, ec=ec, lw=1.8))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="top", fontsize=fs + 1.5,
            fontweight="bold", color=ec)
    ax.text(x + w / 2, y + h - 7.2, body, ha="center", va="top", fontsize=fs, color="#222",
            linespacing=1.35)

def arrow(x0, y0, x1, y1, color="#444", text=None, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=18,
                                 lw=1.8, color=color, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.4, text, ha="center", va="bottom",
                fontsize=9, color=color, style="italic")

ax.text(80, 87.5, "HelmetWatch KH: proposed methodology", ha="center", va="top",
        fontsize=19, fontweight="bold", color="#1A202C")
ax.text(80, 82.6, "Track-level helmet use recognition for motorcycle riders with CNN + RNN models",
        ha="center", va="top", fontsize=12, color="#4A5568")

# Row 1: data -> tracks -> crops
box(3, 52, 30, 25, "1. Video data",
    "Myanmar HELMET (public)\n910 clips, 10 s, 1080p, 10 fps\n\nOwn Phnom Penh clips\n2-3 junctions, 10 s, 10 fps\n(faces and plates blurred)", "data")
box(41, 52, 32, 25, "2. Detection & tracking",
    "HELMET: ground-truth boxes\nand track IDs\n\nPhnom Penh: pretrained\ndetector + tracker\n(e.g. YOLO + ByteTrack)", "prep")
box(81, 52, 32, 25, "3. Track labels",
    "HELMET label string\n(e.g. DHelmetP1NoHelmet)\n\nPhnom Penh: group ticks\nhelmet / no helmet per rider\n\nMajority label per track", "prep")
box(121, 52, 36, 25, "4. Per-track crop sequences",
    "Square crop around each\nmotorcycle + riders, 112×112\n\nSample T = 16 frames per track\n(segment sampling)\n\nAugment: flip, brightness, shift", "prep")
arrow(33.8, 64.5, 40.2, 64.5)
arrow(73.8, 64.5, 80.2, 64.5)
arrow(113.8, 64.5, 120.2, 64.5)

# Row 2: models
ax.add_patch(FancyBboxPatch((3, 14), 104, 31, boxstyle="round,pad=0.4,rounding_size=1.6",
                            fc="#FFFBF5", ec="#C05621", lw=1.4, ls="--"))
ax.text(5, 43.6, "5. Models compared (same input clip  [T × 3 × 112 × 112])", ha="left", va="top",
        fontsize=12.5, fontweight="bold", color="#C05621")
box(6, 16, 22, 22, "M0 Frame CNN",
    "ResNet-18 per frame\n\nscores averaged\nover T frames\n\n(baseline, no time)", "model", fs=9.8)
box(31, 16, 23, 22, "M1 CNN-LSTM",
    "ResNet-18 features\n512-d per frame\n↓\nBi-LSTM (256)\n↓\nlast state + mean", "model", fs=9.8)
box(57, 16, 23, 22, "M2 CNN-GRU",
    "ResNet-18 features\n512-d per frame\n↓\nBi-GRU (256)\n↓\nlast state + mean", "model", fs=9.8)
box(83, 16, 21, 22, "M3 3D CNN",
    "R3D-18\n(Kinetics pretrained)\n\nconvolves over\nspace and time\n(optional)", "model", fs=9.8)

# crops -> models
arrow(124, 51.3, 104, 45.9, rad=0.0)
ax.text(117.5, 47.2, "clips", fontsize=9.5, color="#444", style="italic")

# Row 2 right: output + eval
box(115, 30, 42, 15, "6. Output per track",
    "All riders helmeted: yes / no  (primary)\nDriver helmet: yes / no  (extra)", "out")
box(115, 3, 42, 23, "7. Evaluation & comparison",
    "Macro F1 (main), no-helmet recall,\naccuracy, confusion matrix\n\nTest on: HELMET test split,\nPhnom Penh (zero-shot),\nPhnom Penh after fine-tuning", "eval")
arrow(107.8, 37.5, 114.2, 37.5)
ax.text(111, 33.8, "softmax", ha="center", fontsize=9, color="#444", style="italic")
arrow(136, 29.2, 136, 26.8)

# fine-tune loop
arrow(114.5, 8, 55, 13.2, color="#6B46C1", rad=-0.08)
ax.text(84, 4.2, "fine-tune the best model on Phnom Penh training junctions", ha="center",
        fontsize=9.5, color="#6B46C1", style="italic")
ax.text(4, -1.5, "Training: AdamW, cosine LR, weighted cross-entropy, CNN frozen for 2 warm-up epochs,\n"
        "early stopping on validation macro F1. Splits: official HELMET site split; Phnom Penh split by junction.",
        ha="left", va="top", fontsize=9.2, color="#4A5568")

import os
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "methodology-diagram")
for ext in ("png", "pdf", "svg"):
    fig.savefig(f"{out}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight", facecolor="white")
print("saved")
