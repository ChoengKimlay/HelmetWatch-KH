"""HelmetWatch KH: track-level helmet use recognition with CNN + RNN models.

Package layout
--------------
labels.py       turn HELMET label strings (e.g. "DHelmetP1NoHelmet") into class ids
annotations.py  read annotation CSVs and group boxes into motorcycle tracks
prepare.py      cut each track out of the videos into a small crop sequence (.npz)
dataset.py      PyTorch Dataset that samples T frames per track
models.py       Frame CNN baseline, CNN-LSTM, CNN-GRU and 3D CNN
metrics.py      accuracy, per-class precision/recall/F1, macro F1, confusion matrix
utils.py        config loading, seeding, device helpers
"""
__version__ = "0.1.0"
