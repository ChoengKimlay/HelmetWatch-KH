"""The models compared in the report.

All models take a clip x of shape [B, T, 3, S, S] and return logits [B, 2].

M0  FrameCNN   ResNet-18 scores each frame on its own; scores are averaged.
               No temporal modelling: this is the baseline.
M1  CNNRNN(lstm)  ResNet-18 features per frame -> bidirectional LSTM -> classifier.
M2  CNNRNN(gru)   same with a GRU (fewer parameters).
M3  R3D           3D ResNet-18 (Tran et al., 2018) that convolves over time too.
"""
import torch
import torch.nn as nn
from torchvision import models as tvm


def resnet18_backbone(pretrained: bool) -> nn.Module:
    """ResNet-18 without its final layer; outputs a 512-d vector per image."""
    weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = tvm.resnet18(weights=weights)
    net.fc = nn.Identity()
    return net


class FrameCNN(nn.Module):
    """M0: single-frame CNN baseline. Each frame is classified alone, logits are averaged over T."""

    def __init__(self, num_classes: int = 2, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        self.backbone = resnet18_backbone(pretrained)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        feats = self.backbone(x.flatten(0, 1))          # [B*T, 512]
        logits = self.head(feats).view(b, t, -1)        # [B, T, C]
        return logits.mean(dim=1)


class CNNRNN(nn.Module):
    """M1/M2: CNN encoder per frame followed by a recurrent layer over time.

    The clip summary is the concatenation of
      * the last hidden state of each direction (what the RNN "concluded"), and
      * the mean of all RNN outputs (robust when a few frames are occluded).
    """

    def __init__(self, rnn_type: str = "lstm", num_classes: int = 2, pretrained: bool = True,
                 hidden: int = 256, layers: int = 1, bidirectional: bool = True,
                 dropout: float = 0.3):
        super().__init__()
        self.backbone = resnet18_backbone(pretrained)
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[rnn_type]
        self.rnn = rnn_cls(input_size=512, hidden_size=hidden, num_layers=layers,
                           batch_first=True, bidirectional=bidirectional,
                           dropout=dropout if layers > 1 else 0.0)
        self.rnn_type = rnn_type
        d = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        feats = self.backbone(x.flatten(0, 1)).view(b, t, -1)   # [B, T, 512]
        out, h = self.rnn(feats)                                # out: [B, T, d]
        if self.rnn_type == "lstm":
            h = h[0]                                            # LSTM returns (h, c)
        if self.rnn.bidirectional:
            last = torch.cat([h[-2], h[-1]], dim=-1)            # forward and backward, top layer
        else:
            last = h[-1]
        summary = torch.cat([last, out.mean(dim=1)], dim=-1)
        return self.head(summary)


class R3D(nn.Module):
    """M3 (optional): 3D ResNet-18. Expects T >= 8; pretrained on Kinetics-400.

    Note: Kinetics weights were trained with slightly different normalisation
    than ImageNet; fine-tuning absorbs the difference.
    """

    def __init__(self, num_classes: int = 2, pretrained: bool = True, dropout: float = 0.3):
        super().__init__()
        from torchvision.models import video as tvv
        weights = tvv.R3D_18_Weights.KINETICS400_V1 if pretrained else None
        self.net = tvv.r3d_18(weights=weights)
        self.net.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.permute(0, 2, 1, 3, 4))      # [B, 3, T, S, S]


def build_model(cfg: dict) -> nn.Module:
    """Create a model from the ``model`` section of the config."""
    name = cfg["name"]
    common = dict(num_classes=2, pretrained=cfg.get("pretrained", True),
                  dropout=cfg.get("dropout", 0.3))
    if name == "frame_cnn":
        return FrameCNN(**common)
    if name in ("cnn_lstm", "cnn_gru"):
        return CNNRNN(rnn_type=name.split("_")[1], hidden=cfg.get("hidden", 256),
                      layers=cfg.get("layers", 1), bidirectional=cfg.get("bidirectional", True),
                      **common)
    if name == "r3d":
        return R3D(**common)
    raise ValueError(f"Unknown model {name}")


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze the CNN part (used for the warm-up epochs)."""
    target = getattr(model, "backbone", None)
    if target is None:                      # R3D: freeze everything but the classifier
        for n, p in model.named_parameters():
            if not n.startswith("net.fc"):
                p.requires_grad = trainable
        return
    for p in target.parameters():
        p.requires_grad = trainable


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
