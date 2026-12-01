"""Stage 1: ResNet-50 + transformer over a 10-frame clip. Stage 2: transformer over 80 stage-1 features."""
import torch
import torch.nn as nn
from torchvision import models


def sinusoidal_table(length, dim):
    pos = torch.arange(length, dtype=torch.float32)[:, None]
    i = torch.arange(0, dim, 2, dtype=torch.float32)[None]
    ang = pos / (10000.0 ** (i / dim))
    pe = torch.zeros(length, dim)
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang)
    return pe[None]


class TemporalEncoder(nn.Module):
    def __init__(self, length, dim=2048, heads=2, layers=2, ff_dim=512, dropout=0.1, position="learned"):
        super().__init__()
        self.pos = nn.Parameter(torch.zeros(1, length, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        if position == "sin":
            with torch.no_grad():
                self.pos.copy_(sinusoidal_table(length, dim))
            self.pos.requires_grad_(False)
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=ff_dim, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=False)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, x):
        return self.encoder(x + self.pos[:, :x.shape[1]])[:, -1]


class ResNetTransformer(nn.Module):
    def __init__(self, clip_len=10, num_classes=5, pretrained=True):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.share = nn.Sequential()
        for name in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool"):
            self.share.add_module(name, getattr(resnet, name))
        self.tce = TemporalEncoder(clip_len, position="learned")
        self.fc = nn.Linear(2048, num_classes)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def spatial(self, x):
        return self.share(x).flatten(1)

    def temporal(self, f):
        feat = self.tce(f)
        return feat, self.fc(feat)

    def forward(self, x):
        B, L = x.shape[:2]
        feat, logits = self.temporal(self.spatial(x.flatten(0, 1)).view(B, L, 2048))
        return logits, feat


class FeatureTransformer(nn.Module):
    def __init__(self, window_len=80, num_classes=5, dense=256, dropout=0.1):
        super().__init__()
        self.tce = TemporalEncoder(window_len, position="sin")
        self.dense = nn.Sequential(nn.Linear(2048, dense), nn.ReLU(), nn.Dropout(dropout))
        self.fc_phase = nn.Linear(dense, num_classes)
        self.fc_spi = nn.Linear(dense, 1)

    def forward(self, feats):
        x = self.dense(self.tce(feats))
        return self.fc_phase(x), self.fc_spi(x).squeeze(-1)
