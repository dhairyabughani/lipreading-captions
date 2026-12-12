"""LipNet-style model: 3D CNN -> BiGRU -> per-frame character logits (trained with CTC)."""
import torch
import torch.nn as nn

from utils import VOCAB, IMG_H, IMG_W


class LipReader(nn.Module):
    def __init__(self, vocab_size: int = len(VOCAB), hidden: int = 256, dropout: float = 0.3,
                 img_h: int = IMG_H, img_w: int = IMG_W):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv3d(1, 32, (3, 5, 5), stride=(1, 2, 2), padding=(1, 2, 2)),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True), nn.MaxPool3d((1, 2, 2)), nn.Dropout3d(0.2),
            nn.Conv3d(32, 64, (3, 5, 5), padding=(1, 2, 2)),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True), nn.MaxPool3d((1, 2, 2)), nn.Dropout3d(0.2),
            nn.Conv3d(64, 96, (3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(96), nn.ReLU(inplace=True), nn.MaxPool3d((1, 2, 2)), nn.Dropout3d(0.2),
        )
        # spatial size shrinks 16x overall (stride 2 + three 2x pools); time is preserved
        feat_dim = 96 * (img_h // 16) * (img_w // 16)
        self.gru = nn.GRU(feat_dim, hidden, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 1, T, H, W) -> logits (B, T, vocab)."""
        f = self.cnn(x)                                   # (B, C, T, h, w)
        f = f.permute(0, 2, 1, 3, 4).flatten(2)           # (B, T, C*h*w)
        f, _ = self.gru(f)
        return self.fc(self.drop(f))


if __name__ == "__main__":
    m = LipReader()
    print(sum(p.numel() for p in m.parameters()) / 1e6, "M parameters")
