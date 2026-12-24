import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Two convolutions plus a skip connection, then downsampling."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.skip = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return self.pool(F.relu(self.conv(x) + self.skip(x)))


class FaceEmbeddingModel(nn.Module):

    def __init__(self, embedding_size=128):
        super().__init__()
        self.blocks = nn.Sequential(          # 112x112 input
            ResidualBlock(3, 64),             # 56x56
            ResidualBlock(64, 128),           # 28x28
            ResidualBlock(128, 256),          # 14x14
            ResidualBlock(256, 256),          # 7x7
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(256 * 7 * 7, embedding_size)
        self.bn = nn.BatchNorm1d(embedding_size)

    def forward(self, x):
        x = torch.flatten(self.blocks(x), 1)
        x = self.bn(self.fc(self.dropout(x)))
        return F.normalize(x, p=2, dim=1)     # length 1


if __name__ == "__main__":
    model = FaceEmbeddingModel().eval()
    output = model(torch.randn(2, 3, 112, 112))
    print("Output shape:", output.shape)
    print("Embedding lengths:", output.norm(dim=1))
