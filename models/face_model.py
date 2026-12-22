
import torch
import torch.nn as nn
import torch.nn.functional as F


class FaceEmbeddingModel(nn.Module):

    def __init__(self, embedding_size=128):
        super().__init__()

        # First convolution block
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Second convolution block
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Third convolution block
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Fourth convolution block
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Reduce feature map size
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Generate final embedding
        self.fc = nn.Linear(256, embedding_size)

    def forward(self, x):

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)

        x = self.pool(x)

        x = torch.flatten(x, start_dim=1)

        x = self.fc(x)

        # Normalize embedding
        x = F.normalize(x, p=2, dim=1)

        return x


# Test the model
if __name__ == "__main__":

    model = FaceEmbeddingModel()

    # Create sample images
    images = torch.randn(4, 3, 224, 224)

    # Generate embeddings
    embeddings = model(images)

    print("Model working successfully!")
    print("Input shape:", images.shape)
    print("Output shape:", embeddings.shape)
    print("Embedding size:", embeddings.shape[1])

    # Check normalization
    print("Embedding norms:", embeddings.norm(dim=1))
