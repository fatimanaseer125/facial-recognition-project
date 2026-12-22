
import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):

    def __init__(self, margin=0.2):
        super().__init__()

        self.margin = margin

    def forward(self, anchor, positive, negative):

        # Distance between anchor and positive
        positive_distance = F.pairwise_distance(
            anchor, positive
        )

        # Distance between anchor and negative
        negative_distance = F.pairwise_distance(
            anchor, negative
        )

        # Calculate triplet loss
        loss = torch.relu(
            positive_distance - negative_distance + self.margin
        )

        return loss.mean()


# Test triplet loss
if __name__ == "__main__":

    anchor = F.normalize(torch.randn(4, 128), dim=1)
    positive = F.normalize(torch.randn(4, 128), dim=1)
    negative = F.normalize(torch.randn(4, 128), dim=1)

    criterion = TripletLoss(margin=0.2)

    loss = criterion(anchor, positive, negative)

    print("Triplet Loss working successfully!")
    print("Margin:", criterion.margin)
    print("Loss:", loss.item())
