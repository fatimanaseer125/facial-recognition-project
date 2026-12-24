import torch
import torch.nn as nn
import torch.nn.functional as F


class TripletLoss(nn.Module):
    """max(0, d(a,p) - d(a,n) + margin), averaged over the triplets."""

    def __init__(self, margin=0.2):
        super().__init__()
        self.margin = margin

    def forward(self, anchor, positive, negative):
        positive_distance = F.pairwise_distance(anchor, positive)
        negative_distance = F.pairwise_distance(anchor, negative)
        return torch.relu(positive_distance - negative_distance + self.margin).mean()
