import random

import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2

from preprocess import ROOT, lfw_folder, load_lfw_face

augment = v2.Compose([
    v2.RandomHorizontalFlip(),
    v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
])
normalize = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize([0.5] * 3, [0.5] * 3)])


def people_in_split(split):
    table = pd.read_csv(ROOT / "data" / "processed" / "identity_splits.csv")
    if split not in {"Train", "Validation", "Test"}:
        raise ValueError(f"Unknown split {split!r}; expected Train, Validation, or Test")
    return sorted(table.loc[table["Split"] == split, "Person"].tolist())


class FaceDataset(Dataset):
    """Returns (face, identity label). Faces are cropped once and kept in memory."""

    def __init__(self, split="Train", train=False):
        self.train = train
        self.people = {}
        faces, labels = [], []
        for person in people_in_split(split):
            paths = sorted((lfw_folder() / person).glob("*.jpg"))
            if len(paths) < 2:
                continue
            label = len(self.people)
            self.people[label] = list(range(len(faces), len(faces) + len(paths)))
            for path in paths:
                faces.append(torch.from_numpy(load_lfw_face(path)).permute(2, 0, 1))
                labels.append(label)
        if not faces:
            raise ValueError(f"No identities with at least two images found in {split} split")
        self.faces = torch.stack(faces)
        self.labels = torch.tensor(labels)
        print(f"{split}: {len(self.people)} people, {len(faces)} images")

    def __len__(self):
        return len(self.faces)

    def image(self, index):
        face = self.faces[index]
        return normalize(augment(face) if self.train else face)

    def __getitem__(self, index):
        return self.image(index), self.labels[index]


class TripletDataset(Dataset):
    """Returns (anchor, positive, negative). The triplets are fixed by the seed."""

    def __init__(self, faces, count=2000, seed=42):
        self.faces = faces
        rng = random.Random(seed)
        self.triplets = []
        for _ in range(count):
            same, other = rng.sample(list(faces.people), 2)
            anchor, positive = rng.sample(faces.people[same], 2)
            self.triplets.append((anchor, positive, rng.choice(faces.people[other])))

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, index):
        return tuple(self.faces.image(i) for i in self.triplets[index])


class IdentityBatchSampler(Sampler):
    """Each batch has P people with K images each, so mining always finds positives."""

    def __init__(self, dataset, p=16, k=4, seed=42):
        self.people, self.p, self.k = dataset.people, p, k
        if p < 2 or k < 2:
            raise ValueError("P and K must both be at least 2")
        if len(self.people) < p:
            raise ValueError(f"P={p} identities requested, but Train contains only {len(self.people)}")
        self.batches = max(1, len(dataset) // (p * k))
        self.seed = seed

    def __len__(self):
        return self.batches

    def __iter__(self):
        rng = random.Random(self.seed + getattr(self, "epoch", 0))
        for _ in range(self.batches):
            batch = []
            for label in rng.sample(list(self.people), self.p):
                images = self.people[label]
                if len(images) >= self.k:
                    batch += rng.sample(images, self.k)
                else:   # too few images: repeat some, augmentation makes them differ
                    batch += images + rng.choices(images, k=self.k - len(images))
            yield batch

    def set_epoch(self, epoch):
        self.epoch = epoch
