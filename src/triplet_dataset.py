
import random
from pathlib import Path

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler
from torchvision import transforms


PROJECT_PATH = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_PATH / "data" / "processed" / "identity_splits.csv"
DATASET_PATH = PROJECT_PATH / "data" / "raw" / "lfw"


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5)
    )
])


class TripletDataset(Dataset):

    def __init__(self, split="Train"):

        df = pd.read_csv(CSV_PATH)
        df = df[df["Split"] == split]

        self.images = []
        self.labels = []
        self.people = {}

        for person in df["Person"].unique():

            paths = list((DATASET_PATH / person).glob("*.jpg"))

            if len(paths) < 2:
                continue

            label = len(self.people)
            self.people[label] = []

            for path in paths:
                index = len(self.images)
                self.images.append(path)
                self.labels.append(label)
                self.people[label].append(index)

        self.labels = torch.tensor(self.labels, dtype=torch.long)

        if len(self.people) < 2:
            raise ValueError("Not enough identities found!")

        print("Identities:", len(self.people))
        print("Images:", len(self.images))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        with Image.open(self.images[index]) as image:
            image = transform(image.convert("RGB"))

        return image, self.labels[index]


class IdentityBatchSampler(Sampler):

    def __init__(self, dataset, identities_per_batch=8,
                 images_per_identity=2):

        self.people = {
            label: images
            for label, images in dataset.people.items()
            if len(images) >= images_per_identity
        }

        self.p = identities_per_batch
        self.k = images_per_identity

        if len(self.people) < self.p:
            raise ValueError("Not enough identities for batch.")

        self.batch_count = max(
            1, len(dataset) // (self.p * self.k)
        )

    def __len__(self):
        return self.batch_count

    def __iter__(self):

        labels = list(self.people.keys())

        for _ in range(self.batch_count):

            selected = random.sample(labels, self.p)
            batch = []

            for label in selected:
                batch.extend(
                    random.sample(self.people[label], self.k)
                )

            yield batch


if __name__ == "__main__":

    dataset = TripletDataset("Train")

    sampler = IdentityBatchSampler(dataset, 8, 2)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=sampler
    )

    images, labels = next(iter(loader))

    print("Image shape:", images.shape)
    print("Label shape:", labels.shape)
    print("Identities:", len(torch.unique(labels)))
    print("Dataset working successfully!")
