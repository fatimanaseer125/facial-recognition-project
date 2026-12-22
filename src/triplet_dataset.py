
import random
from pathlib import Path

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


# Project paths
PROJECT_PATH = Path(__file__).resolve().parent.parent

CSV_PATH = PROJECT_PATH / "data" / "processed" / "identity_splits.csv"
DATASET_PATH = PROJECT_PATH / "data" / "raw" / "lfw"


# Image preprocessing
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

        # Read identity split information
        df = pd.read_csv(CSV_PATH)

        # Select requested split
        df = df[df["Split"] == split]

        # Store images of each person
        self.people = {}
        self.all_images = []

        for person in df["Person"]:

            person_folder = DATASET_PATH / person

            images = list(person_folder.glob("*.jpg"))

            if len(images) >= 2:

                self.people[person] = images

                for image in images:
                    self.all_images.append((person, image))

        self.identities = list(self.people.keys())

        if len(self.identities) < 2:
            raise ValueError("Not enough identities found!")

        print(f"{split} identities:", len(self.identities))
        print(f"{split} images:", len(self.all_images))

    def __len__(self):
        return len(self.all_images)

    def __getitem__(self, index):

        # Select anchor image
        person, anchor_path = self.all_images[index]

        # Select positive image from same person
        positive_path = random.choice(self.people[person])

        while positive_path == anchor_path:
            positive_path = random.choice(self.people[person])

        # Select negative image from another person
        negative_person = random.choice(self.identities)

        while negative_person == person:
            negative_person = random.choice(self.identities)

        negative_path = random.choice(
            self.people[negative_person]
        )

        # Load images
        anchor = Image.open(anchor_path).convert("RGB")
        positive = Image.open(positive_path).convert("RGB")
        negative = Image.open(negative_path).convert("RGB")

        # Apply transformations
        anchor = transform(anchor)
        positive = transform(positive)
        negative = transform(negative)

        return anchor, positive, negative


# Create training dataset
if __name__ == "__main__":

    dataset = TripletDataset(split="Train")

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True
    )

    # Get one batch
    anchor, positive, negative = next(iter(loader))

    print("\n===== TRIPLET DATASET TEST =====")

    print("Anchor shape:", anchor.shape)
    print("Positive shape:", positive.shape)
    print("Negative shape:", negative.shape)

    print("\nTriplet Dataset working successfully!")
