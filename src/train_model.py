
import sys
import random
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

PROJECT_PATH = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_PATH))

from triplet_dataset import TripletDataset, IdentityBatchSampler
from models.face_model import FaceEmbeddingModel


# Training settings
BATCH_SIZE = 16
P = 8
K = 2
EPOCHS = 10
LEARNING_RATE = 0.001
MARGIN = 0.2
EMBEDDING_SIZE = 128

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# Output folders
MODEL_PATH = PROJECT_PATH / "models" / "mining_comparison"
RESULTS_PATH = PROJECT_PATH / "results" / "mining_comparison"

MODEL_PATH.mkdir(parents=True, exist_ok=True)
RESULTS_PATH.mkdir(parents=True, exist_ok=True)


# Set random seed
def set_seed(seed=42):

    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Select triplets from a batch
def mine_triplets(embeddings, labels, method):

    distances = torch.cdist(embeddings, embeddings)

    anchors = []
    positives = []
    negatives = []

    for i in range(len(labels)):

        positive_ids = torch.where(
            (labels == labels[i]) &
            (torch.arange(len(labels), device=DEVICE) != i)
        )[0]

        negative_ids = torch.where(labels != labels[i])[0]

        if len(positive_ids) == 0 or len(negative_ids) == 0:
            continue

        # Select hardest positive
        positive_distances = distances[i, positive_ids]

        positive_id = positive_ids[
            torch.argmax(positive_distances)
        ]

        anchor_positive_distance = distances[i, positive_id]

        negative_distances = distances[i, negative_ids]

        # Easy mining: select farthest negative
        if method == "easy":

            negative_id = negative_ids[
                torch.argmax(negative_distances)
            ]

        # Hard mining: select closest negative
        elif method == "hard":

            negative_id = negative_ids[
                torch.argmin(negative_distances)
            ]

        # Semi-hard mining
        elif method == "semi-hard":

            valid = (
                (negative_distances > anchor_positive_distance) &
                (negative_distances < anchor_positive_distance + MARGIN)
            )

            candidates = torch.where(valid)[0]

            if len(candidates) > 0:

                selected = candidates[
                    torch.argmin(negative_distances[candidates])
                ]

            else:

                farther = torch.where(
                    negative_distances > anchor_positive_distance
                )[0]

                if len(farther) > 0:
                    selected = farther[
                        torch.argmin(negative_distances[farther])
                    ]
                else:
                    selected = torch.argmin(negative_distances)

            negative_id = negative_ids[selected]

        anchors.append(embeddings[i])
        positives.append(embeddings[positive_id])
        negatives.append(embeddings[negative_id])

    if len(anchors) == 0:
        return None

    return (
        torch.stack(anchors),
        torch.stack(positives),
        torch.stack(negatives)
    )


# Calculate triplet loss
def calculate_loss(anchor, positive, negative):

    positive_distance = F.pairwise_distance(anchor, positive)
    negative_distance = F.pairwise_distance(anchor, negative)

    loss = F.relu(
        positive_distance - negative_distance + MARGIN
    )

    return loss.mean()


# Train one mining method
def train_model(method, train_loader, val_loader):

    print(f"\n===== {method.upper()} MINING =====")

    set_seed(42)

    model = FaceEmbeddingModel(
        embedding_size=EMBEDDING_SIZE
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    history = []

    for epoch in range(EPOCHS):

        model.train()

        train_loss = 0
        train_batches = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            embeddings = model(images)

            triplets = mine_triplets(
                embeddings, labels, method
            )

            if triplets is None:
                continue

            anchor, positive, negative = triplets

            loss = calculate_loss(
                anchor, positive, negative
            )

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_batches += 1

        train_loss /= max(train_batches, 1)

        # Validation
        model.eval()

        val_loss = 0
        val_batches = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                embeddings = model(images)

                triplets = mine_triplets(
                    embeddings, labels, method
                )

                if triplets is None:
                    continue

                anchor, positive, negative = triplets

                loss = calculate_loss(
                    anchor, positive, negative
                )

                val_loss += loss.item()
                val_batches += 1

        val_loss /= max(val_batches, 1)

        history.append({
            "Epoch": epoch + 1,
            "Training_Loss": train_loss,
            "Validation_Loss": val_loss
        })

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f}"
        )

        # Save best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "validation_loss": val_loss,
                    "mining_method": method
                },
                MODEL_PATH / f"{method}_best_model.pth"
            )

    # Save training history
    history_df = pd.DataFrame(history)

    history_df.to_csv(
        RESULTS_PATH / f"{method}_training_history.csv",
        index=False
    )

    return history_df, best_val_loss


# Main program
if __name__ == "__main__":

    print("Device:", DEVICE)

    # Load datasets
    train_dataset = TripletDataset("Train")
    val_dataset = TripletDataset("Validation")

    # Create batch samplers
    train_sampler = IdentityBatchSampler(
        train_dataset, P, K
    )

    val_sampler = IdentityBatchSampler(
        val_dataset, P, K
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    # Compare mining methods
    methods = ["easy", "semi-hard", "hard"]

    histories = {}
    summary = []

    for method in methods:

        history, best_loss = train_model(
            method,
            train_loader,
            val_loader
        )

        histories[method] = history

        summary.append({
            "Mining_Method": method,
            "Best_Validation_Loss": best_loss
        })

    # Save comparison table
    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        RESULTS_PATH / "mining_comparison_summary.csv",
        index=False
    )

    # Plot loss comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for method, history in histories.items():

        axes[0].plot(
            history["Epoch"],
            history["Training_Loss"],
            marker="o",
            label=method
        )

        axes[1].plot(
            history["Epoch"],
            history["Validation_Loss"],
            marker="o",
            label=method
        )

    axes[0].set_title("Training Loss")
    axes[1].set_title("Validation Loss")

    for axis in axes:

        axis.set_xlabel("Epoch")
        axis.set_ylabel("Triplet Loss")
        axis.legend()
        axis.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULTS_PATH / "mining_comparison.png",
        dpi=150
    )

    plt.close()

    # Save experiment settings
    config = {
        "Batch_Size": BATCH_SIZE,
        "Identities_Per_Batch": P,
        "Images_Per_Identity": K,
        "Epochs": EPOCHS,
        "Learning_Rate": LEARNING_RATE,
        "Margin": MARGIN,
        "Embedding_Size": EMBEDDING_SIZE,
        "Mining_Methods": methods,
        "Device": str(DEVICE)
    }

    with open(
        RESULTS_PATH / "training_config.json",
        "w"
    ) as file:

        json.dump(config, file, indent=4)

    print("\n===== ALL EXPERIMENTS COMPLETED =====")
    print(summary_df)
    print("\nResults saved in:", RESULTS_PATH)
