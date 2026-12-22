
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import pandas as pd

# Add project folder to Python path
PROJECT_PATH = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_PATH))

from triplet_dataset import TripletDataset
from models.face_model import FaceEmbeddingModel
from triplet_loss import TripletLoss


# Training settings
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Project folders
MODEL_PATH = PROJECT_PATH / "models"
RESULTS_PATH = PROJECT_PATH / "results"

MODEL_PATH.mkdir(exist_ok=True)
RESULTS_PATH.mkdir(exist_ok=True)


# Load training dataset
train_dataset = TripletDataset(split="Train")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
    pin_memory=torch.cuda.is_available()
)


# Load validation dataset
val_dataset = TripletDataset(split="Validation")

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=torch.cuda.is_available()
)


# Create model
model = FaceEmbeddingModel(embedding_size=128)
model = model.to(DEVICE)

# Create loss function
criterion = TripletLoss(margin=0.2)

# Create optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# Store training results
history = []

best_val_loss = float("inf")


print("\n===== MODEL TRAINING STARTED =====")
print("Device:", DEVICE)


# Training loop
for epoch in range(EPOCHS):

    model.train()

    train_loss = 0.0

    for anchor, positive, negative in train_loader:

        anchor = anchor.to(DEVICE)
        positive = positive.to(DEVICE)
        negative = negative.to(DEVICE)

        # Generate embeddings
        anchor_output = model(anchor)
        positive_output = model(positive)
        negative_output = model(negative)

        # Calculate loss
        loss = criterion(
            anchor_output,
            positive_output,
            negative_output
        )

        # Update model weights
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss = train_loss / len(train_loader)


    # Validation
    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for anchor, positive, negative in val_loader:

            anchor = anchor.to(DEVICE)
            positive = positive.to(DEVICE)
            negative = negative.to(DEVICE)

            anchor_output = model(anchor)
            positive_output = model(positive)
            negative_output = model(negative)

            loss = criterion(
                anchor_output,
                positive_output,
                negative_output
            )

            val_loss += loss.item()

    val_loss = val_loss / len(val_loader)


    # Save results
    history.append({
        "Epoch": epoch + 1,
        "Training_Loss": train_loss,
        "Validation_Loss": val_loss
    })

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Training Loss: {train_loss:.4f} "
        f"Validation Loss: {val_loss:.4f}"
    )


    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "validation_loss": val_loss
            },
            MODEL_PATH / "best_model.pth"
        )


# Save training history
history_df = pd.DataFrame(history)

history_df.to_csv(
    RESULTS_PATH / "training_history.csv",
    index=False
)


print("\n===== TRAINING COMPLETED =====")
print("Best validation loss:", round(best_val_loss, 4))
print("Best model saved in:", MODEL_PATH / "best_model.pth")
print("Training history saved in:", RESULTS_PATH / "training_history.csv")
