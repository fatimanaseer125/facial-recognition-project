
import pandas as pd
import random
from pathlib import Path

# Project paths
project_path = Path(__file__).resolve().parent.parent

csv_path = project_path / "results" / "identity_image_counts.csv"
dataset_path = project_path / "data" / "raw" / "lfw"
output_path = project_path / "data" / "processed"

output_path.mkdir(parents=True, exist_ok=True)

# Load identity counts
df = pd.read_csv(csv_path)

print("===== DATASET PREPARATION =====")

# Triplet training needs at least two images per identity.
df = df[df["Image_Count"] >= 2].copy()

print("Identities selected:", len(df))

# Find the actual LFW identity folders
if not any((dataset_path / person).is_dir() for person in df["Person"]):
    dataset_path = dataset_path / "lfw"

# Keep only identities whose folders exist
df = df[
    df["Person"].apply(lambda person: (dataset_path / person).is_dir())
].copy()

# Count actual images in each identity folder
df["Image_Count"] = df["Person"].apply(
    lambda person: len(list((dataset_path / person).glob("*.jpg")))
)

# Keep only identities that can form a positive pair.
df = df[df["Image_Count"] >= 2].copy()

# Shuffle identities reproducibly
identities = df["Person"].tolist()

random.seed(42)
random.shuffle(identities)

# Split identities into three groups
total = len(identities)

train_end = int(total * 0.70)
val_end = train_end + int(total * 0.15)

train_ids = identities[:train_end]
val_ids = identities[train_end:val_end]
test_ids = identities[val_end:]

# Create split information
split_data = []

for person in train_ids:
    split_data.append([person, "Train"])

for person in val_ids:
    split_data.append([person, "Validation"])

for person in test_ids:
    split_data.append([person, "Test"])

split_df = pd.DataFrame(
    split_data,
    columns=["Person", "Split"]
)

# Add image counts
split_df = split_df.merge(
    df[["Person", "Image_Count"]],
    on="Person"
)

# Save split file
split_df.to_csv(
    output_path / "identity_splits.csv",
    index=False
)

# Save summary
summary = split_df.groupby("Split").agg(
    Identities=("Person", "count"),
    Images=("Image_Count", "sum")
)

summary.to_csv(
    output_path / "dataset_split_summary.csv"
)

# Display results
print("\n===== SPLIT SUMMARY =====")
print(summary)

print("\nTotal identities:", len(split_df))
print("Total images:", split_df["Image_Count"].sum())

print("\nFiles saved successfully!")
print("data/processed/identity_splits.csv")
print("data/processed/dataset_split_summary.csv")

print("\n===== PREPARATION COMPLETE =====")
