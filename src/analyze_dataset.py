
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Project paths
DATASET_PATH = Path("data/raw/lfw")
RESULTS_PATH = Path("results")

RESULTS_PATH.mkdir(exist_ok=True)

# Check dataset
if not DATASET_PATH.exists():
    raise FileNotFoundError("LFW dataset folder not found!")

# Collect image information
records = []

for person_folder in sorted(DATASET_PATH.iterdir()):
    if person_folder.is_dir():
        images = list(person_folder.glob("*.jpg"))

        records.append({
            "Person": person_folder.name,
            "Image_Count": len(images)
        })

# Create DataFrame
df = pd.DataFrame(records)

# Dataset statistics
total_people = len(df)
total_images = df["Image_Count"].sum()

print("===== LFW DATASET ANALYSIS =====")
print("Total identities:", total_people)
print("Total images:", total_images)
print("Average images per person:", round(df["Image_Count"].mean(), 2))
print("Maximum images per person:", df["Image_Count"].max())
print("Minimum images per person:", df["Image_Count"].min())

# Save complete statistics
df.to_csv(RESULTS_PATH / "identity_image_counts.csv", index=False)

# Top 15 identities
top_people = df.nlargest(15, "Image_Count")

plt.figure(figsize=(12, 6))
plt.bar(top_people["Person"], top_people["Image_Count"])
plt.title("Top 15 Identities by Image Count")
plt.xlabel("Person")
plt.ylabel("Number of Images")
plt.xticks(rotation=60, ha="right")
plt.tight_layout()

plt.savefig(RESULTS_PATH / "top_identities.png", dpi=300)
plt.close()

# Image distribution
plt.figure(figsize=(10, 6))
plt.hist(df["Image_Count"], bins=30)
plt.title("Distribution of Images per Identity")
plt.xlabel("Images per Person")
plt.ylabel("Number of People")
plt.tight_layout()

plt.savefig(RESULTS_PATH / "image_distribution.png", dpi=300)
plt.close()

print("\nAnalysis completed successfully!")
print("Results saved in:", RESULTS_PATH)
