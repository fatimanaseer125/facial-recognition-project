
from pathlib import Path
from PIL import Image
import pandas as pd

# Dataset location
DATASET_PATH = Path("data/raw/lfw")

# Store image information
image_data = []

total_images = 0
bad_images = 0

print("Starting dataset inspection...")

# Check all identity folders
for person_folder in DATASET_PATH.iterdir():

    if not person_folder.is_dir():
        continue

    for image_path in person_folder.glob("*"):

        if image_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue

        total_images += 1

        try:
            with Image.open(image_path) as img:
                img.verify()

            with Image.open(image_path) as img:
                width, height = img.size
                channels = len(img.getbands())

            image_data.append({
                "Person": person_folder.name,
                "Image": image_path.name,
                "Width": width,
                "Height": height,
                "Channels": channels
            })

        except Exception:
            bad_images += 1

# Create report
df = pd.DataFrame(image_data)

Path("results").mkdir(exist_ok=True)

df.to_csv("results/image_quality_report.csv", index=False)

print("\n===== DATASET INSPECTION =====")
print("Total images:", total_images)
print("Valid images:", len(df))
print("Corrupted images:", bad_images)

if not df.empty:
    print("Image dimensions:")
    print(df[["Width", "Height"]].describe())

    print("\nChannel distribution:")
    print(df["Channels"].value_counts())

print("\nReport saved in results/image_quality_report.csv")
