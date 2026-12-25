"""Create or validate the identity-level LFW split used by the project."""

import argparse
import random
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
COUNTS_PATH = ROOT / "results" / "identity_image_counts.csv"
DATASET_PATH = ROOT / "data" / "raw" / "lfw"
OUTPUT_PATH = ROOT / "data" / "processed"
SPLIT_PATH = OUTPUT_PATH / "identity_splits.csv"
SUMMARY_PATH = OUTPUT_PATH / "dataset_split_summary.csv"
SPLITS = ("Train", "Validation", "Test")


def eligible_identities():
    if not COUNTS_PATH.is_file():
        raise FileNotFoundError(f"Run src/analyze_dataset.py first: {COUNTS_PATH}")

    counts = pd.read_csv(COUNTS_PATH)
    dataset_path = DATASET_PATH
    if not any((dataset_path / person).is_dir() for person in counts["Person"]):
        dataset_path = dataset_path / "lfw"

    counts = counts[counts["Image_Count"] >= 2].copy()
    counts = counts[counts["Person"].apply(lambda person: (dataset_path / person).is_dir())]
    counts["Image_Count"] = counts["Person"].apply(
        lambda person: len(list((dataset_path / person).glob("*.jpg")))
    )
    return counts[counts["Image_Count"] >= 2].copy()


def make_new_split(people, seed):
    identities = sorted(people)
    random.Random(seed).shuffle(identities)
    train_end = int(len(identities) * 0.70)
    val_end = train_end + int(len(identities) * 0.15)
    return pd.DataFrame(
        [(person, "Train") for person in identities[:train_end]]
        + [(person, "Validation") for person in identities[train_end:val_end]]
        + [(person, "Test") for person in identities[val_end:]],
        columns=["Person", "Split"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resplit",
        action="store_true",
        help="Replace the committed split with a new seeded split.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    eligible = eligible_identities()
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    if SPLIT_PATH.exists() and not args.resplit:
        split_df = pd.read_csv(SPLIT_PATH)
        if split_df["Person"].duplicated().any():
            raise ValueError("The saved split has duplicate identities")
        if not set(split_df["Split"]).issubset(SPLITS):
            raise ValueError("The saved split has an unknown split name")
        saved_people = set(split_df["Person"])
        current_people = set(eligible["Person"])
        if saved_people != current_people:
            raise ValueError(
                "The LFW identities do not match the committed split. "
                "Restore the training run's identity_splits.csv, or use --resplit "
                "only when you intentionally want a new experiment."
            )
        split_df = split_df[["Person", "Split"]].merge(
            eligible[["Person", "Image_Count"]], on="Person", how="left", validate="one_to_one"
        )
        print("Keeping the committed identity assignments.")
    else:
        split_df = make_new_split(eligible["Person"].tolist(), args.seed)
        split_df = split_df.merge(
            eligible[["Person", "Image_Count"]], on="Person", how="left", validate="one_to_one"
        )
        print(f"Created a new split with seed {args.seed}.")

    split_df.to_csv(SPLIT_PATH, index=False)
    summary = split_df.groupby("Split").agg(
        Identities=("Person", "count"), Images=("Image_Count", "sum")
    ).reindex(SPLITS)
    summary.to_csv(SUMMARY_PATH)

    print("\n===== SPLIT SUMMARY =====")
    print(summary)
    print(f"\nSaved {SPLIT_PATH.relative_to(ROOT)}")
    print(f"Saved {SUMMARY_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
