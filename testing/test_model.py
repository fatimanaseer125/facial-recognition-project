"""Test the saved model. No training happens in this script."""

import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from models.face_model import FaceEmbeddingModel
from preprocess import lfw_folder
from triplet_dataset import FaceDataset, people_in_split


MODEL = ROOT / "models" / "best_model.pth"
SPLIT = ROOT / "data" / "processed" / "identity_splits.csv"
OUT = ROOT / "results" / "testing"
SEED = 42
PAIRS = 3000


def check_split():
    table = pd.read_csv(SPLIT)
    train = set(table.loc[table.Split == "Train", "Person"])
    validation = set(table.loc[table.Split == "Validation", "Person"])
    test = set(table.loc[table.Split == "Test", "Person"])

    if train & test or validation & test or not test:
        raise ValueError("Test identities overlap another split or Test is empty.")

    print(f"Split OK: {len(train)} train, {len(validation)} validation, {len(test)} test.")


def load_model():
    if not MODEL.exists():
        raise FileNotFoundError(f"Copy the saved model to: {MODEL}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL, map_location=device, weights_only=True)

    model = FaceEmbeddingModel(checkpoint["embedding_size"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    threshold = float(checkpoint["threshold"])
    print(
        f"Loaded {checkpoint['mining_method']} model, "
        f"epoch {checkpoint['epoch']}; validation threshold={threshold:.4f}"
    )
    return model, checkpoint, threshold, device


def load_split(name, model, device):
    dataset = FaceDataset(name, train=False)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)

    outputs = []
    with torch.inference_mode():
        for images, _ in loader:
            outputs.append(model(images.to(device)).cpu())

    embeddings = torch.cat(outputs).numpy()

    # Keep image paths and identity names in the same order as FaceDataset.
    paths, names = [], []
    folder = lfw_folder()
    for person in people_in_split(name):
        person_paths = sorted((folder / person).glob("*.jpg"))
        if len(person_paths) >= 2:
            paths.extend(person_paths)
            names.extend([person] * len(person_paths))

    if len(paths) != len(dataset):
        raise ValueError(f"{name} paths do not match the loaded dataset.")

    print(f"{name}: {len(set(names))} identities, {len(paths)} images.")
    return dataset, embeddings, np.asarray(names), paths


def make_pairs(dataset):
    rng = random.Random(SEED)
    labels = list(dataset.people)
    first, second, same = [], [], []

    # 3,000 same-person pairs.
    for _ in range(PAIRS):
        person = rng.choice(labels)
        a, b = rng.sample(dataset.people[person], 2)
        first.append(a)
        second.append(b)
        same.append(1)

    # 3,000 different-person pairs.
    for _ in range(PAIRS):
        person_a, person_b = rng.sample(labels, 2)
        first.append(rng.choice(dataset.people[person_a]))
        second.append(rng.choice(dataset.people[person_b]))
        same.append(0)

    return np.array(first), np.array(second), np.array(same)


def verify(dataset, embeddings, paths, threshold):
    first, second, truth = make_pairs(dataset)
    distances = np.linalg.norm(embeddings[first] - embeddings[second], axis=1)
    predicted = distances <= threshold

    auc = roc_auc_score(truth, -distances)
    fpr, tpr, _ = roc_curve(truth, -distances)

    metrics = {
        "threshold": threshold,
        "threshold_source": "validation checkpoint",
        "accuracy": float(accuracy_score(truth, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predicted)),
        "roc_auc": float(auc),
        "same_person_pairs": PAIRS,
        "different_person_pairs": PAIRS,
    }
    (OUT / "verification_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "verification_roc.png", dpi=160)
    plt.close()

    plt.figure()
    plt.hist(distances[truth == 1], bins=40, alpha=0.6, label="Same person")
    plt.hist(distances[truth == 0], bins=40, alpha=0.6, label="Different people")
    plt.axvline(threshold, color="black", linestyle="--", label="Validation threshold")
    plt.xlabel("Embedding distance")
    plt.ylabel("Pair count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "distance_histogram.png", dpi=160)
    plt.close()

    # Save up to four correct and four wrong examples.
    rows = [(i, "Correct") for i in np.flatnonzero(predicted == truth)[:4]]
    rows += [(i, "Wrong") for i in np.flatnonzero(predicted != truth)[:4]]

    if rows:
        fig, axes = plt.subplots(len(rows), 2, figsize=(9, 3 * len(rows)), squeeze=False)
        for row, (pair, group) in enumerate(rows):
            actual = "same" if truth[pair] else "different"
            guess = "same" if predicted[pair] else "different"

            axes[row, 0].imshow(Image.open(paths[first[pair]]).convert("RGB"))
            axes[row, 1].imshow(Image.open(paths[second[pair]]).convert("RGB"))
            axes[row, 0].set_title(
                f"{group}: true={actual}, predicted={guess}, "
                f"distance={distances[pair]:.3f}",
                fontsize=8,
            )
            axes[row, 0].axis("off")
            axes[row, 1].axis("off")

        plt.tight_layout()
        plt.savefig(OUT / "verification_examples.png", dpi=160)
        plt.close()

    print("\nVerification:", metrics)


def make_gallery(dataset, embeddings, names):
    """Use three images to enrol some people; hold other people out as Unknown."""
    rng = random.Random(SEED)
    eligible = [
        label for label, indices in dataset.people.items()
        if len(indices) >= 4
    ]
    rng.shuffle(eligible)

    if not eligible:
        raise ValueError("No identity has four images for the gallery.")

    known = set(eligible[:max(1, len(eligible) // 2)])
    gallery, query_indices, truth = {}, [], []

    for label, indices in dataset.people.items():
        person = names[indices[0]]

        if label in known:
            gallery[person] = embeddings[indices[:3]]
            query_indices.extend(indices[3:])
            truth.extend([person] * len(indices[3:]))
        else:
            query_indices.extend(indices)
            truth.extend(["Unknown"] * len(indices))

    if "Unknown" not in truth:
        raise ValueError("Gallery has no Unknown queries.")

    return gallery, np.array(query_indices), np.array(truth)


def gallery_distances(gallery, queries, method):
    people = list(gallery)
    distances = []

    for person in people:
        enrolled = gallery[person]

        if method == "centroid":
            centre = enrolled.mean(axis=0)
            centre /= np.linalg.norm(centre) + 1e-12
            person_distance = np.linalg.norm(queries - centre, axis=1)
        else:  # nearest neighbour
            person_distance = np.linalg.norm(
                queries[:, None, :] - enrolled[None, :, :], axis=2
            ).min(axis=1)

        distances.append(person_distance)

    distances = np.asarray(distances)
    nearest = distances.argmin(axis=0)
    return np.array(people)[nearest], distances.min(axis=0)


def gallery_score(gallery, embeddings, indices, truth, method, limit):
    found, distances = gallery_distances(gallery, embeddings[indices], method)
    predicted = np.where(distances <= limit, found, "Unknown")

    known = truth != "Unknown"
    unknown = ~known
    known_accuracy = np.mean(predicted[known] == truth[known])
    unknown_recall = np.mean(predicted[unknown] == "Unknown")
    score = (known_accuracy + unknown_recall) / 2

    return score, known_accuracy, unknown_recall, predicted, distances


def choose_gallery_method(validation_set, embeddings, names):
    """Choose nearest-neighbour/centroid and Unknown limit on Validation only."""
    gallery, indices, truth = make_gallery(validation_set, embeddings, names)
    choices = []

    for method in ("nearest", "centroid"):
        for limit in np.arange(0.30, 1.60, 0.02):
            score, known_acc, unknown_recall, _, _ = gallery_score(
                gallery, embeddings, indices, truth, method, float(limit)
            )
            choices.append({
                "method": method,
                "unknown_limit": float(limit),
                "balanced_score": float(score),
                "known_accuracy": float(known_acc),
                "unknown_recall": float(unknown_recall),
            })

    pd.DataFrame(choices).to_csv(
        OUT / "identification_validation_choices.csv", index=False
    )
    best = max(choices, key=lambda item: item["balanced_score"])
    print(
        f"Validation selected {best['method']}, "
        f"Unknown limit={best['unknown_limit']:.2f}"
    )
    return best["method"], best["unknown_limit"]


def identify(test_set, embeddings, names, method, limit):
    gallery, indices, truth = make_gallery(test_set, embeddings, names)
    _, known_acc, unknown_recall, predicted, distances = gallery_score(
        gallery, embeddings, indices, truth, method, limit
    )

    pd.DataFrame({
        "image": indices,
        "true_result": truth,
        "predicted_result": predicted,
        "nearest_distance": distances,
    }).to_csv(OUT / "identification_results.csv", index=False)

    metrics = {
        "method": method,
        "gallery_identities": len(gallery),
        "known_queries": int(np.sum(truth != "Unknown")),
        "unknown_queries": int(np.sum(truth == "Unknown")),
        "known_accuracy": float(known_acc),
        "unknown_recall": float(unknown_recall),
        "overall_accuracy": float(np.mean(predicted == truth)),
        "unknown_limit_selected_on_validation": float(limit),
    }
    (OUT / "identification_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print("\nIdentification:", metrics)


def plot_embeddings(embeddings, names):
    points = PCA(n_components=2, random_state=SEED).fit_transform(embeddings)
    _, colors = np.unique(names, return_inverse=True)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(points[:, 0], points[:, 1], c=colors, cmap="turbo", s=12)
    plt.colorbar(scatter, label="Test identity index")
    plt.xlabel("PCA component 1")
    plt.ylabel("PCA component 2")
    plt.title("PCA of Test Face Embeddings")
    plt.tight_layout()
    plt.savefig(OUT / "embedding_pca.png", dpi=160)
    plt.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    check_split()
    model, checkpoint, threshold, device = load_model()

    validation, val_embeddings, val_names, _ = load_split(
        "Validation", model, device
    )
    test, test_embeddings, test_names, test_paths = load_split(
        "Test", model, device
    )

    # C2: verification metrics use the saved validation threshold.
    verify(test, test_embeddings, test_paths, threshold)

    # C3: choose identification method/Unknown limit on Validation,
    # then report the final result on Test.
    method, unknown_limit = choose_gallery_method(
        validation, val_embeddings, val_names
    )
    identify(test, test_embeddings, test_names, method, unknown_limit)

    # C4: PCA embedding plot.
    plot_embeddings(test_embeddings, test_names)

    print(f"\nAll outputs saved in: {OUT}")
    print(f"Model method: {checkpoint['mining_method']}")


if __name__ == "__main__":
    main()