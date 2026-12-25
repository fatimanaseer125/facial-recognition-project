import argparse
import copy
import json
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader

from preprocess import ROOT, IMAGE_SIZE, CROP_MARGIN
sys.path.append(str(ROOT))
from models.face_model import FaceEmbeddingModel
from triplet_dataset import FaceDataset, TripletDataset, IdentityBatchSampler
from triplet_loss import TripletLoss

P, K = 16, 4
LEARNING_RATE = 0.0003
MARGIN = 0.2
EMBEDDING_SIZE = 128
WARMUP = 5          # hard mining starts with semi-hard epochs, otherwise it collapses
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "mining_comparison"
CHECKPOINTS = ROOT / "models" / "mining_comparison"


def mine_triplets(embeddings, labels, method, margin=MARGIN):
    """Mine valid triplets from one identity-balanced batch.

    Semi-hard negatives satisfy d(a,p) < d(a,n) < d(a,p) + margin.
    Easy negatives satisfy d(a,n) >= d(a,p) + margin. Pairs without a
    negative of the requested type are omitted.
    """
    with torch.no_grad():
        distances = torch.cdist(embeddings, embeddings)
        same = labels[:, None] == labels[None, :]
        anchors, positives = torch.where(same & ~torch.eye(len(labels), dtype=torch.bool, device=labels.device))
        d_ap = distances[anchors, positives][:, None]
        d_an = distances[anchors]
        negative = ~same[anchors]
        inf = float("inf")
        if method == "easy":
            eligible = negative & (d_an >= d_ap + margin)
            valid = eligible.any(dim=1)
            anchors, positives = anchors[valid], positives[valid]
            chosen = d_an[valid].masked_fill(~eligible[valid], -inf).argmax(1)
        elif method == "semi-hard":
            eligible = negative & (d_an > d_ap) & (d_an < d_ap + margin)
            valid = eligible.any(dim=1)
            anchors, positives = anchors[valid], positives[valid]
            chosen = d_an[valid].masked_fill(~eligible[valid], inf).argmin(1)
        elif method == "hard":
            chosen = d_an.masked_fill(~negative, inf).argmin(1)
        else:
            raise ValueError(f"Unknown mining method: {method}")
    return embeddings[anchors], embeddings[positives], embeddings[chosen]


def make_pairs(dataset, count=3000, seed=42):
    """Equal numbers of same-person and different-person pairs."""
    rng = random.Random(seed)
    first, second = [], []
    for i in range(count * 2):
        if i < count:
            a, b = rng.sample(dataset.people[rng.choice(list(dataset.people))], 2)
        else:
            x, y = rng.sample(list(dataset.people), 2)
            a, b = rng.choice(dataset.people[x]), rng.choice(dataset.people[y])
        first.append(a)
        second.append(b)
    return first, second, np.array([1] * count + [0] * count)


@torch.no_grad()
def validate(model, dataset, triplet_loader, pairs, criterion):
    model.eval()
    loss = sum(criterion(*[model(x.to(DEVICE)) for x in batch]).item()
               for batch in triplet_loader) / len(triplet_loader)
    emb = torch.cat([model(images.to(DEVICE)) for images, _ in DataLoader(dataset, 128)])
    first, second, same = pairs
    distance = (emb[first] - emb[second]).norm(dim=1).cpu().numpy()
    auc = roc_auc_score(same, -distance)
    fpr, tpr, thresholds = roc_curve(same, -distance)
    accuracy = (tpr + 1 - fpr) / 2
    best = accuracy.argmax()
    return loss, auc, float(accuracy[best]), float(-thresholds[best])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--methods", nargs="+", choices=["easy", "semi-hard", "hard"],
                        default=["easy", "semi-hard", "hard"])
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    warmup_epochs = min(WARMUP, args.epochs // 8)
    RESULTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)

    train_set = FaceDataset("Train", train=True)
    val_set = FaceDataset("Validation")
    train_loader = DataLoader(train_set, batch_sampler=IdentityBatchSampler(train_set, P, K), num_workers=2)
    triplet_loader = DataLoader(TripletDataset(val_set), batch_size=64)
    pairs = make_pairs(val_set)
    criterion = TripletLoss(MARGIN)

    histories, summary = {}, []
    best_overall_auc = -1.0
    best_overall_checkpoint = None
    for method in args.methods:
        random.seed(42)
        torch.manual_seed(42)
        model = FaceEmbeddingModel(EMBEDDING_SIZE).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
        history = []
        best_auc = -1.0
        best_checkpoint = None
        for epoch in range(1, args.epochs + 1):
            train_loader.batch_sampler.set_epoch(epoch)
            start = time.time()
            current = "semi-hard" if method == "hard" and epoch <= warmup_epochs else method
            model.train()
            total = 0
            active_batches = 0
            skipped_batches = 0
            mined_triplets = 0
            for images, labels in train_loader:
                embeddings = model(images.to(DEVICE))
                triplets = mine_triplets(embeddings, labels.to(DEVICE), current, MARGIN)
                if triplets[0].shape[0] == 0:
                    skipped_batches += 1
                    continue
                loss = criterion(*triplets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item()
                active_batches += 1
                mined_triplets += triplets[0].shape[0]
            if active_batches == 0:
                raise RuntimeError(
                    f"{method} mining found no usable triplets in epoch {epoch}. "
                    "Check the batch composition or use a larger margin."
                )
            scheduler.step()
            val_loss, auc, accuracy, threshold = validate(model, val_set, triplet_loader, pairs, criterion)
            val_loss, auc, accuracy, threshold = map(float, (val_loss, auc, accuracy, threshold))
            history.append({"epoch": epoch, "train_loss": total / active_batches,
                            "val_loss": val_loss, "val_auc": auc, "val_accuracy": accuracy,
                            "val_threshold": threshold, "mined_triplets": mined_triplets,
                            "skipped_batches": skipped_batches})
            print(f"{method} {epoch}/{args.epochs} train {history[-1]['train_loss']:.4f} "
                  f"val {val_loss:.4f} AUC {auc:.4f} acc {accuracy:.4f} "
                  f"triplets {mined_triplets} skipped {skipped_batches} "
                  f"({time.time() - start:.0f}s)", flush=True)

            checkpoint = {"model_state_dict": model.state_dict(), "embedding_size": EMBEDDING_SIZE,
                          "image_size": IMAGE_SIZE, "crop_margin": CROP_MARGIN, "mean": [0.5] * 3,
                          "std": [0.5] * 3, "threshold": threshold, "mining_method": method,
                          "epoch": epoch, "val_auc": auc, "val_balanced_accuracy": accuracy,
                          "threshold": threshold,
                          "margin": MARGIN, "identities_per_batch": P,
                          "images_per_identity": K, "learning_rate": LEARNING_RATE,
                          "hard_warmup_epochs": warmup_epochs, "epochs_requested": args.epochs}
            if auc > best_auc:
                best_auc = auc
                best_checkpoint = copy.deepcopy(checkpoint)
            if auc > best_overall_auc:
                best_overall_auc = auc
                best_overall_checkpoint = copy.deepcopy(checkpoint)

        histories[method] = pd.DataFrame(history)
        histories[method].to_csv(RESULTS / f"{method}_training_history.csv", index=False)
        torch.save(best_checkpoint, CHECKPOINTS / f"{method}_best_model.pth")
        summary.append(max(history, key=lambda h: h["val_auc"]) | {"method": method})

    summary_df = pd.DataFrame(summary).sort_values("val_auc", ascending=False)
    summary_df.to_csv(RESULTS / "mining_comparison_summary.csv", index=False)
    if best_overall_checkpoint is not None:
        torch.save(best_overall_checkpoint, MODELS / "best_model.pth")
    figure, axes = plt.subplots(1, 3, figsize=(16, 4))
    for axis, key in zip(axes, ["train_loss", "val_loss", "val_auc"]):
        for method, history in histories.items():
            axis.plot(history["epoch"], history[key], label=method)
        axis.set_title(key)
        axis.set_xlabel("epoch")
        axis.legend()
    figure.tight_layout()
    figure.savefig(RESULTS / "mining_comparison.png", dpi=150)
    selected = summary_df.iloc[0].to_dict()
    config = {"P": P, "K": K, "epochs": args.epochs, "learning_rate": LEARNING_RATE,
              "margin": MARGIN, "embedding_size": EMBEDDING_SIZE, "hard_warmup_epochs": warmup_epochs,
              "image_size": IMAGE_SIZE, "crop_margin": CROP_MARGIN,
              "normalization_mean": [0.5] * 3, "normalization_std": [0.5] * 3,
              "selection_metric": "validation ROC AUC", "methods": args.methods, "device": DEVICE,
              "validation_pairs": 3000, "validation_triplets": len(triplet_loader.dataset),
              "train_identities": len(train_set.people), "validation_identities": len(val_set.people),
              "selected_method": selected["method"], "selected_epoch": int(selected["epoch"]),
              "selected_validation_auc": float(selected["val_auc"]),
              "selected_threshold": float(selected["val_threshold"])}
    (RESULTS / "training_config.json").write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
