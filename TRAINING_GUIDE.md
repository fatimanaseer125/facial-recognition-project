# Training checklist

This guide covers the project through model training. It does not claim that training has completed.

## Why these settings

- **Exploration:** the local LFW copy has 5,749 identities and 13,233 valid images. Images are all 250×250 RGB; identities range from 1 to 530 images, so the raw set is strongly imbalanced. The image-count and size plots are `results/top_identities.png`, `results/image_distribution.png`, and `results/image_sizes.png`.
- **Triplets:** each identity needs at least two images. `prepare_dataset.py` now puts every eligible identity into one fixed 70/15/15 train/validation/test split. The test identities stay out of training and validation.
- **Current split:** 1,176 train identities / 6,702 images; 252 validation / 1,360 images; 252 test / 1,102 images. These counts come from the checked local dataset and are saved in `data/processed/dataset_split_summary.csv`.
- **Embedding size: 128.** This is a compact vector for the project’s scratch-built CNN: small enough to save and compare efficiently, with enough dimensions to represent identity variation. Treat it as a baseline choice, not a measured optimum.
- **Triplet margin: 0.2.** With L2-normalized embeddings, this asks the negative to be at least 0.2 farther from the anchor than the positive. It is a conservative starting point after the earlier hard-mining collapse; compare methods using validation ROC AUC and balanced accuracy, then discuss the observed curves.
- **Batches:** P=16 identities and K=4 images per identity gives each batch positive and negative candidates for mining. Some identities have fewer than four images, so the sampler repeats an image and applies training augmentation.
- **Hard mining warm-up:** the hard run starts with five semi-hard epochs, then switches to hard negatives to reduce the chance that the run stalls at the margin.

## Prepare and run

From the repository root, with the LFW folders under `data/raw/lfw`:

```powershell
python src/analyze_dataset.py
python src/inspect_dataset.py
python src/plot_sizes.py
python src/prepare_dataset.py
python src/train_model.py --epochs 40
```

For Colab, package and upload the dataset archive first:

```powershell
tar -czf lfw.tgz -C data/raw lfw
```

Upload `lfw.tgz` to `MyDrive/facial-recognition-project/lfw.tgz`. The notebook checks this path before extracting it.

For a quick pipeline check before the full comparison:

```powershell
python src/train_model.py --epochs 1 --methods semi-hard
```

That quick run writes outputs too. Run the full command afterward so the final comparison contains all three methods.

## Check the training result

Training writes one best checkpoint per mining method under `models/mining_comparison/`, the top validation-AUC model to `models/best_model.pth`, and histories, a comparison CSV, a plot, and settings under `results/mining_comparison/`.

Before calling the training phase complete, confirm:

1. All three runs finish without errors and their train/validation losses and validation ROC AUC are recorded.
2. The comparison plot and CSV include easy, semi-hard, and hard mining.
3. `training_config.json` and the selected checkpoint include the preprocessing, margin, embedding size, threshold, and mining method.
4. Explain the result from the curves and validation metrics. Do not claim the model learned well based on training loss alone.

The separate test script, API, frontend, integration, README, submission, and self-evaluation are later project parts and are outside this training checklist.
