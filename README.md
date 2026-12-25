# Facial Recognition Project

An individual ANN and Deep Learning lab project using LFW, a CNN embedding model, triplet loss, and PyTorch.

## Current status

- Dataset exploration and identity-level split are prepared.
- The earlier 40-epoch run is saved in the supplied training archive. Its semi-hard miner did not enforce the upper margin bound, so those mining results are reference output only.
- The semi-hard implementation is now corrected. Run the three mining methods again before treating Part A/B results as final.
- The separate test script, API, frontend, and full application are not complete yet.

## Dataset and split

Keep the LFW images out of GitHub. Place the extracted dataset in `data/raw/lfw/`, with one folder per identity. `data/processed/identity_splits.csv` is the identity assignment used for the corrected training run. The preparation script keeps this saved split by default and checks that the local LFW identities match it.

The inspected dataset has 13,233 valid 250 x 250 RGB images across 5,749 identities. The split used by the earlier run has 1,176 train identities, 252 validation identities, and 252 test identities.

## Install

Use Python 3.10 or newer. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or Colab, activate the environment using that platform's normal command. Colab also needs `opencv-python-headless` in place of `opencv-python`.

## Explore and prepare data

With LFW extracted to `data/raw/lfw/`:

```powershell
python src/analyze_dataset.py
python src/inspect_dataset.py
python src/plot_sizes.py
python src/prepare_dataset.py
```

The first three commands write dataset summaries and plots under `results/`. The final command preserves the committed identity assignments. Use `--resplit` only when you deliberately want a different experiment split.

## Train

Run this on a GPU runtime for practical training time:

```powershell
python src/train_model.py --epochs 40
```

The run compares easy, semi-hard, and hard mining. Semi-hard now selects negatives only when `d(a,p) < d(a,n) < d(a,p) + margin`. A method skips a batch when that batch has no negative of its requested type. Hard mining uses a five-epoch semi-hard warm-up in the 40-epoch run.

Training writes histories, a comparison table, plot, and configuration under `results/mining_comparison/`; the selected checkpoint goes to `models/best_model.pth`, with per-method checkpoints under `models/mining_comparison/`.

## Settings

- The model uses a 128-dimensional L2-normalized embedding. This is a compact baseline choice; no embedding-size sweep has been run, so it is not claimed to be optimal.
- The triplet margin is 0.2. For unit-length embeddings, this asks the negative distance to be at least 0.2 greater than the positive distance. No margin sweep has been run, so 0.2 is a documented baseline choice.
- Faces are cropped to 112 x 112 with a 10% crop margin and normalized with mean and standard deviation `[0.5, 0.5, 0.5]`.
- The verification threshold is selected on validation pairs and stored in the selected model checkpoint. Keep that threshold with the model when testing it later.

## Next project part

Create a separate script under `testing/` that loads `models/best_model.pth` and evaluates the held-out `Test` identities. It should report verification accuracy, ROC curve, AUC, and the chosen distance threshold; build a known-person gallery and return `Unknown` for a non-match; and save embedding and same/different distance plots. Do not use the Test identities for training or threshold selection.

The project requirements also include a FastAPI backend, an HTML/JavaScript/CSS frontend, end-to-end demo instructions, GitHub commit history, and the self-evaluation form. Those parts are still to do.
