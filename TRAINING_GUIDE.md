# Corrected training run

The earlier training archive has 40 epochs for all three miners, but its semi-hard method did not apply the upper margin bound. Keep it as an old run only. The code is corrected; run this guide to get the final Part A/B comparison.

## Why these settings

- LFW has 5,749 identities and 13,233 valid 250 x 250 RGB images. Identity image counts range from 1 to 530, so the dataset is imbalanced. Plots are in `results/`.
- The saved identity split has 1,176 train identities, 252 validation identities, and 252 test identities. Validation and test identities are distinct from training identities. Keep this committed split for the corrected run.
- The CNN produces a 128D L2-normalized embedding. 128D is a compact starting point for saving and comparing vectors; no dimension sweep was performed.
- Margin 0.2 means an active triplet asks the negative distance to be at least 0.2 more than the positive distance. With normalized embeddings, distances lie between 0 and 2. No margin sweep was performed.
- P=16 identities and K=4 images per identity give batches with positive and negative examples. Identities with fewer than four images are sampled with replacement and receive training augmentation.
- In the 40-epoch run, hard mining uses five semi-hard warm-up epochs. Semi-hard candidates must satisfy `d_ap < d_an < d_ap + margin`; batches with no valid candidates are skipped and counted.

## Run in Colab

1. Open `notebooks/train_colab.ipynb` from the current GitHub `main` branch.
2. Select a GPU runtime. The notebook prints whether CUDA is available.
3. Mount Drive and upload `lfw.tgz` to `MyDrive/facial-recognition-project/lfw.tgz`. Make it from your local extracted LFW folder with:

   ```powershell
   tar -czf lfw.tgz -C data/raw lfw
   ```

4. Run notebook cells from top to bottom. It checks/extracts LFW, refreshes analysis, preserves the committed split, and runs a one-epoch semi-hard smoke check.
5. Run the 40-epoch command after the smoke check:

   ```text
   python src/train_model.py --epochs 40
   ```

6. Let the final notebook cell save `data/processed`, `models`, and `results` to a new timestamped Drive folder. Keep that folder as the corrected run; don't mix it with the earlier output ZIP.

## Check the corrected run

Confirm that the summary contains exactly `easy`, `semi-hard`, and `hard`; the three history CSV files have 40 rows; and the plot shows train loss, validation loss, and validation ROC AUC. Each history also records validation accuracy, threshold, number of mined triplets, and skipped batches.

The summary selects the model with the highest validation ROC AUC. Its checkpoint stores the model weights, preprocessing, threshold, mining method, epoch, and training settings. Do not report the older archive's metrics as results from the corrected miner.

After this run is saved, Part C is the next task: build a separate test script using the untouched `Test` identities. Don't use those identities to train or choose the threshold.
