# Face Recognition on LFW

ANN and Deep Learning lab semester project (individual), Institute of Space Technology.

## Project summary

The system recognises faces in a photo, a video file or a laptop webcam. A CNN that I train from scratch in PyTorch turns each face into a 128-number embedding. Training uses triplet loss with shared weights (a Siamese setup). FastAPI serves the model, and a web page draws boxes and names. No pretrained face recognition model is used. OpenCV only finds and crops faces.

## Folder structure

```
backend/        FastAPI server (main.py)
frontend/       web page (HTML, JavaScript, CSS)
models/         network definition and saved weights
src/            data analysis, preprocessing and training
testing/        separate testing script
notebooks/      Colab training notebook
data/processed/ identity split files
results/        plots, training history and test results
```

The LFW images are not in the repository. Put them in `data/raw/lfw/`, one folder per person.

## Install

Python 3.10 or newer. In PowerShell, from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Explore and prepare the data

```powershell
python src/analyze_dataset.py
python src/inspect_dataset.py
python src/plot_sizes.py
python src/prepare_dataset.py
```

LFW has 5,749 people and 13,233 images, all 250 x 250. The number of images per person runs from 1 to 530, so the classes are very unbalanced.

| Split | People | Images |
|---|---|---|
| Train | 1,176 | 6,886 |
| Validation | 252 | 1,218 |
| Test | 252 | 1,060 |

Only people with at least two images are used. No person appears in two splits.

## Train

Training was run on a Colab T4 GPU. The notebook is `notebooks/train_colab.ipynb`: choose a GPU runtime, put `lfw.tgz` in your Drive folder `facial-recognition-project`, and run the cells from top to bottom.

```
python src/train_model.py --epochs 40
```

Settings:

- Input: face crop of 112 x 112, 10% margin, normalised with mean and standard deviation 0.5.
- Batches: 16 people with 4 images each.
- Embedding size 128, L2 normalised. It keeps the gallery small and quick to compare.
- Margin 0.2. A different person must be at least 0.2 farther away than the same person.

Both values are common baselines from the FaceNet paper. I did not compare other sizes or margins.

## Test

```
python testing/test_model.py
```

The script loads the saved model, contains no training code, and writes its output to `results/testing/`.

## Run the app

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8001
```

Open http://127.0.0.1:8001/ and allow camera access. The page loads some libraries and fonts from the internet. API documentation is at `/docs`.

1. Open People and add your name with several clear photos.
2. Use Photo, Video or Webcam to recognise faces.
3. For video and webcam, choose whether the model runs on every 2nd, 3rd or 4th frame.

Enrolled faces are saved in `models/face_gallery.json`, which is not pushed to GitHub.

## Results

### Triplet mining (validation people)

| Mining | Best AUC | Accuracy | Best epoch |
|---|---|---|---|
| Semi-hard | 0.967 | 0.907 | 40 |
| Hard | 0.966 | 0.911 | 40 |
| Easy | 0.625 | 0.598 | 15 |

Semi-hard was saved because it had the highest validation AUC, only slightly above hard. Easy mining picks negatives that are already far away, so its training loss drops to zero and the model stops learning. Hard mining starts with 5 semi-hard epochs to avoid collapse.

Curves: `results/mining_comparison/mining_comparison.png`

### Verification (test people)

Accuracy 90.3% and ROC AUC 0.968 on 3,000 same-person and 3,000 different-person pairs. The distance threshold, 1.025, was chosen on validation pairs.

### Identification (test people)

Nearest neighbour and class centroid were compared on validation people. Centroid scored better, with an Unknown limit of 0.72.

| Measure | Result |
|---|---|
| Known people named correctly | 51.1% |
| Unknown people rejected | 78.2% |

Identification is much weaker than verification. Each known person had only 3 gallery photos.

The web app currently uses nearest neighbour with the 1.025 threshold, which differs from the test script. Unknown faces can be given a name more often in the app, so check the threshold with your own photos before relying on it.
