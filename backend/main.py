from contextlib import asynccontextmanager
from pathlib import Path
import json
import sys
import time

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile

# Find the project folders
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.pth"
GALLERY_PATH = ROOT / "models" / "face_gallery.json"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from models.face_model import FaceEmbeddingModel
from preprocess import crop_face, detect_faces


# Load saved face samples from the local gallery file
def load_gallery():
    if not GALLERY_PATH.exists():
        return {}

    with open(GALLERY_PATH, "r", encoding="utf-8") as file:
        data = json.load(file)

    return {
        name: [np.array(sample, dtype=np.float32) for sample in samples]
        for name, samples in data.items()
    }


# Save enrolled face samples to the local gallery file
def save_gallery(gallery):
    data = {
        name: [sample.tolist() for sample in samples]
        for name, samples in gallery.items()
    }

    with open(GALLERY_PATH, "w", encoding="utf-8") as file:
        json.dump(data, file)


# Load the model and saved gallery when the API starts
@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )

    model = FaceEmbeddingModel(checkpoint["embedding_size"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    app.state.model = model
    app.state.device = device
    app.state.threshold = float(checkpoint["threshold"])
    app.state.gallery = load_gallery()

    print(f"Model loaded. Saved people: {len(app.state.gallery)}")
    yield


app = FastAPI(title="Facial Recognition API", lifespan=lifespan)


# Check that the API and model are running
@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "model_loaded": True,
        "device": str(request.app.state.device),
        "embedding_size": request.app.state.model.fc.out_features,
        "people_in_gallery": len(request.app.state.gallery),
    }


# Read an uploaded image and convert it to RGB
def read_image(file: UploadFile):
    image_bytes = file.file.read()

    image = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image.",
        )

    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# Convert face crops into model embeddings
def make_embeddings(request: Request, face_crops):
    batch = np.stack(face_crops).astype(np.float32) / 255.0
    batch = (batch - 0.5) / 0.5

    tensor = torch.from_numpy(batch).permute(0, 3, 1, 2)
    tensor = tensor.to(request.app.state.device)

    with torch.inference_mode():
        embeddings = request.app.state.model(tensor)

    return embeddings.cpu().numpy()


# Enroll the largest detected face and save its embedding
@app.post("/enroll/image")
def enroll_image(
    request: Request,
    name: str = Form(...),
    file: UploadFile = File(...),
):
    name = name.strip()

    if not name:
        raise HTTPException(
            status_code=400,
            detail="Name cannot be empty.",
        )

    image = read_image(file)
    boxes = detect_faces(image)

    if not boxes:
        raise HTTPException(
            status_code=400,
            detail="No face detected. Please upload a clear face image.",
        )

    largest_box = max(boxes, key=lambda box: box[2] * box[3])
    face_crop = crop_face(image, largest_box)
    embedding = make_embeddings(request, [face_crop])[0]

    gallery = request.app.state.gallery
    gallery.setdefault(name, []).append(embedding)
    save_gallery(gallery)

    return {
        "message": "Person enrolled.",
        "name": name,
        "samples_for_person": len(gallery[name]),
        "people_in_gallery": len(gallery),
    }


# Detect and identify faces in an uploaded image
@app.post("/predict/image")
def predict_image(request: Request, file: UploadFile = File(...)):
    start_time = time.perf_counter()

    image = read_image(file)
    boxes = detect_faces(image)

    if not boxes:
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return {
            "filename": file.filename,
            "faces": [],
            "latency_ms": round(elapsed_ms, 2),
            "fps": round(1000 / elapsed_ms, 2) if elapsed_ms else 0,
        }

    face_crops = [crop_face(image, box) for box in boxes]
    embeddings = make_embeddings(request, face_crops)

    gallery = request.app.state.gallery
    threshold = request.app.state.threshold
    results = []

    for box, embedding in zip(boxes, embeddings):
        name = "Unknown"
        distance = None

        # Compare the face with every saved sample
        if gallery:
            nearest_name = None
            nearest_distance = float("inf")

            for person_name, saved_embeddings in gallery.items():
                distances = [
                    float(np.linalg.norm(embedding - saved_embedding))
                    for saved_embedding in saved_embeddings
                ]
                person_distance = min(distances)

                if person_distance < nearest_distance:
                    nearest_name = person_name
                    nearest_distance = person_distance

            distance = nearest_distance

            if distance <= threshold:
                name = nearest_name

        x, y, width, height = box

        results.append({
            "box": {
                "x": x,
                "y": y,
                "width": width,
                "height": height,
            },
            "name": name,
            "distance": round(distance, 4) if distance is not None else None,
        })

    elapsed_ms = (time.perf_counter() - start_time) * 1000

    return {
        "filename": file.filename,
        "faces": results,
        "latency_ms": round(elapsed_ms, 2),
        "fps": round(1000 / elapsed_ms, 2) if elapsed_ms else 0,
    }