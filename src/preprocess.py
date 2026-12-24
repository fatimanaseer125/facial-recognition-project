"""Face detection and cropping. Used by training, testing and the API, so all three see the same input."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_SIZE = 112
CROP_MARGIN = 0.1
ROOT = Path(__file__).resolve().parent.parent

detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_faces(image):
    """image: RGB numpy array. Returns a list of (x, y, w, h)."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return [tuple(int(v) for v in face) for face in faces]


def crop_face(image, box):
    x, y, w, h = box
    dx, dy = int(w * CROP_MARGIN), int(h * CROP_MARGIN)
    crop = image[max(y - dy, 0):y + h + dy, max(x - dx, 0):x + w + dx]
    return cv2.resize(crop, (IMAGE_SIZE, IMAGE_SIZE))


def load_lfw_face(path):
    """LFW faces are centred, so take the detection nearest the centre, else a centre crop."""
    image = np.array(Image.open(path).convert("RGB"))
    height, width = image.shape[:2]
    faces = detect_faces(image)
    if faces:
        box = min(faces, key=lambda f: abs(f[0] + f[2] / 2 - width / 2) + abs(f[1] + f[3] / 2 - height / 2))
    else:
        side = int(min(height, width) * 0.5)
        box = ((width - side) // 2, (height - side) // 2, side, side)
    return crop_face(image, box)


def lfw_folder():
    folder = ROOT / "data" / "raw" / "lfw"
    return folder / "lfw" if (folder / "lfw").is_dir() else folder
