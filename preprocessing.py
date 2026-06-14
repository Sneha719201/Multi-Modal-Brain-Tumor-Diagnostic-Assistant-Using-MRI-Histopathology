import numpy as np
from PIL import Image
import cv2
from .config import IMG_SIZE

def load_image_from_upload(uploaded_file):
    image = Image.open(uploaded_file).convert("RGB")
    return image

def preprocess_pil_image(image: Image.Image, img_size=IMG_SIZE):
    image = image.convert("RGB")
    image = image.resize(img_size)
    arr = np.array(image).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)

def pil_to_cv2(image: Image.Image):
    arr = np.array(image.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def image_stats(image: Image.Image):
    arr = np.array(image.convert("RGB"))
    resized = np.array(image.convert("RGB").resize(IMG_SIZE))
    return {
        "raw_shape": arr.shape,
        "raw_min": int(arr.min()),
        "raw_max": int(arr.max()),
        "raw_mean": float(arr.mean()),
        "raw_std": float(arr.std()),
        "pre_shape": resized.shape,
        "pre_min": int(resized.min()),
        "pre_max": int(resized.max()),
        "pre_mean": float(resized.mean()),
        "pre_std": float(resized.std()),
        "normalized_range": "0.0 to 1.0"
    }
