import os
import numpy as np
import tensorflow as tf
from .config import MRI_MODEL_PATH, BIOPSY_MODEL_PATH, MRI_CLASSES, BIOPSY_CLASSES
from .preprocessing import preprocess_pil_image

def load_model_if_available(path):
    if os.path.exists(path):
        return tf.keras.models.load_model(path)
    return None

def _demo_prediction(image, classes):
    """
    Demo prediction used when trained model is not available.
    This keeps the GitHub project runnable for reviewers.
    Replace with trained .keras model for real predictions.
    """
    arr = np.array(image.convert("RGB").resize((224, 224))).astype("float32")
    mean_val = arr.mean()
    std_val = arr.std()

    scores = np.ones(len(classes), dtype=np.float32) * 0.1
    idx = int((mean_val + std_val)) % len(classes)
    scores[idx] = 0.7
    scores = scores / scores.sum()
    return scores

def predict_mri(image):
    model = load_model_if_available(MRI_MODEL_PATH)
    if model is None:
        probs = _demo_prediction(image, MRI_CLASSES)
    else:
        x = preprocess_pil_image(image)
        probs = model.predict(x, verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    return {
        "class": MRI_CLASSES[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {MRI_CLASSES[i]: float(probs[i]) for i in range(len(MRI_CLASSES))}
    }

def predict_biopsy(image):
    model = load_model_if_available(BIOPSY_MODEL_PATH)
    if model is None:
        probs = _demo_prediction(image, BIOPSY_CLASSES)
    else:
        x = preprocess_pil_image(image)
        probs = model.predict(x, verbose=0)[0]

    pred_idx = int(np.argmax(probs))
    return {
        "class": BIOPSY_CLASSES[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {BIOPSY_CLASSES[i]: float(probs[i]) for i in range(len(BIOPSY_CLASSES))}
    }
