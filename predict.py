"""
predict.py
----------
Loads the trained model and predicts the character of one image.
Used by app.py (Streamlit) and can also be run from the command line:

    python predict.py path/to/image.png
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np

from preprocessing import (
    HOG_PARAMS,
    IMAGE_SIZE,
    ImageProcessingError,
    expected_feature_length,
    image_to_features,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "hog_svm_model.joblib"
MAPPING_PATH = BASE_DIR / "models" / "class_mapping.json"


class ModelError(Exception):
    """Raised when the model is missing or unusable. Message is user-friendly."""


def load_model():
    """Load the trained model and class mapping. Returns a dictionary."""
    if not MODEL_PATH.exists() or not MAPPING_PATH.exists():
        raise ModelError(
            "The model is not trained yet. Download the dataset into the "
            "'dataset' folder and run:  python train.py"
        )
    try:
        model = joblib.load(MODEL_PATH)
        with open(MAPPING_PATH, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        classes = mapping["classes"]
    except Exception:
        raise ModelError(
            "The model files could not be loaded (they may be damaged or "
            "made with a different scikit-learn version). Please run "
            "'python train.py' again."
        )

    # Check that the saved model matches the current preprocessing / HOG code
    same_hog = mapping.get("hog_params") == json.loads(json.dumps(HOG_PARAMS))
    same_size = mapping.get("image_size") == IMAGE_SIZE
    n_features = getattr(model, "coef_", np.zeros((1, 0))).shape[1]
    if not (same_hog and same_size and n_features == expected_feature_length()):
        raise ModelError(
            "HOG settings of the saved model do not match the current code. "
            "Please run 'python train.py' again."
        )
    if len(model.classes_) != len(classes):
        raise ModelError(
            "The class list does not match the model. Please run "
            "'python train.py' again."
        )
    return {"model": model, "classes": classes}


def predict_image(source, bundle, top_k=3):
    """
    Predict the character in `source` (path, uploaded file, PIL image or
    numpy array). Returns a dictionary with the best guess and top-k guesses.
    Raises ImageProcessingError / ModelError with friendly messages.
    """
    features = image_to_features(source)          # preprocessing + HOG
    model, classes = bundle["model"], bundle["classes"]

    if features.shape[0] != model.coef_.shape[1]:
        raise ModelError("HOG feature mismatch. Please run 'python train.py' again.")

    try:
        scores = model.decision_function(features.reshape(1, -1))[0]
    except Exception:
        raise ModelError("Prediction failed. Please retrain the model with 'python train.py'.")

    order = np.argsort(scores)[::-1][:top_k]
    top = []
    for i in order:
        info = classes[int(model.classes_[i])]
        top.append({
            "character": info["character"],
            "name": info["name"],
            "folder": info["folder"],
            "score": float(scores[i]),
        })
    best = top[0]
    return {
        "character": best["character"],
        "name": best["name"],
        "folder": best["folder"],
        "top": top,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py path/to/image.png")
        sys.exit(1)
    try:
        result = predict_image(sys.argv[1], load_model())
        print("Predicted class :", result["folder"])
        print("Romanised name  :", result["name"])
        print("Character       :", result["character"])
    except (ModelError, ImageProcessingError) as error:
        print("Error:", error)
        sys.exit(1)
