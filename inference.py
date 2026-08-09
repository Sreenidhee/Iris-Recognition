"""
Iris Recognition Inference.
Predict the identity of a single iris image.

Usage:
    python inference.py --image path/to/iris.jpg
    python inference.py --image path/to/iris.jpg --model_dir ./models --top_k 5
"""

import argparse
import pickle
import logging

import cv2
import numpy as np
import torch

from features.gabor_extractor import GaborParams, extract_features_batch
from models.dbn import DBN

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_artifacts(model_dir: str, input_dim: int, n_classes: int, hidden_layers, device: str):
    dbn = DBN(layer_sizes=[input_dim] + hidden_layers, n_classes=n_classes)
    dbn.load_state_dict(torch.load(f"{model_dir}/best_dbn.pt", map_location=device))
    dbn.to(device).eval()

    with open(f"{model_dir}/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(f"{model_dir}/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)
    return dbn, scaler, le


def predict_identity(image_path: str, model_dir: str, top_k: int = 3, hidden_layers=None):
    if hidden_layers is None:
        hidden_layers = [512, 256, 128]

    device = "cuda" if torch.cuda.is_available() else "cpu"

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    features = extract_features_batch([img])  # (1, feature_dim)

    with open(f"{model_dir}/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(f"{model_dir}/label_encoder.pkl", "rb") as f:
        le = pickle.load(f)

    n_classes = len(le.classes_)
    input_dim = features.shape[1]

    dbn, scaler, le = load_artifacts(model_dir, input_dim, n_classes, hidden_layers, device)

    X = scaler.transform(features)
    proba = dbn.predict_proba(X, device=device)[0]

    top_indices = np.argsort(proba)[::-1][:top_k]
    results = [
        {"rank": i + 1, "subject": le.classes_[idx], "confidence": round(float(proba[idx]), 4)}
        for i, idx in enumerate(top_indices)
    ]

    logger.info(f"\n── Prediction for {image_path} ──")
    for r in results:
        logger.info(f"  #{r['rank']} {r['subject']:20s}  confidence: {r['confidence']:.4f}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to iris image")
    parser.add_argument("--model_dir", default="./models")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--hidden_layers", type=int, nargs="+", default=[512, 256, 128])
    args = parser.parse_args()
    predict_identity(args.image, args.model_dir, args.top_k, args.hidden_layers)
