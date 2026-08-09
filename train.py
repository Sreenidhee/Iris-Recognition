"""
Iris Recognition DBN — Full Training Pipeline.
Trains on CASIA-Iris-Thousand or any iris dataset structured as:
    data/
      raw/
        subject_001/
          001.jpg
          002.jpg
        subject_002/
          ...

Steps:
  1. Load and preprocess images
  2. Extract Gabor filter features
  3. Greedy RBM pre-training
  4. Supervised fine-tuning
  5. Evaluation with full metrics
"""

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from features.gabor_extractor import GaborFilterBank, GaborParams, IrisPreprocessor, extract_features_batch
from models.dbn import DBN
from scripts.evaluate import evaluate_model
from scripts.data_loader import load_iris_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    # ── 1. Load data ─────────────────────────────────────────────────────────
    logger.info(f"Loading iris dataset from {args.data_dir}...")
    images, labels = load_iris_dataset(args.data_dir, max_per_class=args.max_per_class)
    logger.info(f"Loaded {len(images)} images across {len(set(labels))} subjects")

    # ── 2. Feature extraction ─────────────────────────────────────────────────
    logger.info("Extracting Gabor features...")
    gabor_params = GaborParams(
        num_orientations=args.gabor_orientations,
        num_frequencies=args.gabor_frequencies,
    )
    X = extract_features_batch(images, gabor_params)
    logger.info(f"Feature matrix shape: {X.shape}")

    le = LabelEncoder()
    y = le.fit_transform(labels)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # ── 3. Split ─────────────────────────────────────────────────────────────
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.15, stratify=y_trainval, random_state=42
    )
    logger.info(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # ── 4. Build DBN ─────────────────────────────────────────────────────────
    input_dim = X_train.shape[1]
    n_classes = len(le.classes_)
    layer_sizes = [input_dim] + args.hidden_layers
    logger.info(f"DBN architecture: {layer_sizes} → {n_classes} classes")

    dbn = DBN(layer_sizes=layer_sizes, n_classes=n_classes, dropout=args.dropout)

    # ── 5. Pre-train ─────────────────────────────────────────────────────────
    if not args.skip_pretrain:
        dbn.pretrain(
            X_train,
            epochs_per_layer=args.pretrain_epochs,
            batch_size=args.batch_size,
            lr=args.pretrain_lr,
            device=device,
        )

    # ── 6. Fine-tune ─────────────────────────────────────────────────────────
    logger.info("\nFine-tuning...")
    history = dbn.fine_tune(
        X_train, y_train,
        X_val, y_val,
        epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        lr=args.finetune_lr,
        device=device,
    )

    # ── 7. Evaluate ──────────────────────────────────────────────────────────
    logger.info("\nLoading best checkpoint for evaluation...")
    dbn.load_state_dict(torch.load("models/best_dbn.pt", map_location=device))

    metrics = evaluate_model(dbn, X_test, y_test, le.classes_, device=device)

    logger.info("\n── Test Results ────────────────────────────────")
    for k, v in metrics.items():
        if isinstance(v, float):
            logger.info(f"  {k:20s}: {v:.4f}")

    results = {
        "metrics": metrics,
        "architecture": {"layer_sizes": layer_sizes, "n_classes": n_classes},
        "gabor": {"orientations": args.gabor_orientations, "frequencies": args.gabor_frequencies},
        "training_history": history,
    }
    with open("results/train_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("Results saved to results/train_results.json")

    import pickle
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("models/label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)
    logger.info("Scaler and label encoder saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./data/raw", help="Root dir of iris dataset")
    parser.add_argument("--max_per_class", type=int, default=None, help="Max images per subject")
    parser.add_argument("--hidden_layers", type=int, nargs="+", default=[512, 256, 128])
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--gabor_orientations", type=int, default=8)
    parser.add_argument("--gabor_frequencies", type=int, default=4)
    parser.add_argument("--pretrain_epochs", type=int, default=10)
    parser.add_argument("--finetune_epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--pretrain_lr", type=float, default=0.01)
    parser.add_argument("--finetune_lr", type=float, default=1e-3)
    parser.add_argument("--skip_pretrain", action="store_true")
    args = parser.parse_args()
    main(args)
