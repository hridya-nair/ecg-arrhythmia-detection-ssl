import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy
import json
import random
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from models.transformer import ECGTransformer


# Set to True only for the final report. While False, the test set is never used.
FINAL_EVAL = True

# Configuration (unchanged)
SEEDS = [42, 43, 44, 45, 46]
BATCH_SIZE = 16
EPOCHS = 40
LEARNING_RATE = 1e-4
PATIENCE = 8
WEIGHT_DECAY = 1e-4

# (key, display name, checkpoint path or None for training from scratch)
MODELS = [
    ("ssl_v1", "SSL v1 (old)", "models/ssl_pretrained.pth"),
    ("ssl_v2", "SSL v2 (new)", "models/ssl_pretrained_v2.pth"),
    ("supervised", "Supervised", None),
]

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)
print("FINAL_EVAL:", FINAL_EVAL)

Path("results").mkdir(exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Load datasets
train_data = np.load("data/processed/train.npz")
val_data = np.load("data/processed/validation.npz")
labeled_indices = np.load("data/processed/labeled_indices.npz")

X_train = train_data["X"]
y_train = train_data["y"]

X_val = torch.tensor(val_data["X"], dtype=torch.float32).to(device)
y_val = val_data["y"]

if FINAL_EVAL:
    test_data = np.load("data/processed/test.npz")
    X_test = torch.tensor(test_data["X"], dtype=torch.float32).to(device)
    y_test = test_data["y"]

checkpoints = {
    key: torch.load(path, map_location="cpu")
    for key, _, path in MODELS
    if path is not None
}


def evaluate(model, X, y_true):
    model.eval()

    with torch.no_grad():
        features, _ = model.encode(X)
        logits = model.classifier(features)

        probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        predictions = torch.argmax(logits, dim=1).cpu().numpy()

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist()
    }


def train_model(model, train_loader):
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_f1 = -1
    best_state = None
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()

        for ecg, labels in train_loader:
            ecg = ecg.to(device)
            labels = labels.to(device)

            features, _ = model.encode(ecg)
            logits = model.classifier(features)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        val_f1 = evaluate(model, X_val, y_val)["f1"]

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    model.load_state_dict(best_state)

    return model, epoch + 1


results = {key: {} for key, _, _ in MODELS}

for seed in SEEDS:
    print(f"\n{'=' * 60}\nSEED {seed}\n{'=' * 60}")

    idx = labeled_indices[f"seed_{seed}"]

    X_labeled = torch.tensor(X_train[idx], dtype=torch.float32)
    y_labeled = torch.tensor(y_train[idx], dtype=torch.long)

    for key, name, path in MODELS:
        set_seed(seed)
        generator = torch.Generator().manual_seed(seed)

        train_loader = DataLoader(
            TensorDataset(X_labeled, y_labeled),
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator
        )

        model = ECGTransformer()

        if path is not None:
            model.load_state_dict(checkpoints[key])

        model, epochs_run = train_model(model, train_loader)

        entry = {
            "epochs_run": epochs_run,
            "validation": evaluate(model, X_val, y_val)
        }

        if FINAL_EVAL:
            entry["test"] = evaluate(model, X_test, y_test)

        results[key][str(seed)] = entry

        print(
            f"{name:14s} epochs: {epochs_run:2d}  "
            f"Val F1: {entry['validation']['f1']:.4f}  "
            f"Val AUC: {entry['validation']['roc_auc']:.4f}"
        )


# Per-seed validation F1 table
print(f"\n{'=' * 60}\nPER-SEED VALIDATION F1\n{'=' * 60}")
print(f"{'Seed':6s}" + "".join(f"{name:>16s}" for _, name, _ in MODELS))

for seed in SEEDS:
    row = "".join(
        f"{results[key][str(seed)]['validation']['f1']:16.4f}"
        for key, _, _ in MODELS
    )
    print(f"{seed:<6d}{row}")


# Summary across seeds
metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
splits = ["validation"] + (["test"] if FINAL_EVAL else [])

for split in splits:
    print(f"\n{'=' * 60}\n{split.upper()} SUMMARY (mean ± std over {len(SEEDS)} seeds)\n{'=' * 60}")

    for key, name, _ in MODELS:
        print(f"\n{name}")

        for metric in metric_names:
            values = [results[key][str(s)][split][metric] for s in SEEDS]
            print(f"  {metric:10s} {np.mean(values):.4f} ± {np.std(values):.4f}")


# Seed-level wins on validation
print(f"\n{'=' * 60}\nSEED-LEVEL WINS (validation)\n{'=' * 60}")

for metric in ["f1", "roc_auc"]:
    for a_key, b_key in [("ssl_v2", "ssl_v1"), ("ssl_v2", "supervised")]:
        wins = sum(
            results[a_key][str(s)]["validation"][metric]
            > results[b_key][str(s)]["validation"][metric]
            for s in SEEDS
        )
        print(f"{metric:8s} {a_key} > {b_key}: {wins}/{len(SEEDS)} seeds")

with open("results/transformer_comparison_5seed.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved results/transformer_comparison_5seed.json")
print("Fine-tuning and evaluation complete!")