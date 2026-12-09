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
    average_precision_score,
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
# Pretrained models whose checkpoint file is missing are skipped with a warning.
MODELS = [
    ("ssl_v1", "SSL v1 (old)", "models/ssl_pretrained.pth"),
    ("ssl_v2", "SimCLR v2 4.8k", "models/ssl_pretrained_v2.pth"),
    ("ssl_v3", "SimCLR v3 ~17k", "models/ssl_pretrained_v3.pth"),
    ("ts2vec", "TS2Vec ~17k", "models/ssl_pretrained_ts2vec.pth"),
    ("supervised", "Supervised 80", None),
    ("supervised_full", "Sup. all 800", None),
]

# Models trained on all 800 labeled training recordings instead of the 80-label subset.
# Gives an upper bound: how much do the 80-label models lose?
ALL_LABEL_MODELS = {"supervised_full"}

FINETUNED_DIR = Path("models/finetuned")

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)
print("FINAL_EVAL:", FINAL_EVAL)

Path("results").mkdir(exist_ok=True)
FINETUNED_DIR.mkdir(parents=True, exist_ok=True)

missing = [(k, p) for k, _, p in MODELS if p is not None and not Path(p).exists()]
for key, path in missing:
    print(f"Skipping {key}: checkpoint {path} not found")

MODELS = [m for m in MODELS if m[2] is None or Path(m[2]).exists()]
print("Models:", [name for _, name, _ in MODELS])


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
        "auprc": average_precision_score(y_true, probabilities),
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

X_all = torch.tensor(X_train, dtype=torch.float32)
y_all = torch.tensor(y_train, dtype=torch.long)

for seed in SEEDS:
    print(f"\n{'=' * 60}\nSEED {seed}\n{'=' * 60}")

    idx = labeled_indices[f"seed_{seed}"]

    X_labeled = torch.tensor(X_train[idx], dtype=torch.float32)
    y_labeled = torch.tensor(y_train[idx], dtype=torch.long)

    for key, name, path in MODELS:
        set_seed(seed)
        generator = torch.Generator().manual_seed(seed)

        if key in ALL_LABEL_MODELS:
            X_fit, y_fit = X_all, y_all
        else:
            X_fit, y_fit = X_labeled, y_labeled

        train_loader = DataLoader(
            TensorDataset(X_fit, y_fit),
            batch_size=BATCH_SIZE,
            shuffle=True,
            generator=generator
        )

        model = ECGTransformer()

        if path is not None:
            model.load_state_dict(checkpoints[key])

        model, epochs_run = train_model(model, train_loader)

        # Save the fine-tuned model (used by evaluate_external.py and the attention plots)
        torch.save(model.state_dict(), FINETUNED_DIR / f"{key}_seed{seed}.pth")

        entry = {
            "epochs_run": epochs_run,
            "n_labeled": len(y_fit),
            "validation": evaluate(model, X_val, y_val)
        }

        if FINAL_EVAL:
            entry["test"] = evaluate(model, X_test, y_test)

        results[key][str(seed)] = entry

        print(
            f"{name:16s} epochs: {epochs_run:2d}  "
            f"Val F1: {entry['validation']['f1']:.4f}  "
            f"Val AUC: {entry['validation']['roc_auc']:.4f}"
        )


# Per-seed validation F1 table
print(f"\n{'=' * 60}\nPER-SEED VALIDATION F1\n{'=' * 60}")
print(f"{'Seed':6s}" + "".join(f"{name:>17s}" for _, name, _ in MODELS))

for seed in SEEDS:
    row = "".join(
        f"{results[key][str(seed)]['validation']['f1']:17.4f}"
        for key, _, _ in MODELS
    )
    print(f"{seed:<6d}{row}")


# Summary across seeds
metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc", "auprc"]
splits = ["validation"] + (["test"] if FINAL_EVAL else [])

for split in splits:
    print(f"\n{'=' * 60}\n{split.upper()} SUMMARY (mean ± std over {len(SEEDS)} seeds)\n{'=' * 60}")

    for key, name, _ in MODELS:
        print(f"\n{name}")

        for metric in metric_names:
            values = [results[key][str(s)][split][metric] for s in SEEDS]
            print(f"  {metric:10s} {np.mean(values):.4f} ± {np.std(values):.4f}")


# Seed-level wins on validation (only for models that were run)
print(f"\n{'=' * 60}\nSEED-LEVEL WINS (validation)\n{'=' * 60}")

present = set(results)
pairs = [
    ("ssl_v2", "ssl_v1"), ("ssl_v2", "supervised"),
    ("ssl_v3", "ssl_v2"), ("ssl_v3", "supervised"),
    ("ts2vec", "ssl_v3"), ("ts2vec", "supervised"),
]

for metric in ["f1", "roc_auc"]:
    for a_key, b_key in pairs:
        if a_key in present and b_key in present:
            wins = sum(
                results[a_key][str(s)]["validation"][metric]
                > results[b_key][str(s)]["validation"][metric]
                for s in SEEDS
            )
            print(f"{metric:8s} {a_key} > {b_key}: {wins}/{len(SEEDS)} seeds")

with open("results/transformer_comparison_5seed.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved results/transformer_comparison_5seed.json")
print(f"Saved fine-tuned models to {FINETUNED_DIR}/")
print("Fine-tuning and evaluation complete!")
