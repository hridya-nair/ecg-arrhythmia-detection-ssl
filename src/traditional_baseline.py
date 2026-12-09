import sys
import json
import joblib
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.features import extract_features

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


SEEDS = [42, 43, 44, 45, 46]

Path("results").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)


def load_dataset(path):

    data = np.load(path)
    X = data["X"]
    y = data["y"]

    features = np.array([
        extract_features(ecg) for ecg in X
    ])

    return features, y


def evaluate(model, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
        "auprc": average_precision_score(y, probabilities),
        "confusion_matrix": confusion_matrix(y, predictions).tolist()
    }


print("Extracting ECG features...")

X_train, y_train = load_dataset("data/processed/train.npz")
X_val, y_val = load_dataset("data/processed/validation.npz")
X_test, y_test = load_dataset("data/processed/test.npz")

print("Training features:", X_train.shape)

labeled_indices = np.load("data/processed/labeled_indices.npz")

results = {}
first_model = None

for seed in SEEDS:

    idx = labeled_indices[f"seed_{seed}"]

    X_labeled = X_train[idx]
    y_labeled = y_train[idx]

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_split=4,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1
    )

    model.fit(X_labeled, y_labeled)
    joblib.dump(model, f"models/rf_seed{seed}.joblib")

    val_metrics = evaluate(model, X_val, y_val)
    test_metrics = evaluate(model, X_test, y_test)

    results[str(seed)] = {
        "validation": val_metrics,
        "test": test_metrics
    }

    if first_model is None:
        first_model = model

    print(
        f"Seed {seed}  labeled: {np.bincount(y_labeled).tolist()}  "
        f"Val F1: {val_metrics['f1']:.4f}  "
        f"Val AUC: {val_metrics['roc_auc']:.4f}"
    )


# Summary across seeds
metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc", "auprc"]

for split in ["validation", "test"]:
    print(f"\n{'=' * 55}")
    print(f"RANDOM FOREST {split.upper()} SUMMARY (mean ± std over {len(SEEDS)} seeds)")
    print("=" * 55)

    for metric in metric_names:
        values = [results[str(s)][split][metric] for s in SEEDS]
        print(f"  {metric:10s} {np.mean(values):.4f} ± {np.std(values):.4f}")

with open("results/rf_5seed_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved results/rf_5seed_results.json")


# Feature importance plot (seed 42 model)
importances = first_model.feature_importances_
top_indices = np.argsort(importances)[-15:]

plt.figure(figsize=(10, 6))
plt.barh(
    [f"Feature {i}" for i in top_indices],
    importances[top_indices]
)

plt.title("Random Forest: Top 15 Feature Importances (seed 42)")
plt.xlabel("Importance")
plt.tight_layout()

plt.savefig(
    "results/random_forest_feature_importance.png",
    dpi=300
)

print("Saved feature importance plot.")
print("Traditional ML baseline complete!")