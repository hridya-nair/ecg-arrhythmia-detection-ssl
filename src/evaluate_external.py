"""External validation on MIT-BIH, for every fine-tuned Transformer and every Random Forest.

Three evaluation sets, so the drop can be explained:
  1. ptbxl_12lead  - PTB-XL test (fold 10), all 12 leads (same as the main results)
  2. ptbxl_2lead   - the same PTB-XL test ECGs with only leads II and V1 kept
                     (isolates the effect of losing 10 leads)
  3. mitbih        - MIT-BIH windows (different hospital, device, era and patients;
                     natural, imbalanced AF prevalence)

Nothing here is trained or tuned: models are frozen and use their default 0.5 threshold.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import joblib
import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)

from models.transformer import ECGTransformer
from src.features import extract_features


SEEDS = [42, 43, 44, 45, 46]
KEEP_LEADS_2LEAD = [1, 6]     # II and V1, the most common MIT-BIH pair

TRANSFORMERS = [
    ("ssl_v1", "SSL v1 (old)"),
    ("ssl_v2", "SimCLR v2 4.8k"),
    ("ssl_v3", "SimCLR v3 ~17k"),
    ("ts2vec", "TS2Vec ~17k"),
    ("supervised", "Supervised 80"),
    ("supervised_full", "Sup. all 800"),
]

FINETUNED_DIR = Path("models/finetuned")
OUTPUT = Path("results/external_mitbih.json")

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


def metrics(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_true, probabilities),
        "auprc": average_precision_score(y_true, probabilities),
    }


def transformer_probabilities(model, X, batch_size=256):
    model.eval()
    out = []

    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            batch = torch.tensor(X[start:start + batch_size], dtype=torch.float32).to(device)
            features, _ = model.encode(batch)
            logits = model.classifier(features)
            out.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())

    return np.concatenate(out)


# Evaluation sets
test = np.load("data/processed/test.npz")
mitbih = np.load("data/processed/mitbih.npz")

ptb_2lead = np.zeros_like(test["X"])
ptb_2lead[:, KEEP_LEADS_2LEAD] = test["X"][:, KEEP_LEADS_2LEAD]

eval_sets = {
    "ptbxl_12lead": (test["X"], test["y"]),
    "ptbxl_2lead": (ptb_2lead, test["y"]),
    "mitbih": (mitbih["X"], mitbih["y"]),
}

print(f"MIT-BIH windows: {len(mitbih['y'])}  AF prevalence: {mitbih['y'].mean():.3f}")

results = {}

# Transformers
for key, name in TRANSFORMERS:
    paths = {s: FINETUNED_DIR / f"{key}_seed{s}.pth" for s in SEEDS}

    if not all(p.exists() for p in paths.values()):
        print(f"Skipping {name}: fine-tuned checkpoints not found (run src/finetune.py)")
        continue

    results[key] = {"name": name, "seeds": {}}

    for seed, path in paths.items():
        model = ECGTransformer().to(device)
        model.load_state_dict(torch.load(path, map_location=device))

        results[key]["seeds"][str(seed)] = {
            split: metrics(y, transformer_probabilities(model, X))
            for split, (X, y) in eval_sets.items()
        }

    print(f"Evaluated {name}")

# Random Forests (features computed once per evaluation set)
rf_paths = {s: Path(f"models/rf_seed{s}.joblib") for s in SEEDS}

if all(p.exists() for p in rf_paths.values()):
    print("Extracting Random Forest features...")
    feature_sets = {
        split: np.array([extract_features(ecg) for ecg in X])
        for split, (X, _) in eval_sets.items()
    }

    results["random_forest"] = {"name": "Random Forest", "seeds": {}}

    for seed, path in rf_paths.items():
        forest = joblib.load(path)

        results["random_forest"]["seeds"][str(seed)] = {
            split: metrics(y, forest.predict_proba(feature_sets[split])[:, 1])
            for split, (_, y) in eval_sets.items()
        }

    print("Evaluated Random Forest")
else:
    print("Skipping Random Forest: models/rf_seed*.joblib not found (run src/traditional_baseline.py)")


# Summary table
print(f"\n{'=' * 78}")
print("EXTERNAL VALIDATION (mean ± std over 5 seeds; threshold 0.5, no re-tuning)")
print("=" * 78)

for metric in ["roc_auc", "auprc", "f1"]:
    print(f"\n{metric.upper()}")
    print(f"{'Model':18s}{'PTB-XL 12-lead':>20s}{'PTB-XL II+V1':>20s}{'MIT-BIH':>20s}")

    for key, entry in results.items():
        row = f"{entry['name']:18s}"

        for split in eval_sets:
            values = [entry["seeds"][str(s)][split][metric] for s in SEEDS]
            row += f"{np.mean(values):13.3f} ± {np.std(values):.3f}"

        print(row)

print(f"\nMIT-BIH AUPRC of a random guess = AF prevalence = {mitbih['y'].mean():.3f}")

OUTPUT.parent.mkdir(exist_ok=True)

with open(OUTPUT, "w") as f:
    json.dump(results, f, indent=2)

print("Saved", OUTPUT)
