"""Collect all result JSONs into results/summary.md (Markdown tables for the README)."""

import json
from pathlib import Path

import numpy as np

SEEDS = [str(s) for s in [42, 43, 44, 45, 46]]
OUT = Path("results/summary.md")

NAMES = {
    "random_forest": "Random Forest (101 features)",
    "ssl_v1": "SSL v1 (SimCLR, 800 rec.)",
    "ssl_v2": "SimCLR v2 (4,800 rec.)",
    "ssl_v3": "SimCLR v3 (~17k rec., folds 1-8)",
    "ts2vec": "TS2Vec-style (~17k rec., folds 1-8)",
    "supervised": "Supervised Transformer (80 labels)",
    "supervised_full": "Supervised Transformer (all 800 labels)",
}


def fmt(values):
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}"


lines = ["# Results summary", "",
         "Mean ± standard deviation over 5 labeled subsets (seeds 42-46).", ""]

# Internal test set
internal = {}

rf_path = Path("results/rf_5seed_results.json")
if rf_path.exists():
    internal["random_forest"] = json.load(open(rf_path))

tr_path = Path("results/transformer_comparison_5seed.json")
if tr_path.exists():
    internal.update(json.load(open(tr_path)))

for split, title in [("test", "PTB-XL test (fold 10, 160 recordings)"),
                     ("validation", "PTB-XL validation (fold 9, 160 recordings; used for model selection)")]:
    lines += [f"## {title}", "",
              "| Model | Accuracy | F1 | ROC-AUC | AUPRC |",
              "|---|---|---|---|---|"]

    for key, runs in internal.items():
        if split not in runs[SEEDS[0]]:
            continue

        cells = []
        for metric in ["accuracy", "f1", "roc_auc", "auprc"]:
            values = [runs[s][split].get(metric) for s in SEEDS]
            cells.append("n/a" if None in values else fmt(values))

        lines.append(f"| {NAMES.get(key, key)} | " + " | ".join(cells) + " |")

    lines.append("")

# External validation
ext_path = Path("results/external_mitbih.json")
if ext_path.exists():
    external = json.load(open(ext_path))

    lines += ["## External validation: MIT-BIH Arrhythmia Database", "",
              "Frozen models, threshold 0.5, no re-tuning. "
              "'PTB-XL II+V1' = the PTB-XL test set with only the two leads MIT-BIH mostly has.", ""]

    summary_path = Path("results/mitbih_dataset_summary.json")
    if summary_path.exists():
        overall = json.load(open(summary_path))["overall"]
        lines += [f"MIT-BIH windows: {overall['windows']} "
                  f"({overall['af_windows']} AF from {len(overall['records_with_af_windows'])} records, "
                  f"{overall['normal_windows']} normal). "
                  f"AF prevalence {overall['af_prevalence']:.3f} = AUPRC of a random guess.", ""]

    for metric, label in [("roc_auc", "ROC-AUC"), ("auprc", "AUPRC"), ("f1", "F1")]:
        lines += [f"### {label}", "",
                  "| Model | PTB-XL 12-lead | PTB-XL II+V1 | MIT-BIH |",
                  "|---|---|---|---|"]

        for key, entry in external.items():
            cells = [fmt([entry["seeds"][s][split][metric] for s in SEEDS])
                     for split in ["ptbxl_12lead", "ptbxl_2lead", "mitbih"]]
            lines.append(f"| {NAMES.get(key, key)} | " + " | ".join(cells) + " |")

        lines.append("")

OUT.write_text("\n".join(lines))
print("\n".join(lines))
print(f"\nSaved {OUT}")
