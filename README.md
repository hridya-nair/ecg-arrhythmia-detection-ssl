# ECG Arrhythmia Detection with Self-Supervised Pretraining

Binary classification of **atrial fibrillation (AFIB) vs normal sinus rhythm (SR)** from 12-lead ECGs in the [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) dataset, using a custom 1D Transformer pretrained with SimCLR-style contrastive learning and fine-tuned on only **80 labeled recordings**. It is compared against a supervised-from-scratch Transformer and a Random Forest on hand-crafted features, all trained on identical labeled subsets across 5 seeds.

## Key findings

- With 80 labeled recordings, a **Random Forest on simple statistical and RR-interval features was the best model** (test F1 0.775, ROC-AUC 0.849).
- Improving the pretraining (more unlabeled data and ECG-appropriate augmentations) made the SSL Transformer **substantially better than the first SSL attempt** (test F1 0.669 → 0.710, ROC-AUC 0.681 → 0.792).
- The improved SSL Transformer was **about tied with a supervised Transformer on F1** (0.710 vs 0.706) and **modestly better on ROC-AUC** (0.792 vs 0.745). It did not beat the Random Forest.
- Validation scores were optimistic for the Transformers; the test set is the number to trust. See [Limitations](#limitations).

## Results

Mean ± standard deviation across 5 labeled subsets (seeds 42–46), 80 labeled training recordings each (40 Normal, 40 AF). The standard deviation is a population SD over seeds and reflects variation from which recordings were labeled and from fine-tuning, not sampling error in the 160-recording test set.

**Test set (PTB-XL fold 10, 160 recordings)**

| Model | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| Random Forest (101 features) | **0.759 ± 0.022** | **0.775 ± 0.012** | **0.849 ± 0.016** |
| SSL Transformer v2 | 0.703 ± 0.027 | 0.710 ± 0.014 | 0.792 ± 0.024 |
| Supervised Transformer | 0.690 ± 0.030 | 0.706 ± 0.032 | 0.745 ± 0.030 |
| SSL Transformer v1 | 0.641 ± 0.015 | 0.669 ± 0.012 | 0.681 ± 0.028 |

**Validation set (PTB-XL fold 9, 160 recordings), used for early stopping and design decisions**

| Model | Accuracy | F1 | ROC-AUC |
|---|---:|---:|---:|
| Random Forest | 0.744 ± 0.044 | 0.762 ± 0.037 | 0.828 ± 0.024 |
| SSL Transformer v2 | 0.760 ± 0.012 | 0.774 ± 0.015 | 0.805 ± 0.006 |
| Supervised Transformer | 0.704 ± 0.018 | 0.722 ± 0.029 | 0.742 ± 0.022 |
| SSL Transformer v1 | 0.668 ± 0.039 | 0.697 ± 0.041 | 0.714 ± 0.032 |

On validation, SSL v2 beat the supervised Transformer on F1 and AUC in all 5 seeds. That advantage mostly did not carry over to the test set (see above).

An earlier single-seed comparison (one labeled subset) showed both Transformers well below the Random Forest at roughly 61% accuracy. Running 5 seeds showed that run underestimated the supervised Transformer, which is why all reported numbers use multiple seeds.

## Dataset and sampling

PTB-XL contains 21,799 12-lead, 10-second clinical ECGs. This project uses the 100 Hz version (input shape `(12, 1000)`).

**Labeled data (classification).** A balanced subset of 1,120 recordings was selected using diagnostic labels: 560 Normal (SR) and 560 AFIB.

| Split | PTB-XL folds | Normal | AF | Total |
|---|---|---:|---:|---:|
| Train | 1–8 | 400 | 400 | 800 |
| Validation | 9 | 80 | 80 | 160 |
| Test | 10 | 80 | 80 | 160 |

Each recording is z-score normalized per lead. Only 80 of the 800 training recordings (40 + 40) are used with labels. Five fixed labeled subsets (seeds 42–46) are shared by all models.

**Unlabeled data (SSL v2 pretraining).** 4,000 additional recordings sampled at random from folds 1–8, with any diagnosis, plus the 800 training-split recordings (waveforms only). Validation and test folds are never used in pretraining. No diagnostic labels enter the contrastive loss.

**Transparency note.** The 1,120-recording subset was chosen using diagnostic labels to get class balance. The 800 training recordings in the SSL pool therefore come from a label-selected subset, and the other 4,000 do not. Because the evaluation sets are balanced, accuracy and F1 do not reflect real-world performance where AF is much rarer.

## Methods

**Transformer.** 1D patch embedding (Conv1D, kernel 20, stride 20, 64 dimensions → 50 patches), learnable positional embeddings, 2 pre-norm Transformer blocks with 4 attention heads, mean pooling, and a linear classifier. About the size of a small encoder, built to run on a laptop (Apple M-series, PyTorch MPS).

**Self-supervised pretraining (SimCLR-style, NT-Xent loss, temperature 0.2).** Two augmented views of each ECG pass through the encoder and a projection head.

| | SSL v1 | SSL v2 |
|---|---|---|
| Pretraining data | 800 recordings | 4,800 recordings |
| Augmentations | amplitude scale, noise, 0.5 s zero-mask | random circular shift (±2 s), amplitude scale, baseline wander, noise, lead dropout |
| Batch size / epochs | 32 / 30 | 64 / 40 |

The 0.5 s zero-mask was dropped in v2 because it can erase R-peaks, and irregular RR spacing is the defining signal of AF. Note that v1 and v2 differ in several factors at once (data, augmentations, batch size, epochs), so this project cannot say which change was responsible for the improvement.

**Fine-tuning.** The same recipe for SSL and supervised models: AdamW, learning rate 1e-4, weight decay 1e-4, batch size 16, up to 40 epochs, early stopping (patience 8) on validation F1, and the best-validation-F1 checkpoint is kept. The test set is evaluated only after model selection.

**Random Forest baseline.** 101 features per recording: per-lead mean, standard deviation, RMS, skewness, kurtosis, 10th/90th percentiles and mean absolute first difference (96 features), plus 5 RR-interval statistics from Lead II using basic SciPy peak detection. 300 trees, max depth 8, balanced class weights.

## Extended experiments (in progress)

The results above come from the original run. The repository now also includes the following experiments; their results are written to `results/summary.md` and will replace the tables above once the full run is complete.

1. **Fully supervised baseline.** The same Transformer trained from scratch on all 800 labeled training recordings (instead of 80), as an upper bound for the 80-label models.
2. **SimCLR v3: pretraining on all of folds 1-8** (~17k unlabeled recordings instead of 4,800). Only the data changes compared with v2 (same augmentations, batch size, epochs), so the effect of more unlabeled data is isolated. Folds 9 and 10 are never used for pretraining, so the full 21,799-record dataset is deliberately not used.
3. **TS2Vec-style pretraining** on the same ~17k recordings: hierarchical contrastive loss over patch-level (timestamp) representations, combining instance contrast (same timestamp, different recordings are negatives) and temporal contrast (same recording, different timestamps are negatives), repeated after max-pooling along time; both views share the same time shift and each view gets random timestamp masking (keep probability 0.5), following Yue et al. (AAAI 2022). Fine-tuning uses the same mean-pooled classifier as the other models.
4. **External validation on the MIT-BIH Arrhythmia Database.** Non-overlapping 10-second windows inside annotated normal sinus rhythm `(N` and atrial fibrillation `(AFIB` segments, resampled from 360 Hz to 100 Hz, with the two available leads placed in their 12-lead slots (MLII -> II, V1-V6 -> V1-V6) and the remaining leads set to zero; at most 100 windows per record and class. All fine-tuned models and Random Forests are evaluated frozen (threshold 0.5, no re-tuning) on (a) PTB-XL test with 12 leads, (b) PTB-XL test with only leads II and V1, and (c) MIT-BIH, so the effect of losing leads can be separated from the effect of changing datasets. MIT-BIH keeps its natural, imbalanced AF prevalence, so AUPRC is reported alongside ROC-AUC.
5. **Attention plots on the final model**, with examples chosen automatically (first correct / incorrect case of each class). These remain exploratory: attention shows where the model looked, not why it decided.

## Exploratory analyses

- **RR intervals.** On Lead II with simple peak detection, AF recordings showed a higher mean SDNN (0.158 s vs 0.132 s) and shorter mean RR (0.587 s vs 0.676 s) than Normal, but the distributions overlap. The detector is basic and not clinically validated, so these are exploratory features, not validated heart-rate-variability measurements.
- **Attention.** `results/attention_comparison.png` shows attention-rollout overlays for a correct Normal, a correct AF, and one error of each type. These are exploratory visualizations; attention weights are not causal explanations and are not evidence of clinically meaningful reasoning. This figure and the prediction inspection were produced with the earlier SSL v1-based fine-tuned model, not the final v2 model.

## Limitations

- **Small evaluation sets.** 160 test recordings give roughly ±7 points of 95% uncertainty on accuracy. Differences of 1–3 points (for example SSL v2 vs the supervised Transformer on F1) are not meaningful.
- **Validation optimism.** The validation set picks each model's best epoch and guided design decisions, and validation scores for the Transformers were higher than test scores.
- **One pretraining run.** The 5 seeds vary the labeled subset and fine-tuning, not the pretraining itself, so variation between pretraining runs is not measured.
- **Confounded improvement.** v2 changed data, augmentations, batch size and epochs together; no ablation separates them.
- **Test set exposure.** Test metrics for the earlier models were printed during development. The v2 design was chosen using validation results and the reasoning above, and v2 was evaluated on the test set once.
- **Two classes, balanced, one dataset.** No other rhythms, no natural class prevalence, no external validation set.
- **Not a clinical tool.** This is a research and portfolio project, not a medical device.

## Reproducing

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/prepare_labels.py
python src/download_selected.py     # selected recordings + 4,000 unlabeled pool (folds 1-8)
python src/prepare_dataset.py       # writes data/processed/{train,validation,test}.npz
```

Create the five shared labeled subsets (40 Normal + 40 AF per seed):

```bash
python - <<'EOF'
import numpy as np

y = np.load("data/processed/train.npz")["y"]
out = {}
for seed in [42, 43, 44, 45, 46]:
    rng = np.random.default_rng(seed)
    idx0 = rng.choice(np.where(y == 0)[0], 40, replace=False)
    idx1 = rng.choice(np.where(y == 1)[0], 40, replace=False)
    out[f"seed_{seed}"] = np.sort(np.concatenate([idx0, idx1]))
np.savez("data/processed/labeled_indices.npz", **out)
EOF
```

Then run the experiments:

```bash
python src/traditional_baseline.py   # Random Forest, 5 seeds -> results/rf_5seed_results.json, models/rf_seed*.joblib

python src/pretrain_ssl.py                                                      # SimCLR v2 (4,800 recordings)
python src/pretrain_ssl.py --pool full --output models/ssl_pretrained_v3.pth    # SimCLR v3 (all of folds 1-8)
python src/pretrain_ssl.py --method ts2vec --pool full --output models/ssl_pretrained_ts2vec.pth

python src/finetune.py               # all pretrained models + supervised (80) + supervised (all 800), 5 seeds

python src/download_mitbih.py        # MIT-BIH Arrhythmia Database (external test only)
python src/prepare_mitbih.py         # -> data/processed/mitbih.npz
python src/evaluate_external.py      # -> results/external_mitbih.json

python explainability/compare_attention.py --key ssl_v3
python src/summarize_results.py      # -> results/summary.md
```

`colab/run_all.ipynb` runs the whole pipeline on Google Colab (GPU), including downloads.

`src/finetune.py` has a `FINAL_EVAL` flag. While `False`, the test set is not loaded; set it to `True` only for the final report. Pretrained models whose checkpoint is missing are skipped. SSL v1 is the earlier pretraining configuration (800 recordings, masking augmentation) and loads `models/ssl_pretrained.pth`, which the current `pretrain_ssl.py` does not regenerate. Datasets and model checkpoints are not committed (see `.gitignore`).

## Repository structure

```text
models/transformer.py            ECG Transformer
src/prepare_labels.py            select Normal / AFIB recordings from PTB-XL metadata
src/download_selected.py         download selected recordings and the unlabeled SSL pools (v2 and full)
src/prepare_dataset.py           build normalized train / validation / test arrays
src/pretrain_ssl.py              contrastive pretraining (SimCLR or TS2Vec-style; v2 / full pool)
src/finetune.py                  fine-tuning and 5-seed comparison (saves fine-tuned models)
src/features.py                  hand-crafted features (shared by the Random Forest and external eval)
src/traditional_baseline.py      Random Forest baseline, 5 seeds
src/download_mitbih.py           download MIT-BIH Arrhythmia Database
src/prepare_mitbih.py            build MIT-BIH AF / normal external test windows
src/evaluate_external.py         external validation of all models on MIT-BIH
src/summarize_results.py         collect all results into results/summary.md
src/analyze_dataset.py           dataset sanity checks
src/analyze_rr_intervals.py      exploratory RR-interval analysis
src/inspect_predictions.py       prediction / confidence inspection
explainability/compare_attention.py   attention-rollout visualization (final fine-tuned model)
colab/run_all.ipynb              full pipeline on Google Colab
results/                         figures and JSON results
```

## Data and citation

PTB-XL is released under CC BY 4.0. Wagner, P., Strodthoff, N., Bousseljot, R.-D., et al. "PTB-XL, a large publicly available electrocardiography dataset." *Scientific Data* 7, 154 (2020).

MIT-BIH Arrhythmia Database: Moody, G. B. & Mark, R. G. "The impact of the MIT-BIH Arrhythmia Database." *IEEE Engineering in Medicine and Biology Magazine* 20(3), 45-50 (2001). Goldberger, A. L., et al. "PhysioBank, PhysioToolkit, and PhysioNet." *Circulation* 101(23), e215-e220 (2000).

TS2Vec: Yue, Z., et al. "TS2Vec: Towards Universal Representation of Time Series." *AAAI* (2022).