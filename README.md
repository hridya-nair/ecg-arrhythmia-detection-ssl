# ECG Arrhythmia Detection with Self-Supervised Pretraining

Binary classification of **atrial fibrillation (AFIB) vs normal sinus rhythm (SR)** from 12-lead ECGs in the [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) dataset, using a custom 1D Transformer pretrained with **SimCLR** and **TS2Vec-style** contrastive learning on up to **~17.4k unlabeled ECGs** and fine-tuned on only **80 labeled recordings** (10% of the 800 training labels). It is compared against a supervised-from-scratch Transformer (80 labels), a **fully supervised** Transformer (all 800 labels) and a Random Forest on hand-crafted features, all on identical labeled subsets across 5 seeds, and **externally validated on the MIT-BIH Arrhythmia Database**.

## Key findings

- **With 80 labels, the Random Forest on simple statistical and RR-interval features was still the best model** (test ROC-AUC 0.849, F1 0.774). It was also the most robust on the external MIT-BIH data (ROC-AUC 0.775).
- **More unlabeled data helped SimCLR, modestly.** Pretraining on all of folds 1–8 (~17.4k recordings) instead of 4,800, with nothing else changed, raised test ROC-AUC from 0.792 to **0.812** (F1 0.710 → 0.730, AUPRC 0.791 → 0.820). The difference is within the uncertainty of a 160-recording test set.
- **Pretraining recovered part of the label gap.** The best 80-label SSL model (SimCLR v3, AUC 0.812) closed about 44% of the gap between the 80-label supervised Transformer (0.745) and the same Transformer trained on all 800 labels (0.898).
- **TS2Vec-style pretraining did not beat SimCLR** on the same data (test ROC-AUC 0.796 vs 0.812).
- **With 10× more labels, the Transformer wins.** The fully supervised Transformer (800 labels) was the best model on PTB-XL (ROC-AUC 0.898, F1 0.832), above the Random Forest.
- **External validation exposed a large drop for every Transformer.** On MIT-BIH, Transformer ROC-AUC fell to 0.42–0.68. Most of the drop comes from losing 10 of the 12 leads (MIT-BIH has 2): the same PTB-XL test set restricted to leads II and V1 already gives 0.43–0.68. The fully supervised model, the best on 12 leads, fell from 0.898 to 0.617 on MIT-BIH. Strong in-distribution performance did not predict robustness.
- Validation scores were optimistic for the Transformers; the test set is the number to trust. See [Limitations](#limitations).

## Results

Mean ± standard deviation across 5 labeled subsets (seeds 42–46). The standard deviation is a population SD over seeds and reflects variation from which recordings were labeled and from fine-tuning, not sampling error in the 160-recording test set. All 80-label models use the same 80 recordings per seed (40 Normal, 40 AF); the fully supervised model uses all 800 training recordings.

**Test set (PTB-XL fold 10, 160 recordings)**

| Model | Labels | Accuracy | F1 | ROC-AUC | AUPRC |
|---|---:|---:|---:|---:|---:|
| Random Forest (101 features) | 80 | 0.759 ± 0.022 | 0.774 ± 0.012 | 0.849 ± 0.016 | 0.852 ± 0.017 |
| SimCLR v3 (~17.4k unlabeled) | 80 | 0.720 ± 0.016 | 0.730 ± 0.027 | 0.812 ± 0.024 | 0.820 ± 0.020 |
| TS2Vec-style (~17.4k unlabeled) | 80 | 0.715 ± 0.028 | 0.717 ± 0.020 | 0.796 ± 0.033 | 0.793 ± 0.049 |
| SimCLR v2 (4,800 unlabeled) | 80 | 0.703 ± 0.027 | 0.710 ± 0.014 | 0.792 ± 0.024 | 0.791 ± 0.030 |
| Supervised Transformer | 80 | 0.690 ± 0.030 | 0.706 ± 0.032 | 0.745 ± 0.030 | 0.714 ± 0.037 |
| SSL v1 (800 unlabeled) | 80 | 0.641 ± 0.015 | 0.669 ± 0.012 | 0.681 ± 0.028 | 0.658 ± 0.035 |
| *Fully supervised Transformer (upper bound)* | *800* | *0.829 ± 0.011* | *0.832 ± 0.011* | *0.898 ± 0.007* | *0.889 ± 0.011* |

**Validation set (PTB-XL fold 9, 160 recordings), used for early stopping and design decisions**

| Model | Labels | Accuracy | F1 | ROC-AUC | AUPRC |
|---|---:|---:|---:|---:|---:|
| Random Forest (101 features) | 80 | 0.744 ± 0.044 | 0.762 ± 0.037 | 0.828 ± 0.024 | 0.815 ± 0.023 |
| SimCLR v3 (~17.4k unlabeled) | 80 | 0.756 ± 0.029 | 0.759 ± 0.048 | 0.830 ± 0.023 | 0.825 ± 0.020 |
| TS2Vec-style (~17.4k unlabeled) | 80 | 0.761 ± 0.008 | 0.758 ± 0.018 | 0.829 ± 0.011 | 0.805 ± 0.019 |
| SimCLR v2 (4,800 unlabeled) | 80 | 0.760 ± 0.012 | 0.774 ± 0.015 | 0.805 ± 0.006 | 0.771 ± 0.008 |
| Supervised Transformer | 80 | 0.704 ± 0.018 | 0.722 ± 0.029 | 0.742 ± 0.022 | 0.721 ± 0.026 |
| SSL v1 (800 unlabeled) | 80 | 0.668 ± 0.039 | 0.697 ± 0.041 | 0.714 ± 0.032 | 0.681 ± 0.027 |
| *Fully supervised Transformer (upper bound)* | *800* | *0.857 ± 0.014* | *0.858 ± 0.016* | *0.925 ± 0.011* | *0.905 ± 0.024* |

The SSL v1 and v2 numbers reproduce the original run exactly (same checkpoints, same seeds).

**External validation: MIT-BIH Arrhythmia Database (ROC-AUC)**

Frozen models, threshold 0.5, no re-tuning. *PTB-XL II+V1* is the PTB-XL test set with only leads II and V1 kept, which separates the effect of losing leads from the effect of changing datasets. MIT-BIH: 4,383 ten-second windows (536 AF from 8 records, 3,847 normal), AF prevalence 0.122.

| Model | PTB-XL 12-lead | PTB-XL II+V1 | MIT-BIH |
|---|---:|---:|---:|
| Random Forest (101 features) | 0.849 ± 0.016 | 0.759 ± 0.051 | **0.775 ± 0.064** |
| SimCLR v2 (4,800 unlabeled) | 0.792 ± 0.024 | 0.673 ± 0.035 | 0.680 ± 0.027 |
| TS2Vec-style (~17.4k unlabeled) | 0.796 ± 0.033 | 0.600 ± 0.039 | 0.665 ± 0.019 |
| SimCLR v3 (~17.4k unlabeled) | 0.812 ± 0.024 | 0.680 ± 0.019 | 0.641 ± 0.033 |
| Fully supervised Transformer (800 labels) | 0.898 ± 0.007 | 0.625 ± 0.040 | 0.617 ± 0.056 |
| Supervised Transformer (80 labels) | 0.745 ± 0.030 | 0.506 ± 0.026 | 0.572 ± 0.075 |
| SSL v1 (800 unlabeled) | 0.681 ± 0.028 | 0.433 ± 0.020 | 0.421 ± 0.029 |

On MIT-BIH, AUPRC was 0.10–0.31 against a chance level of 0.122 (best: SimCLR v2 0.308, TS2Vec 0.300, Random Forest 0.286), and F1 at the untuned 0.5 threshold was at most 0.25. None of the models is usable on MIT-BIH as-is. Full AUPRC and F1 tables are in `results/summary.md`.

**Interpretation.** For the Transformers, most of the external drop already appears when 10 leads are removed from PTB-XL, so lead availability matters more than the change of dataset. The Random Forest degrades least, plausibly because its RR-interval features come from lead II, which MIT-BIH has. The three models pretrained with lead-dropout augmentation (SimCLR v2, v3, TS2Vec) all stayed above the 80-label supervised Transformer with two leads, but this was not tested in a controlled way.

## Dataset and sampling

PTB-XL contains 21,799 12-lead, 10-second clinical ECGs. This project uses the 100 Hz version (input shape `(12, 1000)`).

**Labeled data (classification).** A balanced subset of 1,120 recordings was selected using diagnostic labels: 560 Normal (SR) and 560 AFIB.

| Split | PTB-XL folds | Normal | AF | Total |
|---|---|---:|---:|---:|
| Train | 1–8 | 400 | 400 | 800 |
| Validation | 9 | 80 | 80 | 160 |
| Test | 10 | 80 | 80 | 160 |

Each recording is z-score normalized per lead. Only 80 of the 800 training recordings (40 + 40) are used with labels. Five fixed labeled subsets (seeds 42–46) are shared by all models.

**Unlabeled data (pretraining).** SimCLR v2: 4,000 additional recordings sampled at random from folds 1–8, with any diagnosis, plus the 800 training-split recordings (4,800 total). SimCLR v3 and TS2Vec: **all** remaining recordings in folds 1–8 (16,618) plus the 800 training-split recordings (**17,418 total**). Validation and test folds (9 and 10) are never used in pretraining, which is why the full 21,799-record dataset is deliberately not used. No diagnostic labels enter the pretraining losses.

**External test data (MIT-BIH Arrhythmia Database).** 48 two-lead, 30-minute recordings at 360 Hz. Non-overlapping 10-second windows inside annotated normal sinus rhythm `(N` and atrial fibrillation `(AFIB` segments, resampled to 100 Hz, with the two available leads placed in their 12-lead slots (MLII → II, V1–V6 → V1–V6) and the other leads set to zero; at most 100 windows per record and class. Used only for testing.

**Transparency note.** The 1,120-recording subset was chosen using diagnostic labels to get class balance. The 800 training recordings in the SSL pool therefore come from a label-selected subset, and the other 4,000 do not. Because the evaluation sets are balanced, accuracy and F1 do not reflect real-world performance where AF is much rarer.

## Methods

**Transformer.** 1D patch embedding (Conv1D, kernel 20, stride 20, 64 dimensions → 50 patches), learnable positional embeddings, 2 pre-norm Transformer blocks with 4 attention heads, mean pooling, and a linear classifier. About the size of a small encoder, built to run on a laptop (Apple M-series, PyTorch MPS).

**Self-supervised pretraining (SimCLR-style, NT-Xent loss, temperature 0.2).** Two augmented views of each ECG pass through the encoder and a projection head.

| | SSL v1 | SimCLR v2 | SimCLR v3 |
|---|---|---|---|
| Pretraining data | 800 recordings | 4,800 recordings | 17,418 recordings (all of folds 1–8) |
| Augmentations | amplitude scale, noise, 0.5 s zero-mask | random circular shift (±2 s), amplitude scale, baseline wander, noise, lead dropout | same as v2 |
| Batch size / epochs | 32 / 30 | 64 / 40 | 64 / 40 |

The 0.5 s zero-mask was dropped in v2 because it can erase R-peaks, and irregular RR spacing is the defining signal of AF. v1 and v2 differ in several factors at once (data, augmentations, batch size, epochs), so this project cannot say which change was responsible for that improvement. **v2 → v3 changes only the amount of unlabeled data.**

**TS2Vec-style pretraining** (same 17,418 recordings, same augmentations, batch size and epochs). Hierarchical contrastive loss over the patch-level (timestamp) representations, following Yue et al. (AAAI 2022): instance contrast (at each timestamp, other recordings in the batch are negatives) plus temporal contrast (within a recording, other timestamps are negatives), weighted 50/50 and repeated after max-pooling along time (50 → 25 → 12 → 6 → 3 → 1 patches). Both views share the same time shift so timestamps stay aligned, and each view gets random timestamp masking (keep probability 0.5). No projection head. Fine-tuning uses the same mean-pooled classifier as the other models.

**Fully supervised baseline.** The same Transformer trained from scratch with the same fine-tuning recipe on all 800 labeled training recordings, as an upper bound for the 80-label models.

**Fine-tuning.** The same recipe for SSL and supervised models: AdamW, learning rate 1e-4, weight decay 1e-4, batch size 16, up to 40 epochs, early stopping (patience 8) on validation F1, and the best-validation-F1 checkpoint is kept. The test set is evaluated only after model selection.

**Random Forest baseline.** 101 features per recording: per-lead mean, standard deviation, RMS, skewness, kurtosis, 10th/90th percentiles and mean absolute first difference (96 features), plus 5 RR-interval statistics from Lead II using basic SciPy peak detection. 300 trees, max depth 8, balanced class weights.

## Exploratory analyses

- **RR intervals.** On Lead II with simple peak detection, AF recordings showed a higher mean SDNN (0.158 s vs 0.132 s) and shorter mean RR (0.587 s vs 0.676 s) than Normal, but the distributions overlap. The detector is basic and not clinically validated, so these are exploratory features, not validated heart-rate-variability measurements.
- **Attention.** `results/attention_comparison_ssl_v3.png` and `results/attention_comparison_ts2vec.png` show attention-rollout overlays from the final fine-tuned models (seed 42) for the first correct Normal, correct AF, and misclassified case of each class in the test set. These are exploratory visualizations; attention weights are not causal explanations and are not evidence of clinically meaningful reasoning. The older `results/attention_comparison.png` was produced with the SSL v1-based model.

## Limitations

- **Small evaluation sets.** 160 test recordings give roughly ±7 points of 95% uncertainty on accuracy. Differences of 1–3 points (for example SimCLR v3 vs v2, or v3 vs TS2Vec) are not meaningful.
- **Validation optimism.** The validation set picks each model's best epoch and guided design decisions, and validation scores for the Transformers were higher than test scores.
- **One pretraining run per method.** The 5 seeds vary the labeled subset and fine-tuning, not the pretraining itself, so variation between pretraining runs is not measured.
- **Confounded improvement.** v2 changed data, augmentations, batch size and epochs together; no ablation separates them.
- **Test set exposure.** Test metrics for the earlier models were printed during development. The v2 design was chosen using validation results and the reasoning above. The extended experiments (v3, TS2Vec, fully supervised, MIT-BIH) were specified in advance and run once.
- **Two classes, balanced training and internal test sets.** No other rhythms. Natural AF prevalence is only seen in the MIT-BIH evaluation.
- **External set is small and mismatched.** MIT-BIH AF windows come from only 8 records, so external results vary a lot by seed. MIT-BIH has 2 leads, not 12; zero-filling the missing leads is a simple choice, and models trained on 2-lead input would be a fairer comparison. Thresholds were not re-tuned for the new prevalence.
- **TS2Vec-style, not TS2Vec.** The loss follows TS2Vec, but the encoder is this project's Transformer (not TS2Vec's dilated CNN), and random cropping is replaced by aligned shifts because the encoder has a fixed input length.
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