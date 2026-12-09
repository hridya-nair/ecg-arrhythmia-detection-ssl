# Results summary

Mean ± standard deviation over 5 labeled subsets (seeds 42-46).

## PTB-XL test (fold 10, 160 recordings)

| Model | Accuracy | F1 | ROC-AUC | AUPRC |
|---|---|---|---|---|
| Random Forest (101 features) | 0.759 ± 0.022 | 0.774 ± 0.012 | 0.849 ± 0.016 | 0.852 ± 0.017 |
| SSL v1 (SimCLR, 800 rec.) | 0.641 ± 0.015 | 0.669 ± 0.012 | 0.681 ± 0.028 | 0.658 ± 0.035 |
| SimCLR v2 (4,800 rec.) | 0.703 ± 0.027 | 0.710 ± 0.014 | 0.792 ± 0.024 | 0.791 ± 0.030 |
| SimCLR v3 (~17k rec., folds 1-8) | 0.720 ± 0.016 | 0.730 ± 0.027 | 0.812 ± 0.024 | 0.820 ± 0.020 |
| TS2Vec-style (~17k rec., folds 1-8) | 0.715 ± 0.028 | 0.717 ± 0.020 | 0.796 ± 0.033 | 0.793 ± 0.049 |
| Supervised Transformer (80 labels) | 0.690 ± 0.030 | 0.706 ± 0.032 | 0.745 ± 0.030 | 0.714 ± 0.037 |
| Supervised Transformer (all 800 labels) | 0.829 ± 0.011 | 0.832 ± 0.011 | 0.898 ± 0.007 | 0.889 ± 0.011 |

## PTB-XL validation (fold 9, 160 recordings; used for model selection)

| Model | Accuracy | F1 | ROC-AUC | AUPRC |
|---|---|---|---|---|
| Random Forest (101 features) | 0.744 ± 0.044 | 0.762 ± 0.037 | 0.828 ± 0.024 | 0.815 ± 0.023 |
| SSL v1 (SimCLR, 800 rec.) | 0.668 ± 0.039 | 0.697 ± 0.041 | 0.714 ± 0.032 | 0.681 ± 0.027 |
| SimCLR v2 (4,800 rec.) | 0.760 ± 0.012 | 0.774 ± 0.015 | 0.805 ± 0.006 | 0.771 ± 0.008 |
| SimCLR v3 (~17k rec., folds 1-8) | 0.756 ± 0.029 | 0.759 ± 0.048 | 0.830 ± 0.023 | 0.825 ± 0.020 |
| TS2Vec-style (~17k rec., folds 1-8) | 0.761 ± 0.008 | 0.758 ± 0.018 | 0.829 ± 0.011 | 0.805 ± 0.019 |
| Supervised Transformer (80 labels) | 0.704 ± 0.018 | 0.722 ± 0.029 | 0.742 ± 0.022 | 0.721 ± 0.026 |
| Supervised Transformer (all 800 labels) | 0.857 ± 0.014 | 0.858 ± 0.016 | 0.925 ± 0.011 | 0.905 ± 0.024 |

## External validation: MIT-BIH Arrhythmia Database

Frozen models, threshold 0.5, no re-tuning. 'PTB-XL II+V1' = the PTB-XL test set with only the two leads MIT-BIH mostly has.

MIT-BIH windows: 4383 (536 AF from 8 records, 3847 normal). AF prevalence 0.122 = AUPRC of a random guess.

### ROC-AUC

| Model | PTB-XL 12-lead | PTB-XL II+V1 | MIT-BIH |
|---|---|---|---|
| SSL v1 (SimCLR, 800 rec.) | 0.681 ± 0.028 | 0.433 ± 0.020 | 0.421 ± 0.029 |
| SimCLR v2 (4,800 rec.) | 0.792 ± 0.024 | 0.673 ± 0.035 | 0.680 ± 0.027 |
| SimCLR v3 (~17k rec., folds 1-8) | 0.812 ± 0.024 | 0.680 ± 0.019 | 0.641 ± 0.033 |
| TS2Vec-style (~17k rec., folds 1-8) | 0.796 ± 0.033 | 0.600 ± 0.039 | 0.665 ± 0.019 |
| Supervised Transformer (80 labels) | 0.745 ± 0.030 | 0.506 ± 0.026 | 0.572 ± 0.075 |
| Supervised Transformer (all 800 labels) | 0.898 ± 0.007 | 0.625 ± 0.040 | 0.617 ± 0.056 |
| Random Forest (101 features) | 0.849 ± 0.016 | 0.759 ± 0.051 | 0.775 ± 0.064 |

### AUPRC

| Model | PTB-XL 12-lead | PTB-XL II+V1 | MIT-BIH |
|---|---|---|---|
| SSL v1 (SimCLR, 800 rec.) | 0.658 ± 0.035 | 0.484 ± 0.005 | 0.098 ± 0.005 |
| SimCLR v2 (4,800 rec.) | 0.791 ± 0.030 | 0.665 ± 0.034 | 0.308 ± 0.069 |
| SimCLR v3 (~17k rec., folds 1-8) | 0.820 ± 0.020 | 0.644 ± 0.016 | 0.163 ± 0.021 |
| TS2Vec-style (~17k rec., folds 1-8) | 0.793 ± 0.049 | 0.607 ± 0.034 | 0.300 ± 0.060 |
| Supervised Transformer (80 labels) | 0.714 ± 0.037 | 0.522 ± 0.017 | 0.159 ± 0.033 |
| Supervised Transformer (all 800 labels) | 0.889 ± 0.011 | 0.606 ± 0.039 | 0.168 ± 0.035 |
| Random Forest (101 features) | 0.852 ± 0.017 | 0.717 ± 0.064 | 0.286 ± 0.117 |

### F1

| Model | PTB-XL 12-lead | PTB-XL II+V1 | MIT-BIH |
|---|---|---|---|
| SSL v1 (SimCLR, 800 rec.) | 0.669 ± 0.012 | 0.543 ± 0.144 | 0.187 ± 0.045 |
| SimCLR v2 (4,800 rec.) | 0.710 ± 0.014 | 0.667 ± 0.001 | 0.224 ± 0.004 |
| SimCLR v3 (~17k rec., folds 1-8) | 0.730 ± 0.027 | 0.678 ± 0.024 | 0.250 ± 0.020 |
| TS2Vec-style (~17k rec., folds 1-8) | 0.717 ± 0.020 | 0.577 ± 0.155 | 0.250 ± 0.040 |
| Supervised Transformer (80 labels) | 0.706 ± 0.032 | 0.506 ± 0.220 | 0.192 ± 0.075 |
| Supervised Transformer (all 800 labels) | 0.832 ± 0.011 | 0.500 ± 0.103 | 0.236 ± 0.035 |
| Random Forest (101 features) | 0.774 ± 0.012 | 0.596 ± 0.298 | 0.237 ± 0.119 |
