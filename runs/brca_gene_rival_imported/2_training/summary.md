# Results - 6 seeds × 5 folds (30 models)

Outer stratified K-fold (test), inner stratified train / validation split. Seeds: 12, 3, 44, 63, 16, 1.
Model: efficientnet_b1 (ImageNet-pretrained), head = gene readout of feature levels [2, 3], one trunk per omics; focal loss, class-aware augmentation; SGD (lr 0.01, 10-epoch warm-up, cosine to epoch 50); fold model = average of the weights after epochs 31-50 of that same run (SWA, no restart). Images: snowfall layout fitted on the training split, 0 reserved for empty pixels. Guidance: readout (each gene's exact contribution to the predicted-class logit) mask on the val split (top 22% wrong-reason gene pixels, frequency > 0.2; gene pixels only; one mask per class; top 50% genes by ANOVA never masked); penalty on ∇ₓ [log p(y|x) − log p(r|x)], r = each sample's highest-scoring other class (its strongest competitor, chosen from the current prediction), λ = 1000, from epoch 19 (ramped up from 0 over 5 epochs), on 4 random samples per batch.

## Test metrics, mean ± std over fold models

| metric | raw (argmax) | uncalibrated |
|---|---|---|
| Accuracy (%) | 86.44 ± 3.69 | 86.44 ± 3.69 |
| Precision (macro) (%) | 85.73 ± 3.76 | 85.73 ± 3.76 |
| Recall (macro) (%) | 86.68 ± 4.12 | 86.68 ± 4.12 |
| F1 (macro) (%) | 85.90 ± 3.77 | 85.90 ± 3.77 |
| MCC | 0.7955 ± 0.0559 | 0.7955 ± 0.0559 |
| ROC-AUC (OvR, macro) | 0.9711 ± 0.0106 | 0.9711 ± 0.0106 |
| PR-AUC (macro) | 0.9188 ± 0.0284 | 0.9188 ± 0.0284 |
| Sensitivity (macro) (%) | 86.68 ± 4.12 | 86.68 ± 4.12 |
| Specificity (macro) (%) | 94.95 ± 1.47 | 94.95 ± 1.47 |
| **additional** | | |
| Balanced accuracy (%) | 86.68 ± 4.12 | 86.68 ± 4.12 |
| F1 (weighted) (%) | 86.71 ± 3.59 | 86.71 ± 3.59 |
| Cohen's kappa | 0.7930 ± 0.0562 | 0.7930 ± 0.0562 |
| NLL | 0.3921 ± 0.0409 | 0.3921 ± 0.0409 |
| Brier | 0.2202 ± 0.0316 | 0.2202 ± 0.0316 |
| ECE | 0.1247 ± 0.0223 | 0.1247 ± 0.0223 |

## Pooled out-of-fold test metrics, mean ± std over seeds

| metric | raw (argmax) | uncalibrated |
|---|---|---|
| Accuracy (%) | 86.44 ± 0.93 | 86.44 ± 0.93 |
| Precision (macro) (%) | 85.38 ± 0.97 | 85.38 ± 0.97 |
| Recall (macro) (%) | 86.71 ± 0.89 | 86.71 ± 0.89 |
| F1 (macro) (%) | 85.89 ± 0.88 | 85.89 ± 0.88 |
| MCC | 0.7947 ± 0.0143 | 0.7947 ± 0.0143 |
| ROC-AUC (OvR, macro) | 0.9710 ± 0.0043 | 0.9710 ± 0.0043 |
| PR-AUC (macro) | 0.9140 ± 0.0120 | 0.9140 ± 0.0120 |
| Sensitivity (macro) (%) | 86.71 ± 0.89 | 86.71 ± 0.89 |
| Specificity (macro) (%) | 94.96 ± 0.39 | 94.96 ± 0.39 |
| **additional** | | |
| Balanced accuracy (%) | 86.71 ± 0.89 | 86.71 ± 0.89 |
| F1 (weighted) (%) | 86.70 ± 0.91 | 86.70 ± 0.91 |
| Cohen's kappa | 0.7930 ± 0.0142 | 0.7930 ± 0.0142 |
| NLL | 0.3920 ± 0.0164 | 0.3920 ± 0.0164 |
| Brier | 0.2202 ± 0.0130 | 0.2202 ± 0.0130 |
| ECE | 0.1117 ± 0.0095 | 0.1117 ± 0.0095 |

## Multi-seed ensemble (mean of each sample's out-of-fold probabilities over seeds)

| metric | raw | uncalibrated |
|---|---|---|
| Accuracy (%) | 87.96 | 87.96 |
| Precision (macro) (%) | 86.70 | 86.70 |
| Recall (macro) (%) | 88.34 | 88.34 |
| F1 (macro) (%) | 87.44 | 87.44 |
| MCC | 0.8165 | 0.8165 |
| ROC-AUC (OvR, macro) | 0.9781 | 0.9781 |
| PR-AUC (macro) | 0.9340 | 0.9340 |
| Sensitivity (macro) (%) | 88.34 | 88.34 |
| Specificity (macro) (%) | 95.48 | 95.48 |
| NLL | 0.3792 | 0.3792 |
| ECE | 0.1341 | 0.1341 |

## Per-seed pooled out-of-fold test (raw)

| seed | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | MCC | ROC-AUC (OvR, macro) | PR-AUC (macro) | Sensitivity (macro) | Specificity (macro) |
|---|---|---|---|---|---|---|---|---|---|
| 12 | 87.58 | 86.50 | 87.68 | 86.92 | 0.8128 | 0.9732 | 0.9189 | 87.68 | 95.45 |
| 3 | 85.80 | 84.83 | 86.67 | 85.61 | 0.7852 | 0.9678 | 0.9084 | 86.67 | 94.69 |
| 44 | 86.82 | 86.30 | 87.48 | 86.77 | 0.8000 | 0.9710 | 0.9154 | 87.48 | 95.03 |
| 63 | 87.33 | 85.81 | 86.88 | 86.22 | 0.8077 | 0.9784 | 0.9347 | 86.88 | 95.33 |
| 16 | 85.30 | 84.75 | 85.19 | 84.86 | 0.7760 | 0.9667 | 0.9023 | 85.19 | 94.42 |
| 1 | 85.80 | 84.07 | 86.35 | 85.00 | 0.7867 | 0.9687 | 0.9044 | 86.35 | 94.82 |

## Guidance mask check (final mask of each fold model, mean)

Share of each omics' features inside the mask, by ANOVA-F rank on the training split. A mask of wrong reasons should cover the top-ranked features much less than the rest.

| omics | top 50 | 51-200 | 201-1000 | >1000 | all |
|---|---|---|---|---|---|
| mRNA | 0% | 0% | 0% | 16% | 11% |
| Methylation | 0% | 0% | 0% | 27% | 19% |
| CNV | 0% | 0% | 0% | 29% | 20% |
