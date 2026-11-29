# Grad-CAM-guided per-omics gene-readout CNN, in the seven phases of DeepCamCS

Multi-omics subtype classification (TCGA BRCA, PAM50: Basal, Her2, LumA, LumB) and biomarker discovery.

1. Each sample's mRNA, methylation and CNV profiles are drawn as a 3-channel image.
2. An EfficientNet-B1 with one trunk per omics reads the class evidence at every gene's pixel.
3. From epoch 19, a Grad-CAM-guided input-gradient penalty discourages the network from using genes for the
   wrong reasons.
4. Integrated Gradients then rank the genes per subtype, and the selected genes go through PAM50, Hallmark and
   GO / KEGG analysis.

This folder holds only the method of `omics_gradcam_pipeline/runs/brca_gene_guided`, organised in the
phases of `DeepCamCS-main`. On the same data and settings it gives the same results as that run (see
[Verification](#verification)).

## Phases

| Phase | Module (`gene_guided/`) | DeepCamCS | What it does | Output |
|---|---|---|---|---|
| 1 | `phase1_images.py` | `produceIMG.py` | **Omics → images**, per seed × fold.<br>Layout: fitted on the fold's training split only (UMAP of the features, rotation to the minimum bounding rectangle, snowfall); one pixel per gene.<br>Pixels: per-sample p5–p95 clip, min-max / log1p / min-max, 0 reserved for empty pixels, uint8.<br>Also the ANOVA ranks on the training split. | `1_images/` |
| 2 | `phase2_train.py` | `train.py` | **Train and evaluate the guided CNN**, then Integrated Gradients (64 steps) of every test sample at every gene's pixel, then the summary over all folds and seeds. | `2_training/` |
| 3 | `phase3_choose_genes.py` | `ChooseGenes.py` | **Top-K genes** per subtype × omics × sign, by the median attribution over the samples predicted as that subtype. Also how stable the lists are across seeds. | `3_selected_genes_top<K>/` |
| 4 | `phase4_merge_genes.py` | `merge_genes_omics.py` | **Union of the selected (gene, omics) pairs**, and their overlap with PAM50. | `4_merged_genes/` |
| 5 | `phase5_filter_omics.py` | `filter_omics_by_unique_genes.py` | **Original omics matrices restricted to the selected genes**, plus the labels. | `5_filtered_omics/` |
| 6 | `phase6_pathway_analysis.py` | `pathway_analysis.py` | **MSigDB Hallmark over-representation** of the pooled list and of each subtype's positive list. | `6_pathway/` |
| 7 | `phase7_go_kegg.py` + `scripts/go_kegg_enrichment.R` | `go_kegg_enrichment.R` | **GO BP and KEGG per subtype** (clusterProfiler) against the measured genes. | `7_go_kegg/` |

Each phase reads the files of the previous phases from the run directory, so any phase can be rerun on its
own. Phases 1 and 2 skip finished folds, so an interrupted run resumes where it stopped.

## Experiment design

### Cohort and prediction task

The experiment uses the TCGA breast cancer (BRCA) samples available across all configured data files. The prediction
target is the PAM50 molecular subtype, with four classes: Basal, Her2, LumA, and LumB. Each eligible sample must have
a label and measurements in every configured omics table; samples missing one or more omics profiles are excluded
when the tables are aligned by sample ID. The default model uses mRNA, methylation, and copy-number variation (CNV)
profiles together. Class counts are recorded by the pipeline in `dataset_info.json` and in the per-split logs, so the
exact analyzed cohort size can be reported from the run artifacts rather than assumed here.

### Repeated, stratified holdout evaluation

The default evaluation uses six fixed random seeds (`12, 3, 44, 63, 16, 1`). For each seed, stratified 5-fold
cross-validation creates five outer test sets. Each outer test set contains 20% of the cohort; the remaining 80% is
stratified into 64% training and 16% validation. This yields 30 independently trained fold models per experiment.
Within each seed, every sample appears in exactly one test fold. Thus each sample receives six out-of-fold test
predictions across the six repetitions.

All data-dependent fitting is confined to the training portion of each fold: UMAP feature layouts, ANOVA-F ranks,
class weights, and model parameter updates use training data only. Validation data is used for epoch monitoring and,
when guidance is enabled, for Grad-CAM mask construction; it is not used to choose a best checkpoint. The outer test
set is held aside until the fold model is complete. Test profiles are transformed with the layout fitted on that
fold's training data, but do not influence the layout or model fitting.

### Model condition and guidance control

The configured experiment trains the per-omics, gene-readout EfficientNet-B1 with Grad-CAM guidance enabled. To run
the unguided control, set `guidance.enabled=false` and write to a separate output directory, for example:

```bash
python run_pipeline.py --set guidance.enabled=false --out runs/no_guidance
```

This disables guidance-mask construction and the input-gradient penalty while retaining the same model architecture,
fold splits, image transformation, and base training settings. Run both conditions with matching seeds and settings
when comparing them. The pipeline executes one condition per run; the guided and unguided runs are not automatically
paired or statistically compared.

### Outcomes and aggregation

Each held-out test fold is scored with accuracy, macro precision, macro recall, macro F1, Matthews correlation
coefficient, one-vs-rest macro ROC-AUC and macro PR-AUC, macro sensitivity and specificity, balanced accuracy,
weighted F1, Cohen's kappa, negative log-likelihood, Brier score, and expected calibration error. The report provides
the mean and sample standard deviation across fold models, pooled out-of-fold metrics for each seed, and—when more
than one seed is present—a multi-seed ensemble formed by averaging each sample's out-of-fold class probabilities
across seeds.

After classification, Integrated Gradients is computed for each test sample against its predicted class and sampled
at gene coordinates. These test attributions support the downstream subtype-specific gene ranking and pathway
analyses; those analyses describe model-derived biomarkers and do not replace an independent external validation
cohort.

## Image-to-model training pipeline

This section follows one cross-validation fold from the source omics matrices through the final trained fold model.
The default settings use 240×240 images, three omics inputs, four PAM50 classes, 50 training epochs, and guidance
enabled. The architecture and loss details follow below.

### 1. Split the samples before fitting the image layout

For each seed, stratified cross-validation first reserves one outer test fold (20% of samples). The remaining 80% is
split into 64% training and 16% validation. The image layout is fitted separately for each fold, using only its
training samples. Consequently, neither validation nor test profiles affect where features are placed. Labels and
sample IDs are aligned across the input omics matrices before splitting.

### 2. Convert each omics matrix into an image channel

Each input matrix is organized as features by samples. For each omics type, the training split is used to embed
features into two dimensions with UMAP, treating each feature's vector across training samples as its embedding
input. The embedding is rotated so its minimum-area bounding rectangle aligns with the image axes, scaled onto the
240×240 grid, and rounded to pixels. If two features land on the same pixel, a deterministic nearest-free-pixel
search (“snowfall”) assigns each feature a unique location. Each omics type has its own layout and its own feature
coordinates.

To render a sample, its feature values are processed independently per omics channel: non-finite values become zero,
values are clipped to that sample's 5th–95th percentiles, min-max scaled, transformed with `log1p`, then min-max scaled
again. Gene pixels are mapped above zero (minimum `1.5/255`) so an empty pixel remains exactly zero after uint8
quantization. The channels are stacked in configured order (mRNA, methylation, CNV by default), producing one
`3×240×240` uint8 image per sample. Converting to float for the model divides values by 255. Layout coordinates,
images, and training-split ANOVA-F feature ranks are saved with the fold; the ranks later protect the strongest
training-associated features from guidance masking.

### 3. Build the per-omics EfficientNet feature extractor and gene head

The model receives a batch shaped `B×O×H×W`. It routes each channel through its own EfficientNet-B1 stem, batch
normalization, and blocks. The trunks start from identical ImageNet-pretrained weights; the pretrained RGB stem
kernels are summed to initialize the one-channel stem. The trunks do not share learned parameters after creation and
do not mix omics activations.

At the default readout levels, each trunk exposes stride-8 and stride-16 feature maps (30×30 and 15×15 at 240×240
input). A separate learned 1×1 projection for each omics and level turns the feature channels into one spatial map
per class. Those maps are bilinearly sampled at the coordinates of the genes belonging to that omics type. Evidence
from both scales is added per gene, and the per-omics gene vectors are concatenated into the sample's full
gene-evidence vector. Thus spatial context is learned by the convolutions, while the final head keeps an explicit
entry for every gene location.

The head applies dropout to gene evidence, multiplies it by learned class-specific gene weights, sums over genes,
scales by `1/sqrt(G)`, and adds a class bias (`G` is the total number of feature pixels over all omics). The weights
start at `1/sqrt(G)`, so the initial readout averages evidence over genes. It returns class logits; the model uses
softmax probabilities for metrics and prediction.

### 4. Prepare each training epoch

Training batches are shuffled and contain the configured number of training samples (16 by default). Inputs are
converted from uint8 to float `[0,1]`; only training images are augmented. For each sample, one random draw chooses at
most one operation: Gaussian noise on non-empty pixels, CutMix, MixUp, SMOTE-style interpolation, or no change.
CutMix and interpolation partners are drawn from the same class, preventing label mixing. Geometric image
transformations such as flips and rotations are omitted because they would move genes away from their assigned
coordinates. Validation and test images are not augmented.

The classification objective is multi-class focal loss with γ=2, weighted by inverse class frequency computed from
the training labels. SGD uses momentum 0.9, Nesterov momentum, weight decay `1e-3`, and a learning rate warmed up
linearly for 10 epochs before cosine decay over the remaining epochs. The backbone is frozen for epochs 1–3 while
the projection layers and gene head learn; it is unfrozen at the start of epoch 4.

### 5. Add Grad-CAM guidance during training

With guidance enabled, training monitors the validation split to build a per-class mask of gene pixels associated
with “wrong reasons.” The first mask is built before epoch 18 training, then refreshed every three
epochs starting before epoch 21. Grad-CAM is computed for each validation sample's predicted class at the last retained feature
block. For correctly classified samples, the most negative gene-pixel evidence is considered a wrong reason; for
misclassified samples, the most positive evidence for the predicted wrong class is considered a wrong reason. The
top 22% of gene pixels per sample are selected, then a class mask retains pixels selected in more than 20% of that
class's validation samples. Empty pixels are excluded. The top 50% of features per omics by training-split ANOVA-F
rank are protected and removed from the mask.

Starting in epoch 19, the loss adds an input-gradient penalty covering every sample in the training batch. For each
sample, it penalizes the squared input gradient of the sum of the log probabilities across all classes, restricted to
that sample's class mask and normalized by the number of masked pixels. The penalty coefficient is 1000 by default.
To control memory use, penalty passes are evaluated in chunks of at most four samples; gradients are accumulated
chunk by chunk. The focal-loss pass still uses the full batch and updates BatchNorm running statistics once, while
the penalty passes use chunk batch statistics without updating the running statistics. The parameter gradient is
computed with a forward-mode Jacobian-vector product.

### 6. Validate each epoch and produce the final fold model

After every epoch, the current model is evaluated on the unaugmented validation split. Loss, accuracy, macro F1,
ROC-AUC, balanced accuracy, learning rate, and guidance penalty are recorded. Validation results guide the Grad-CAM
mask and provide monitoring only; no best-validation checkpoint is selected.

Starting after epoch 30, the weights after epochs 31–50 are added to a stochastic weight average of the same SGD
run. At the end of training, BatchNorm statistics are recalculated over the training images using the averaged
weights. This SWA model in evaluation mode is the fold model used for test prediction. If training diverges before
SWA weights are available, the last usable weights are returned. The held-out test fold is evaluated after training
and is not used to fit layouts, update model weights, choose epochs, or build guidance masks.

## Model architecture

The classifier is a gene-indexed, multi-omics CNN. Each omics image has its own convolutional trunk, and the final
prediction head combines class evidence sampled at the coordinates assigned to individual genes. The head does not
pool the image globally and does not read raw input pixels directly.

### Data flow

1. **Input tensor:** a batch has shape `B × O × 240 × 240`, where `O` is the number of omics channels (three by
   default: mRNA, methylation, and CNV). The image-generation phase gives each gene a fixed `(row, column)` coordinate
   within its omics-specific layout; empty pixels contain no gene and are not included in the classifier head.
2. **Independent trunks:** each channel is routed to its own copy of EfficientNet-B1's stem, batch normalization,
   and blocks through the deepest requested feature level. All copies begin with identical ImageNet-pretrained
   weights. The RGB stem kernel is adapted to one input channel by summing its three pretrained channel kernels.
   Trunks do not share activations or mix omics layouts, although training updates each copy independently.
3. **Multi-scale features:** by default, timm feature levels 2 and 3 are retained. At 240×240 input resolution they
   produce 30×30 (stride 8) and 15×15 (stride 16) feature maps. These are intermediate convolutional features;
   later EfficientNet blocks are not needed by the default head.
4. **Class-evidence maps:** for each retained level and each omics trunk, a learned 1×1 convolution maps the feature
   channels to `K` channels, one for each class. The result is a spatial evidence map for every class.
5. **Gene-coordinate sampling:** at each gene's image coordinate, the corresponding class map is sampled with
   bilinear interpolation using the same `align_corners=False` convention as PyTorch interpolation. The sampled
   evidence from all selected levels is added, yielding `z[b, k, g]`: the evidence for class `k` at gene `g` in sample
   `b`. Gene entries are concatenated in omics order.
6. **Gene-weighted classifier:** dropout (default 0.6) is applied to the gene evidence. A learned weight for every
   class–gene pair scales each entry; the weighted gene sum is divided by `sqrt(G)` and a learned class bias is added,
   where `G` is the total number of gene pixels across the omics inputs. The class–gene weights initialize to
   `1/sqrt(G)`, so the initial head is an average of the gene evidence. The output is `B × K` logits for softmax
   classification.

In compact form, with `L` readout levels, gene coordinate `pos_g`, and class-evidence map `M_l`:

```text
z[b, k, g] = sum over l of M_l[b, k](pos_g)
logit[b, k] = sum over g of (dropout(z[b, k, g]) * w[k, g]) / sqrt(G) + bias[k]
```

This makes the learned decision head directly inspectable by gene coordinate: each gene contributes sampled CNN
evidence and has a class-specific readout weight. It is not a linear model over gene expression values, because the
evidence comes from learned convolutional features and their local spatial context.

### Training and guidance

- **Training:** focal loss (γ 2) with inverse-frequency class weights; class-aware augmentation (noise, CutMix / MixUp
  / SMOTE within a class). SGD (Nesterov, lr 0.01, weight decay 1e-3) with a 10-epoch warm-up then cosine over 50
  epochs, batch 16. The backbone is frozen for the first 3 epochs; the projection and gene-weighted classifier head
  train from the start.
- **Fold model:** the average of the weights after epochs 31–50 of the same run (SWA), with BatchNorm statistics
  re-estimated. Raw softmax probabilities are used, with no calibration and no selection on the validation split.
- **Guidance:** a Grad-CAM mask of the predicted class on the validation split, from the last kept stage. Built after
  epoch 18 and rebuilt every 3 epochs from epoch 21. For each sample it takes the top 22% of its gene pixels by
  "wrong-reason" score: evidence against the true class if the prediction is right, evidence for the wrong class if
  not. One mask per class keeps pixels selected in more than 20% of that class's samples; gene pixels only. The top
  50% of each omics' genes by training-split ANOVA F are never masked.
- **Penalty, from epoch 19:** `λ = 1000 × mean(||∇ₓS ⊙ m||² / |m|)`, where `S = Σₖ log p(k|x)`. It covers every
  sample in the batch and is evaluated in chunks of at most 4 to bound memory. Penalty passes use training-mode
  BatchNorm batch statistics without updating running statistics; the focal-loss pass uses the full batch and updates
  them once. The parameter gradient uses one forward-mode (JVP) pass per chunk.

### Evaluation

- Repeated stratified cross-validation with 6 seeds × 5 outer folds (20% test). The remaining 80% is split into 64%
  train and 16% validation. Each sample is tested once per seed.
## Setup

```
pip install -r requirements.txt
```

R ≥ 4.0 is needed for phase 7. Once, in R:

```
install.packages("BiocManager")
BiocManager::install(c("clusterProfiler", "org.Hs.eg.db", "enrichplot", "ggplot2"))
```

Without R, phase 7 is skipped with a note. The data location is described in `data/README.md`.

## Usage

```
python run_pipeline.py                                   # config.yaml, phases 1-7
python run_pipeline.py --phases 3 4 5 6 7                # downstream of a finished training
python run_pipeline.py --seeds 12 3 --out runs/dev       # two seeds, another run directory
python run_pipeline.py --set guidance.enabled=false --out runs/no_guidance     # the same model without guidance
python tests/test_pipeline.py                            # 9 checks incl. an end-to-end run of phases 1-6 (CPU)
```

- **Settings:** every setting is in `config.yaml`, documented there. `--set section.key=value` overrides any of them.
- **Rejected settings:** unknown keys and invalid values are refused.
- **Mixed runs:** a run directory refuses to mix folds made with different settings.

## Run directory (`runs/<name>/`)

| Path | Content |
|---|---|
| `config_resolved.yaml`, `run.log`, `dataset_info.json` | the settings, the log, the class counts |
| `1_images/dataset.npz`, `seed_<s>/splits.json` | sample IDs, labels, feature names; the train / val / test indices |
| `1_images/seed_<s>/fold_<f>/` | `images.npz` (uint8, ~12 MB), `layout.npz`, `gene_coordinates_<omics>.csv`, `anova_rank.npz` |
| `2_training/summary.md` | test metrics: mean ± std over the 30 fold models, and pooled out-of-fold per seed; also the multi-seed ensemble and the mask check |
| `2_training/` (other files) | `fold_metrics.csv`, `seed_metrics.csv`, `oof_predictions_all_seeds.csv`, `mask_check.csv` |
| `2_training/seed_<s>/fold_<f>/` | `predictions.csv`, `history.csv`, `fold_result.json`, `model.pt`, `gene_attributions.npz`, `guidance_mask.npy` |
| `3_selected_genes_top400/` | `label_<subtype>_top_400_<sign>.csv`, `all_selected_features.csv`, `selection_stability_across_seeds.csv`, `background_features.csv`, `report.txt` |
| `4_merged_genes/` | `unique_genes_omics.csv`, `pam50_overlap.csv`, `report.txt` |
| `5_filtered_omics/` | `<omics file>_selected.csv`, `labels.csv` |
| `6_pathway/` | `MSigDB_Hallmark_2020_<list>.csv` (every tested set), `summary.csv` |
| `7_go_kegg/` | `GO_BP_<subtype>_positive.csv`, `KEGG_<subtype>_positive.csv`, dot plots, `go_kegg_enrichment_summary.csv` |

## Differences from DeepCamCS

| | DeepCamCS-main | Here |
|---|---|---|
| Image layout fitted on | all samples, test included | the training split of each fold |
| Pixel scaling | the lowest gene value equals the empty background | p5–p95 clip; 0 reserved for empty pixels |
| Model | EfficientNet-B1, global average pooling | one trunk per omics, readout at every gene's pixel |
| Guidance | one Grad-CAM mask; penalty on ∇ₓ Σ_c log p_c, double backward | per-class gene-only mask, ANOVA-protected genes; penalty on all-class log probabilities; exact JVP gradient on every batch sample in chunks of 4 |
| Fold model | best validation F1 | SWA of epochs 31–50 (no selection on the validation split) |
| Evaluation | one 10% holdout, one seed | 6 seeds × 5 outer folds, every sample tested once per seed |
| Phase 4 | PAM50 overlap over all omics | per gene-level omics and subtype; methylation probes and CNV segments are not genes |
| Phase 6 | Enrichr web service (the gene list is uploaded), genome background | local hypergeometric test against the measured genes; only the gene-set library is downloaded, once, into `cache/` |
| Phase 7 | genome background | the measured genes as the universe |

## Verification

The settings in `config.yaml` are those of `omics_gradcam_pipeline/runs/brca_gene_guided`.

- **Phase 1:** the layouts and gene coordinates of all 5 folds of seed 12 are identical to that run's.
- **Phases 3–7:** `runs/brca_gene_guided_imported/` holds that run's 30 folds of attributions, with `2_training/`
  imported; see `IMPORTED.txt` there. Phase 3 reproduces its gene lists and stability table exactly, and phase 7 its
  GO / KEGG counts. Phases 4–6 are new for that run:
  - all 13 PAM50 genes present in the mRNA data were selected;
  - Hallmark: *Estrogen Response Early / Late* is enriched in every subtype's list. The pooled list adds
    *Epithelial–Mesenchymal Transition*, *Interferon Gamma Response* and *UV Response Down*.
- **Phase 2:** checked on the GPU against fold 1 of seed 12 (see the note at the end of this file).

That run's results (30 folds): accuracy 85.23 ± 3.44, macro F1 84.30 ± 3.69, ROC-AUC 0.966. The 6-seed
ensemble reaches 87.45 / 87.25.

## Run time and memory (RTX-class 16 GB GPU)

- **Phase 1:** about 35 s per fold (UMAP).
- **Phase 2:** about 13 minutes per fold, so about 6.5 hours for 30 folds. Guided epochs take about 21 s and
  unguided ones about 3 s.
  - The guided step peaks at 13.8 GB. 6 penalised samples per batch do not fit.
  - `--gpu-memory-fraction` (default 0.9) caps PyTorch. Without the cap, Windows spills into system RAM and
    training becomes 50–100× slower.
- **Phases 3–7:** about 1 minute together.
