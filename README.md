# Readout-guided per-omics gene-readout CNN with a strongest-rival penalty, in the seven phases of DeepCamCS

Multi-omics subtype classification (TCGA BRCA, PAM50: Basal, Her2, LumA, LumB) and biomarker discovery.

1. Each sample's mRNA, methylation and CNV profiles are drawn as a 3-channel image.
2. An EfficientNet-B1 with one trunk per omics reads the class evidence at every gene's pixel. The logits are a
   sum over genes, so every gene's exact contribution to every class is known.
3. From epoch 19, an input-gradient penalty stops the decision "true class vs its strongest rival class" from
   depending on genes the model uses for the wrong reasons. Those genes are found from the exact gene
   contributions on the validation split (the readout mask).
4. Integrated Gradients then rank the genes per subtype, and the selected genes go through PAM50, Hallmark and
   GO / KEGG analysis.

This folder holds only the method of `omics_gradcam_pipeline/runs/brca_gene_rival` ("the rival version"),
organised in the phases of `DeepCamCS-main`. On the same data and settings it gives the same results as that run
(see [Verification](#verification)).

## Phases

| Phase | Module (`rival_guided/`) | DeepCamCS | What it does | Output |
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

## The method (fixed in the code)

- **Model:** EfficientNet-B1 (timm, ImageNet weights), one trunk per omics: stem and stages 1–5, input 1 channel.
  - A 1×1 convolution turns the stage-3 (30×30×40) and stage-5 (15×15×112) feature maps into one
    class-evidence map per class.
  - These maps are read at every gene's pixel by bilinear interpolation, then pass dropout 0.6 and a gene-weighted
    sum: logit_k = Σ_g w_kg · z_kg / √G + b_k. The classifier never sees input pixels.
  - Because the logit is a sum over genes, w_kg · z_kg / √G is each gene's exact contribution to class k
    (`model.gene_contributions`).
- **Training:**
  - Focal loss (γ 2) with inverse-frequency class weights; class-aware augmentation (noise, CutMix / MixUp / SMOTE
    within a class).
  - SGD (Nesterov, lr 0.01, weight decay 1e-3) with a 10-epoch warm-up then cosine over 50 epochs, batch 16,
    backbone frozen for the first 3 epochs.
  - Fold model: the average of the weights after epochs 31–50 of the same run (SWA), with BatchNorm statistics
    re-estimated.
  - Raw softmax probabilities, no calibration. Nothing is selected on the validation split.
- **Guidance mask (readout):**
  - Built at epoch 18 on the validation split, then rebuilt at epoch 22 and every 3 epochs after that (25, …, 49).
  - Score: each gene's exact contribution to the predicted-class logit, placed at the gene's pixel.
  - For each sample it takes the top 22% of its gene pixels by "wrong-reason" score: evidence against the true class
    if the prediction is right, evidence for the wrong class if not.
  - One mask per class keeps the pixels picked in more than 20% of that class's samples; gene pixels only. The top
    50% of each omics' genes by ANOVA F on the training split are never masked.
- **Penalty (strongest rival):** from epoch 19, λ × the mean over samples of ‖∇ₓS ⊙ m‖² / |m|, with the mask m of
  the sample's class.
  - S = log p(y|x) − log p(r|x) = z_y − z_r, where r is the sample's highest-scoring class other than its own
    class y. r is chosen from the current prediction, once per step, and not differentiated.
  - No class names are needed. On BRCA the rival is LumB for 97% of LumA samples and LumA for 92% of LumB samples;
    Basal's rival is Her2 (88%), Her2's is LumB (56%), Basal (29%) or LumA (16%).
  - λ = 1000, ramped up from 0 over epochs 19–23 (a little with every batch), then constant.
  - It is computed on 4 random samples of each batch, in training mode, with BatchNorm running statistics left
    untouched. Its gradient is exact, from one forward-mode (JVP) pass; double backward is about 40× slower for
    depthwise convolutions. The focal loss uses the whole batch.
- **Evaluation:** repeated stratified CV with 6 seeds × 5 outer folds (20% test). The rest of each fold is split
  64% train / 16% validation. Every sample is tested once per seed.

## Results of the run (`omics_gradcam_pipeline/runs/brca_gene_rival`, 30 folds)

| Metric | Mean ± SD over the 30 fold models | 6-seed ensemble |
|---|---|---|
| Accuracy (%) | 86.44 ± 3.69 | 87.96 |
| Macro F1 (%) | 85.90 ± 3.77 | 87.44 |
| Balanced accuracy (%) | 86.68 ± 4.12 | 88.34 |
| MCC | 0.796 ± 0.056 | 0.817 |
| ROC-AUC (OvR, macro) | 0.971 ± 0.011 | 0.978 |
| NLL | 0.392 ± 0.041 | 0.379 |

- **Per class F1** (pooled): Basal 98.3, Her2 81.3, LumA 88.7, LumB 75.3.
- **Calibration:** underconfident (mean confidence 0.756 at 86.4% accuracy). One temperature per fold fitted on the
  validation split (0.57 on average) lowers the NLL to 0.345 without changing any prediction.
- **Gene lists:** seed stability (mean pairwise Jaccard of the top-400 lists) 0.329 for mRNA positive lists, 0.233
  over all 24 lists. All 13 PAM50 genes in the mRNA data are selected. GO BP / KEGG: Basal 3 / 1 terms (tube
  formation; estrogen signaling pathway), none for the other subtypes.
- **Compared on the same 30 folds** (paired Wilcoxon): against the LumA/LumB pair penalty, accuracy −0.61 (p 0.23)
  and macro F1 −0.07 (p 0.98); against the same model without guidance, accuracy +1.16 (p 0.15) and macro F1 +2.02
  (p 0.013). Its gene lists are the most stable of all variants (pair 0.267, no guidance 0.173).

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
python tests/test_pipeline.py                            # 12 checks incl. an end-to-end run of phases 1-6 (CPU)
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
| `2_training/seed_<s>/fold_<f>/` | `predictions.csv`, `history.csv` (incl. the penalty value `train_reg` and `lambda` per epoch), `fold_result.json`, `model.pt`, `gene_attributions.npz`, `guidance_mask.npy` |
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
| Guidance mask | one Grad-CAM mask | per-class readout mask (exact gene contributions), gene pixels only, ANOVA-protected genes |
| Penalty | ∇ₓ Σ_c log p_c, double backward, full strength at once | ∇ₓ [log p(y) − log p(rival)], exact JVP gradient on 4 samples per batch, λ ramped up over 5 epochs |
| Fold model | best validation F1 | SWA of epochs 31–50 (no selection on the validation split) |
| Evaluation | one 10% holdout, one seed | 6 seeds × 5 outer folds, every sample tested once per seed |
| Phase 4 | PAM50 overlap over all omics | per gene-level omics and subtype; methylation probes and CNV segments are not genes |
| Phase 6 | Enrichr web service (the gene list is uploaded), genome background | local hypergeometric test against the measured genes; only the gene-set library is downloaded, once, into `cache/` |
| Phase 7 | genome background | the measured genes as the universe |

## Verification

The settings in `config.yaml` are those of `omics_gradcam_pipeline/runs/brca_gene_rival`. Checked on 2026-11-30:

- **Tests:** `python tests/test_pipeline.py` passes all 12 checks, among them:
  - the exact (JVP) gradient of the rival-margin penalty equals the double-backward gradient;
  - the readout map summed over the genes, plus the bias, gives the logit;
  - the rival objective and the λ warm-up schedule;
  - an end-to-end run of phases 1–6 on synthetic data.
- **Phase 1:** for all 5 folds of seed 12, the layouts, gene coordinates and train / validation / test splits are
  identical to that run's (the splits are stored here as indices, there as sample IDs).
- **Phase 2:** seed 12 fold 1 was trained on the GPU from phase 1's images (TF32 on, memory fraction 0.9) and
  compared with `omics_gradcam_pipeline/runs/brca_gene_rival/seed_12/fold_1`. The run is in `runs/verify_s12/`.
  - **Predictions:** the same class for all 285 validation and test samples; the largest probability difference
    is 0.0.
  - **Training history:** every epoch's losses, accuracies, penalty value and λ are identical.
  - **Masks:** all 11 mask builds (epoch, validation accuracy, mask size) and the final mask are identical.
  - **Attributions:** the Integrated Gradients of all three omics differ by at most 0.0.
  - **Test results:** accuracy 87.34%, macro F1 87.18%, the same as that fold of the original run. The fold took
    12.5 minutes.
  - Only this fold was retrained. GPU runs of the gene head can carry about 1e-7 of float noise from the backward
    pass, so other folds may differ at that level.
- **Phases 3–7:** `runs/brca_gene_rival_imported/` holds that run's 30 folds of attributions, with `2_training/`
  imported (see `IMPORTED.txt` there).
  - Phase 3 reproduces the 8 top-400 lists and the stability table exactly.
  - Phase 4 reproduces the 4,977 selected (gene, omics) pairs; all 13 PAM50 genes in the mRNA data are selected.
  - Phase 7 reproduces the GO / KEGG counts: Basal 3 GO BP terms and 1 KEGG pathway, none for the other subtypes.
  - Phase 6 is new for this run. *Estrogen Response Early / Late* is enriched in the Basal, Her2 and LumA lists
    (Basal also *Androgen Response*), and *UV Response Down* in LumB. The pooled list has 10 sets, among them
    *mTORC1 Signaling*, *Epithelial–Mesenchymal Transition* and *p53 Pathway*.

## Run time and memory (RTX-class 16 GB GPU)

- **Phase 1:** about 35 s per fold (UMAP).
- **Phase 2:** about 11–13 minutes per fold, so about 5.5 hours for 30 folds. Guided epochs take about 21 s and
  unguided ones about 3 s.
  - The guided step peaks at about 14 GB. 6 penalised samples per batch do not fit.
  - `--gpu-memory-fraction` (default 0.9) caps PyTorch. Without the cap, Windows spills into system RAM and
    training becomes 50–100× slower.
- **Phases 3–7:** about 1 minute together.
