# FreeSurfer Morphometric & Topological Quality Control (QC)

Reproducible code and manuscript source for evaluating automated morphometric and topological features against consensus visual quality control in FreeSurfer v8.2.0 structural MRI reconstructions (Cam-CAN cohort, N = 653, 629 pass / 24 fail).

## Pipeline Overview

1. **Euler Defect Extraction (`euler.sh`)**: Computes left and right hemispheric Euler numbers from `surf/lh.orig.nofix` and `surf/rh.orig.nofix` via `mris_euler_number`.
2. **Feature Engineering (`engin_fs.py`)**: Derives scale-normalized regional volumes (`V / eTIV`), bilateral asymmetry indices, global tissue fractions, and anatomical plausibility ratios alongside baseline covariates.
3. **Univariate & Manifold QC Analysis (`free_surf.py`)**: Computes pooled Cohen's $d$, two-sided Mann-Whitney $U$ tests with Benjamini-Hochberg FDR correction, PCA/UMAP embeddings, allometric scaling plots, and LaTeX summary tables.
4. **Supervised & Unsupervised ML Triage (`qc_ml_pipeline.py`)**: Benchmarks $L_2$-regularized Logistic Regression, a constrained Decision Tree (`max_depth=3`), Random Forest, and XGBoost under repeated stratified $k$-fold cross-validation (`5 x 20` splits) with 95% bootstrap confidence intervals, compares against an Isolation Forest baseline, computes TreeSHAP attributions, and derives three-tier out-of-fold review thresholds.

## Repository Structure

```text
.
├── euler.sh               # Hemispheric Euler defect extraction script
├── engin_fs.py            # Morphometric feature engineering CLI
├── free_surf.py           # Univariate statistics, manifolds, and QC plots
└── qc_ml_pipeline.py      # Cross-validated ML benchmarking, SHAP, and triage
```
