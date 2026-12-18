# Reviewer 4 reproducibility package — M1 and M3

This package contains the **final analyses** supporting the manuscript revisions for Reviewer 4, Major Comments **M1** (statistical uncertainty) and **M3** (nonlinguistic Gaussian-centroid control). It excludes earlier exploratory kernel variants.

## Inputs

- `data/Disease with Weather.xlsx`: original observations (4020 rows; Temperature, Humidity, Visibility and binary disease outcome).
- `data/grouped_folds.csv`: fixed outer folds, one row per dataset observation (`Row_Index` is zero-based). Identical predictor triples remain in the same fold.

These data are provided for internal / authorized repository publication. **Verify permission to redistribute the source dataset** before pushing a public GitHub repository.

## Environment

Python 3.10+ recommended. Install dependencies with `pip install -r requirements.txt`. For definitive reproducibility, record the exact environment versions when publishing the revision. No test-fold parameter fitting is performed.

## Reproduce (run from repository root)

```bash
python experiments/M3_gaussian_kernel_control/run_control.py
python experiments/M3_gaussian_kernel_control/run_cluster_bootstrap.py
python experiments/M1_statistical_uncertainty/run_reconstruction.py
python experiments/M1_statistical_uncertainty/run_inference.py
python experiments/M1_statistical_uncertainty/run_paired_bootstrap.py
```

**Order matters:** the M1 reconstruction takes UP-FBI out-of-fold predictions from the verified M3 control script. The M3 control has no dependency on M1. Existing CSV outputs are included to permit inspection without rerunning.

### M3 — nonlinguistic Gaussian-kernel control

Within each outer training fold: training-only standardization, 27 tertile cells, empirical joint-cell centroids for occupied cells, training-derived marginal fallback centres for empty cells, and a single isotropic Gaussian bandwidth based on pooled training within-cell dispersion. Only the compatibility weights are changed; the 27-cell BDeu conditional disease probabilities (ESS = 5) and evaluation folds are unchanged. Script outputs are in `experiments/M3_gaussian_kernel_control/results/`.

Reference five-fold means (UP-FBI / kernel): accuracy 0.9515 / 0.9629; ROC-AUC 0.9817 / 0.9816; log-loss 0.1717 / 0.1424; Brier 0.0445 / 0.0347. Cluster-bootstrap intervals are **exploratory** and conditional on fixed out-of-fold predictions.

### M1 — statistical uncertainty

Reconstructs UP-FBI, NFRS, HDBC, and nested grouped-CV logistic regression predictions on the same outer folds; computes 2,000 observation-level pooled-OOF percentile bootstrap intervals, two-sided exact paired McNemar tests, paired DeLong AUC comparisons, and paired percentile-bootstrap differences. Scripts and outputs are in `experiments/M1_statistical_uncertainty/`.

The manuscript's primary reported performance values are **unweighted five-fold means**; pooled-OOF AUCs may differ from these means. Observation-level bootstrap intervals and DeLong/McNemar tests do not fully account for repeated predictor triples, temporal dependence, or model-refit variation. This analysis is conditional on the supplied fixed predictions and dataset.

## File integrity

The published results were computed on the supplied corrected folds. Store the exact Git commit hash and data/folds checksums in your manuscript/reproducibility notes when releasing, and publish an updated Zenodo version after verifying reproducibility and permission for public data redistribution.
