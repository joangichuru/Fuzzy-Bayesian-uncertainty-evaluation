# M1 — Statistical uncertainty and paired comparisons

The scripts reconstruct four models on the identical corrected outer folds and calculate statistical intervals/tests over pooled out-of-fold (OOF) predictions.

1. `run_reconstruction.py`: NFRS, HDBC, logistic regression (nested grouped tuning), plus verified UP-FBI OOF predictions from the M3 control; saves `M1_pooled_OOF_predictions.csv` and fold checks.
2. `run_inference.py`: 2,000 bootstrap resamples (accuracy, AUC, log-loss, Brier), exact McNemar pairs, paired DeLong AUC tests.
3. `run_paired_bootstrap.py`: paired bootstrap intervals for metric differences.

**Dependency:** execute `../M3_gaussian_kernel_control/run_control.py` first. Existing outputs are included in `results/`.

Interpretation: accuracy and AUC comparisons answer different questions; significance does not imply a large practical effect. Report pooled AUCs separately from unweighted fold-mean AUCs. Bootstraps use observation-level sampling and are conditional on the fixed OOF predictions.
