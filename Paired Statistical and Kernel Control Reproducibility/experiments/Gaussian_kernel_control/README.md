# M3 — Standardized-cell-centroid Gaussian-kernel control

This is the **literal centroid-based** implementation requested by Reviewer 4, not the earlier exploratory marginal-centre kernel.

- `run_control.py`: reproduces UP-FBI and a purely numeric 27-cell Gaussian-centroid soft-weighting control on the fixed outer folds. Centroids, standardization, bandwidth and fallback centres use training observations only. Empty cells retain the training-derived marginal fallback centres (documented in the Methodology).
- `run_cluster_bootstrap.py`: descriptive paired 2,000-resample cluster bootstrap, clustering on identical three-predictor values. Output in `results/`.

The original configuration partition and BDeu-smoothed conditional disease probabilities are **held fixed**. Therefore, this is a control for the weighting mechanism; it is not an entirely new, semantics-free discretization design. Results should not be interpreted as showing that linguistic representation has no interpretability value.
