# WP6 — Feature ablation for fuzzy–Bayesian classifiers

This directory implements the first WP6 experiment for the potato-blight paper: leave-one-environmental-predictor-out ablations of PW-FBI (empirical configuration priors) and UP-FBI (uniform configuration weighting). Source design follows the validated `WP3_Integration_Ablation` implementation.

## Run

```bash
python -m pip install numpy pandas scikit-learn openpyxl
python feature_ablation.py --data 'Disease with Weather(10).xlsx' --folds grouped_folds_corrected_reference.csv --out results
```

The source dataset is intentionally excluded. It must be supplied in its **original 4,020-row order**, without reordering. Expected SHA-256 for the particular supplied workbook: `fadb85d4d9f76de6a3022574ac359b33aed7e75a9e8bec1ae0c0195798bcf2fd`. Expected reference folds SHA-256: `a43f212d8f6a1a51037476891806c25aa35f60c952834cc0807a5bf0a45e70d0`.

## Experiment

Four prespecified feature subsets: all three (Temperature, Humidity, Visibility); minus Temperature; minus Humidity; minus Visibility. The same original five test folds are held fixed, with sizes 805, 805, 803, 804 and 803. No identical *three-feature* predictor triple appears simultaneously in training and test. **Reduced-feature pairs may overlap across these folds**; this is a paired feature-ablation study under the original grouping, NOT a test of generalization to entirely unseen reduced-feature combinations.

For each training fold and feature subset: compute tertile thresholds on training rows; assign three states per feature; fit each Gaussian membership with training-state mean and population SD; estimate the configuration prior and two-class disease conditional table; apply BDeu-like cell smoothing with ESS 5 and `alpha = 5/(K*2)` where K is 27 for all features or 9 for two. For each held-out test row compute the fuzzy compatibility products, normalize either after multiplying by empirical prior (PW-FBI) or directly (UP-FBI), and take the mixture over disease probabilities. Late Blight = original label 0, positive class for AUC, Brier, log-loss and recall. Classification threshold 0.5 with training-majority tie breaking.

All metrics are reported as **unweighted means over five folds** with sample SD available in `results/summary_metrics.csv`. No p-values, confidence intervals or significance claims. The results are **descriptive** feature ablations, not causal importance measures. Altering the number of configuration cells changes model granularity and BDeu cell pseudocount, as documented.

## Integrity checks and outputs

- `feature_ablation.py` — runnable original-script-based feature-ablation implementation.
- `grouped_folds_corrected_reference.csv` — fixed outer partition assignment.
- `results/fold_metrics.csv` — 40 fold/model/variant records.
- `results/summary_metrics.csv` — eight model/variant summaries and changes against full model.
- `results/oof_predictions.csv` — 32,160 predictions (4,020 per model/variant).
- `results/protocol.json` — software versions, model settings and limitations.

The full-feature PW-FBI and UP-FBI metrics reproduced the previously reported WP3 results to six decimal places (PW-FBI accuracy 0.919657, AUC 0.981043, Brier 0.060316; UP-FBI accuracy 0.951488, AUC 0.981678, Brier 0.044499).

## Interpretation

Dropping Visibility produced the largest increases in Brier score and log-loss in both models. All three features contributed to UP-FBI accuracy and proper scoring metrics. In PW-FBI, removing Temperature or Humidity improved classification accuracy slightly but worsened ROC-AUC and proper scoring metrics. These findings do **not** demonstrate a causal or universal role for Visibility, especially absent independently verified dataset provenance, weather units and farm/season holdouts.
