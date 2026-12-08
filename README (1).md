# WP5 — Recalibration under grouped cross-validation

Four fixed models: PW-FBI, UP-FBI, NFRS and HDBC. No inferential statistical tests.

## Inputs
Place original `Disease with Weather.xlsx` (4,020 observations, unchanged row order) next to the scripts. The dataset is intentionally not redistributed here. The grouped folds CSV is included. Original labels: Late Blight=0, Early Blight=1; for scoring Late Blight is positive.

## Reproduce
```
pip install -r requirements.txt
python wp5_recalibration.py
```
`wp5_recalibration.py` calls the unchanged model-fitting functions supplied in `integration_ablation.py`. On each outer fold, its three inner StratifiedGroupKFold partitions produce training-only held-out predictions used to train the post-hoc calibrators. Each base model is then refit to the entire outer training subset; Platt and isotonic models transform the outer held-out scores. Identical T/H/V triples do not cross inner or outer folds.

## Metrics
`mean_metrics.csv` is the unweighted mean of five outer fold metrics. `fold_metrics.csv` and `oof_predictions.csv` permit independent checks. Comparisons of Platt and isotonic on the outer test results are descriptive; this is **not** a nested method-selection procedure, so the better observed method must not be framed as independently optimized/tested.

## Interpretation limitations
NFRS outputs normalized support scores, not calibrated posterior probabilities. Post-hoc calibration estimates empirical reliability of scores on the available dataset; it does not turn fuzzy memberships into a Bayesian likelihood or establish transferability to external farms or seasons. We do not assert a clinical/agronomic operational decision benefit.
