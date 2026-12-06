# WP3 — Integration ablation experiments (no inferential statistics)

This package reproduces the four WP3 ablation configurations reported in the manuscript under the **corrected five grouped cross-validation folds**. Only **descriptive fold-level metrics and unweighted five-fold means** are included. There are **no statistical significance tests, paired comparisons, p-values, bootstrap confidence intervals, or inferential claims**.

## Models

- **PW-FBI:** prior-weighted fuzzy–Bayesian integration: `normalize(W * pi) @ CPT`.
- **UP-FBI:** uniform-prior fuzzy–Bayesian integration: `normalize(W) @ CPT`, also soft discretisation without empirical-prior weighting.
- **NFRS:** normalized fuzzy rule support: learned class consequents and confidence-weighted fuzzy rule activations; normalized class supports are **not assumed calibrated probabilities**.
- **HDBC:** hard-discretized Bayesian classifier: conditional class probabilities of the hard-assigned environmental configuration.

`W` is the 27-column matrix of Gaussian antecedent compatibilities; `pi` is the empirical frequency prior on 27 configurations; and `CPT` denotes the BDeu-smoothed conditional disease probabilities (equivalent sample size 5). Gaussian parameters, discretization thresholds, configuration frequencies, rule consequents and confidences, and disease probability tables are fitted **only on training observations** within each fold. The source label coding is Late Blight = 0, Early Blight = 1; evaluation treats Late Blight as the positive class.

## Data and partitions

Obtain the original 4,020-row *Disease with Weather* Excel workbook separately; the dataset is **not redistributed**. Preserve its original row order. The provided `grouped_folds_corrected_reference.csv` has `Row_Index` (zero-based) and `Fold` (1–5). The code verifies that every exact (Temperature, Humidity, Visibility) triple remains entirely within a single fold. Fold sizes are 805, 805, 803, 804, and 803.

## Reproduction

```bash
pip install -r requirements.txt
python integration_ablation.py --data "Disease with Weather(10).xlsx" --folds grouped_folds_corrected_reference.csv --out results
python validate_results.py
```

The dataset path may be replaced with the location of your copy of the original workbook. Outputs are `results/fold_metrics.csv`, `results/mean_metrics.csv`, `results/oof_predictions.csv`, and `results/protocol.json`. `validate_results.py` checks structure and consistency, not statistical hypotheses.

## Descriptive results: unweighted grouped-fold means

| Model | Accuracy | Macro-F1 | Late Blight recall | AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|---:|---:|
| PW-FBI | 0.9197 | 0.9188 | 0.8527 | 0.9810 | 0.2112 | 0.0603 |
| UP-FBI | 0.9515 | 0.9513 | 0.9253 | 0.9817 | 0.1717 | 0.0445 |
| NFRS | 0.9448 | 0.9445 | 0.9079 | 0.9811 | 0.3160 | 0.0475 |
| HDBC | 0.9164 | 0.9155 | 0.8475 | 0.9672 | 0.2046 | 0.0597 |

Accuracy, macro-F1, recall, and AUC are descriptive evaluation measures. Log-loss and Brier are computed for each method's normalized class scores; NFRS scores should not be interpreted as calibrated probabilities without additional calibration evidence.

## Scientific scope

This is a retrospective, component-level comparison using one weather-labelled dataset and a fixed evaluation protocol. The package does not establish superiority outside this dataset, validate fuzzy compatibilities as observation likelihoods, or demonstrate independent geographic/temporal generalization. Prior-tempering experiments are intentionally **not** included; the manuscript describes this only as a possible future research direction.
