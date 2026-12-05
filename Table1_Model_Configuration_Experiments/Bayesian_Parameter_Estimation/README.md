# Table 1 — Bayesian parameter-estimation audit

This independent reproducibility component compares **MLE, K2, BDeu (ESS=1,5,10,20)** for the **27-cell direct conditional configuration classifier** (three weather features, three training-only tertile bins each). The task is binary **Early versus Late Blight classification**, not disease occurrence prediction.

- Dataset: Kaggle *Potato Leaf Disease Based on Weather Details* (4020 rows), not redistributed in this package. Obtain the specific worksheet used in the manuscript and preserve original row order. This script needs `Temperature`, `Humidity`, `Visibility`, `Disease in number`. The input supplied to this audit was `Disease with Weather(10).xlsx`.
- Outcomes: label **0 = Late Blight**, **1 = Early Blight**. Reported AUC and probability refer to **Early Blight (class 1)**; for Late Blight probability use `1 - p_early`.
- `grouped_folds_corrected_reference.csv` is a fixed row-index-to-fold map. Every exact raw (Temperature, Humidity, Visibility) tuple belongs entirely to one fold; numerical thresholds are fitted only on the corresponding training partition. Grouped validation cannot establish temporal or geographic generalizability.
- Parameter estimator comparison: MLE additive pseudocount 0, K2 pseudocount 1 per class per configuration, BDeu pseudocount ESS/(2 × 27) per class/configuration. The latter matches the reference notebook. Unseen MLE configurations get a neutral 0.5 probability and class ties resolve to the majority class in the fold's training set.
- `parameter_estimation.py` compares all estimators on the same five outer folds and writes full fold metrics, out-of-fold predictions, threshold data, pooled scores and estimator differences.
- `nested_parameter_selection.py` performs **separate** 3-inner/5-outer grouped selection of estimator + ESS by minimum *mean inner-fold log-loss*. This is an estimator-only selection exercise: it does not validate joint selection of every Table 1 design choice. Each outer training set is partitioned using `StratifiedGroupKFold(..., random_state=42)`. Held-out outer labels are never used to choose smoothing.
- **No claim that BDeu ESS=5 is optimal:** the nested analysis selected K2 in 2 folds and BDeu ESS=20 in 3 folds. The manuscript's ESS=5 is a fixed protocol setting that requires its own rationale.
- The candidate models share identical **class predictions** in these folds despite non-identical probabilities. Evaluate log-loss and Brier alongside accuracy. Don't claim selection based on accuracy.
- Data are not included to avoid redistributing a third-party dataset.

## Usage

```bash
pip install -r requirements.txt
python parameter_estimation.py --data '/path/to/Disease with Weather.xlsx' --folds grouped_folds_corrected_reference.csv --output results
python nested_parameter_selection.py --data '/path/to/Disease with Weather.xlsx' --folds grouped_folds_corrected_reference.csv --output results
python -m unittest discover -s tests -v
```

## Results overview

The original audit's fold-mean accuracy is **0.916424 for every estimator**. Fold-mean log-loss: MLE 0.226573, K2 0.204466, BDeu(5) 0.204612, BDeu(20) 0.204081. Fold-mean Brier: BDeu(5) 0.059718, BDeu(10) 0.059707. Differences should not be interpreted as significant without paired uncertainty intervals. Nested model-selection mean accuracy 0.916424 and mean log-loss 0.204561.

## Status

Independent parameter-estimator component, not yet a fully jointly nested Table 1 model-configuration study. Preserve historical experiment outputs separately; do not silently overwrite them.
