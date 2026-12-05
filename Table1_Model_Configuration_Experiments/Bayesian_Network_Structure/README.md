# Table 1 — Bayesian structure selection (nested grouped evaluation)

## Scope
This package evaluates structure selection among four discrete Bayesian classifiers: a direct 27-configuration conditional disease table, Naive Bayes, Tree-Augmented Naive Bayes (TAN), and a general four-node BIC hill-climbed Bayesian network.

**This is a new reconstruction for the manuscript revision, not a reproduction of the historical Table 1 quartile/MLE structure study.** It holds discretisation at training-only tertiles and parameter estimation at BDeu with equivalent sample size 5 to isolate network structure. It does **not** provide nested selection over all Table 1 choices (membership shape, weighting, estimators, discretisation). The direct configuration table is not treated as a fully factorised four-node BN.

## Dataset and splits
Use the separately available source spreadsheet `Disease with Weather(10).xlsx` (4020 observations) in the same row order as the included `grouped_folds_corrected_reference.csv`. The full dataset is **not** bundled. Source columns: `Temperature`, `Humidity`, `Visibility`, `Disease in number`. Label convention: 0 = Late Blight; 1 = Early Blight. Dataset and split SHA256 hashes are recorded in `results/summary.json`.

Outer evaluation uses the existing corrected five grouped folds. Each inner split is generated from **outer-training data only** using `StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)` and grouping by exact raw predictor triples. In each inner and outer training partition, tertile boundaries are fitted using training values alone. All model parameters, including TAN edges and BIC hill-climbed DAG edges, are trained anew within their own training partitions.

## Selection and evaluation
Candidates are selected by **unweighted mean inner-fold log-loss** (a proper scoring rule). The selected structure is refit on the full outer training partition and evaluated once on the outer holdout. The dataset contains some contradictory target labels for identical raw predictor triples; grouped splits control overlap of configurations across train and test but do not fix label ambiguity.

The general network is a fully discrete 4-node DAG fitted using a deterministic greedy add/remove/reverse hill climb on BIC, with unrestricted parents (maximum three) and BDeu-smoothed CPTs; this is **not** a pgmpy reproduction of the original historical experiment. The direct conditional table uses BDeu pseudocount 5/(27*2). The configuration probability estimates were not recalibrated. All models use the same training-only discretisation and ESS 5.

## Run

```bash
python -m pip install -r requirements.txt
python nested_structure_selection.py \
  --dataset '/path/to/Disease with Weather(10).xlsx' \
  --splits grouped_folds_corrected_reference.csv \
  --output results
pytest -q tests/test_nested.py
```

The scripts `compare_structures.py`, `compare_tan.py`, `compare_general_bic.py` are shared fitting components. Nested selection is implemented in `nested_structure_selection.py`.

## Reproduced output

Five outer folds selected the following structures:

| Outer fold | Selected candidate |
|---|---|
| 1 | Direct configuration |
| 2 | TAN |
| 3 | TAN |
| 4 | TAN |
| 5 | TAN |

Outer fold mean accuracy = **0.916424**, AUC (Early Blight positive) = **0.967747**, log-loss = **0.204221**, Brier = **0.059783**. This is the performance of a **nested selection procedure**, not the cross-validated score of one fixed architecture. Pooled OOF AUC differs from mean fold AUC and is recorded separately in `summary.json`.

Saved files: `inner_fold_metrics.csv` (all 60 inner evaluations), `selected_structures.csv` (selection and inner scores), `outer_fold_metrics.csv` (five outer evaluations), `nested_oof_predictions.csv` (4020 held-out predictions), `summary.json` (aggregate, versions, hashes), `run_log.txt`.

## Interpretation
TAN was selected in 4/5 outer folds using inner log-loss. These results do **not** justify asserting that the direct configuration model is the best predictive structure. The existing direct model can be retained for its explicit compatibility with the hybrid soft-configuration interface, but that is an architecture/interface rationale, not a superior predictive-score claim. Additional model-selection experiments and external validation remain outstanding.
