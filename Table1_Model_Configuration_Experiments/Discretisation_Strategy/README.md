# Table 1 — 05 Discretisation strategy

This folder reproduces the comparison of **training-derived tertiles (1/3, 2/3)** with **training-derived Q1/Q3 cut points (0.25, 0.75)** for the direct 27-configuration conditional disease classifier. It is a *new corrected grouped-validation experiment*, not the historical preliminary single-split result. It does not alter the final manuscript evaluation or assert that discretisation was globally tuned together with all other model components.

## Method

- Input data: the original `Disease with Weather` Excel workbook, 4,020 observations, in its audited row order. The dataset is **not redistributed** here. Supply the source yourself.
- Features: `Temperature`, `Humidity`, `Visibility`; target: `Disease in number` (0 = Late Blight, 1 = Early Blight).
- Five **fixed corrected grouped folds**, supplied as `grouped_folds_corrected_reference.csv`. Raw identical feature triples never cross the train/test boundary.
- For each training fold, each cutpoint is learned **on the training data only**. The same 27 configuration cells and the same BDeu prior (equivalent sample size = 5, alpha = 5/54 per class/configuration) are used in both conditions. Class-probability ties are assigned to the majority training class.
- Nested experiment: three-fold `StratifiedGroupKFold` within each outer training fold, select the scheme using mean inner-fold **log-loss**, refit on the outer training split and score the outer holdout. The five outer folds never participate in selection.
- The AUC and probability scores use `p_early` (probability that the original label is 1). This choice makes AUC comparison consistent between methods; a later manuscript presentation with Late Blight as the positive class needs explicit consistent recoding.

## Reproduce

```bash
pip install -r requirements.txt
python discretisation.py --data "Disease with Weather.xlsx" --folds grouped_folds_corrected_reference.csv --output results
python -m unittest discover -s tests -v
```

Outputs include `outer_fold_metrics.csv`, `summary.csv`, `pooled_metrics.csv`, `out_of_fold_predictions.csv`, `thresholds_by_fold.csv`, `inner_fold_metrics.csv`, `selected_schemes.csv`, `nested_outer_metrics.csv`, `nested_oof_predictions.csv` and `metadata.json`.

### Observed mean five-fold results

| Scheme | Accuracy | Macro-F1 | AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|---:|
| Tertiles | 0.916424 | 0.915518 | 0.967222 | 0.204612 | 0.059718 |
| Q1/Q3 | 0.849008 | 0.843911 | 0.936222 | 0.285370 | 0.090945 |

Nested inner validation selected **tertiles in all five outer folds**; nested outer-fold mean accuracy = 0.916424, AUC = 0.967222, log-loss = 0.204612.

## Caveats

These are corrected grouped and nested discretisation comparisons for a fixed direct BN with BDeu ESS = 5. The nested experiment selects discretisation **only**, not the entire Table 1 model configuration. Mean fold metrics and pooled out-of-fold metrics are different aggregations. Dataset provenance and independent field generalisation remain limitations.
