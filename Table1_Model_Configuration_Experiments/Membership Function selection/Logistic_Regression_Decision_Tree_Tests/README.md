# WP4 — Logistic regression and decision-tree baselines

Reproducible conventional classifier comparison for the potato Early/Late Blight weather-label study. **No inferential statistics** (no p-values, tests, confidence intervals or paired comparisons) are included.

## Dataset and fixed partitions

- Input workbook: `Disease with Weather(10).xlsx`, sheet with 4,020 observations. Obtain it from the original Kaggle dataset supplied separately. The workbook is not redistributed in this archive.
- SHA-256 of verified original workbook: `fadb85d4d9f76de6a3022574ac359b33aed7e75a9e8bec1ae0c0195798bcf2fd`.
- Predictors: `Temperature`, `Humidity`, `Visibility` only.
- Target: `Disease in number`; original 0 = Late Blight, 1 = Early Blight. For metrics, **Late Blight is the positive class**.
- `grouped_folds_corrected_reference.csv` fixes the exact WP2 evaluation folds. It is indexed to the **original, unchanged workbook row order**. Fold sizes are 805, 805, 803, 804, 803. Exact predictor triples never cross outer fold boundaries.

## Protocol

- Five fixed **outer grouped** folds for evaluation; all 4,020 rows are tested once for each model.
- Within each outer training subset, three-fold `StratifiedGroupKFold(shuffle=True, random_state=42)` selects hyperparameters by ROC-AUC. Test data are not involved in tuning. Both inner and outer grouping use exact temperature–humidity–visibility triples.
- Logistic regression: `StandardScaler` inside a pipeline, `LogisticRegression(max_iter=2000, random_state=42)`, tuning C among 0.1, 1, 10.
- Decision tree: `DecisionTreeClassifier(random_state=42)`; tune `max_depth` among 3, 5, 8, unrestricted and `min_samples_leaf` among 1, 5, 20.
- Outputs: accuracy, macro-F1, Late Blight recall, AUC, log-loss and Brier score; **unweighted mean** across five outer folds.
- No post-hoc calibration or probability clipping; decision-tree predictions can be exactly 0 or 1. This may increase log-loss for confidently wrong classifications. No data transformations are fitted on held-out rows.

## Execute

```
pip install -r requirements.txt
python wp4_baselines.py --data "Disease with Weather(10).xlsx" --folds grouped_folds_corrected_reference.csv --out results
```

Tested using scikit-learn 1.8.0.

## Results

| Model | Accuracy | Macro-F1 | Late Blight recall | AUC | Log-loss | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.965174 | 0.965142 | 0.963154 | 0.981054 | 0.158895 | 0.036200 |
| Decision Tree | 0.967663 | 0.967638 | 0.967763 | 0.979699 | 0.270377 | 0.030697 |

Full-precision values are recorded in `results/mean_metrics.csv`. Per-fold metrics, out-of-fold predictions, selected parameters and run metadata are also provided. Numerical values are **descriptive**, not evidence of statistical significance.

These conventional baselines are evaluated for a comparison of within-dataset Early versus Late Blight *labels* and do not constitute validation of prospective diagnosis, temporal transfer, field performance or disease occurrence prediction.
