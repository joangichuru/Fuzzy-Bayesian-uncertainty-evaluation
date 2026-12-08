# WP5 — Probability calibration, reliability, and uncertainty audit

Companion evidence package for the revised *Applied Sciences* fuzzy–Bayesian manuscript. This directory combines two **existing, distinct** WP5 experiment outputs rather than presenting new experiments. No confidence intervals, statistical significance tests or paired tests are included.

## Directory structure

- `WP5_Recalibration/`: original executable Python scripts (`integration_ablation.py`, `wp5_recalibration.py`), corrected grouped folds, `results/mean_metrics.csv`, `fold_metrics.csv`, `oof_predictions.csv`, and `protocol.json`.
- `WP5_Initial_Calibration_Audit/`: descriptive pooled out-of-fold metrics, fixed ten-bin calibration bin counts, and original reliability PNGs for PW-FBI, UP-FBI, NFRS, HDBC, logistic regression and decision tree.
- `WP5_Initial_Calibration_Audit/combined_four_panel_reliability.png`: same four-model illustrative figure used for the manuscript (original, **uncalibrated** scores).
- `verify_wp5_results.py`: deterministic audit that independently recalculates classification/probability metrics from the saved recalibration out-of-fold predictions and verifies all five folds and unweighted means.

## Run saved-results verification

From this directory, install required dependencies and run:

```bash
python verify_wp5_results.py
```

The verifier **does not require access to the source dataset** and checks the archived results. Successful verification does not independently reproduce the complete training pipeline.

## Full rerun of the recalibration experiment

1. Obtain the **original, unmodified** source dataset with 4,020 rows and original row ordering. Its workbook is not redistributed in this package.
2. Place the workbook in `WP5_Recalibration/` using the filename `Disease with Weather.xlsx`. The saved `protocol.json` mentions the original workbook basename `Disease with Weather(10).xlsx`, but the executable script reads `Disease with Weather.xlsx`. Do not change row ordering, feature values, or label coding.
3. From `WP5_Recalibration/`, execute `python wp5_recalibration.py` after installing `requirements.txt` dependencies. This **overwrites** the saved result files; use a copy if you want to retain the archived outputs.
4. The source labels use `0 = Late Blight` and `1 = Early Blight`; evaluation maps `Late Blight` to positive class `1`.
5. Outer evaluation uses the supplied corrected, five-fold stratified grouped partitions, disallowing identical Temperature/Humidity/Visibility triples across training and test. Inner **three-fold stratified grouped** cross-validation generates training-only scores to fit Platt and isotonic calibrators. The base predictor is refit to the complete outer-training fold before outer-test prediction.

The original experiment's unpinned requirements are preserved. Recorded execution-environment package versions (for reference, not a guarantee of complete reproducibility): Python dependencies `numpy==2.3.5`, `pandas==2.2.3`, `scikit-learn==1.8.0`, `scipy==1.17.0`, `openpyxl==3.1.5`, `matplotlib==3.10.8`. These can be used to recreate the tested environment if compatible with your Python version.

## Interpretation and scope

- The main recalibration table presents **unweighted means of five outer-fold metrics**, not pooled OOF values.
- The reliability figure and `WP5_Initial_Calibration_Audit/` describe **original uncalibrated pooled OOF scores**, and are **not** plots of the post-hoc recalibrated models. Their underlying initial audit was generated from saved WP3/WP4 OOF predictions; the originating WP3/WP4 prediction files and audit-generating code are **not bundled here**, so those plots are supplied as archived evidence rather than as an independently rerunnable figure-generation pipeline.
- The reported HDBC pooled ECE differs by binning (approximately 0.0022 using ten equal-width bins versus 0.0241 using equal-frequency bins). Brier and log-loss provide complementary overall probability-quality measures; neither ECE nor the proper scores alone proves calibration.
- NFRS normalized fuzzy class-support is an **uncalibrated score** before post-hoc fitting. Fuzzy membership is not a Bayesian likelihood.
- Platt and isotonic alternatives were both evaluated descriptively. Selecting whichever performed best on outer tests would not constitute an additional unbiased model-selection protocol.
- The dataset lacks verified external field/temporal validation. Results cannot establish practical agricultural decision utility.

## Repository placement

Add this folder as `WP5_Calibration_and_Uncertainty/` in the manuscript repository, alongside the WP2–WP4 packages. Preserve file names and the supplied `grouped_folds_corrected_reference.csv`. Do not upload a modified workbook under the original dataset name.
