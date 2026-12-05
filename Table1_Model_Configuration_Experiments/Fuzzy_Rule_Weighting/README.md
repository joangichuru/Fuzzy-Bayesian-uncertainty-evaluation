# Table 1 — Fuzzy rule confidence weighting

**Status:** Independently reconstructed exploratory experiment, with grouped and nested grouped evaluation. This tests **rule weighting only**, not the final hybrid architecture or all Table 1 design choices.

## Question and design

Does applying a training-derived rule confidence improve accuracy over unweighted rule firing? Both arms fit the **same Gaussian membership functions** and **same 27 rule consequents** on the training subset. The unweighted arm uses unit weights; the weighted arm multiplies each rule firing strength by the confidence of its consequent, computed as the winning class's accumulated training activation divided by total activation. Thus, the only ablated factor is weighting at inference. Label encoding in the source is `0=Late Blight`, `1=Early Blight`.

The fuzzy supports are **not probability-calibrated** and must not be described as posterior probabilities.

## Results (dataset supplied separately)

| Evaluation | Unweighted accuracy | Weighted accuracy | Difference |
|---|---:|---:|---:|
| Stratified 70:30 holdout, random_state 42 | 0.955224 | 0.960199 | +0.004975 |
| 5-fold stratified grouped CV, mean of folds | 0.961190 | 0.962434 | +0.001244 |

On the holdout, weighting changed six predictions, all from incorrect to correct. In grouped CV, weighting changed 13 predictions across the five test folds, correcting nine and worsening four. The five grouped test folds are constructed using exact triples of Temperature/Humidity/Visibility as group IDs. The grouping avoids exact predictor-triplet overlap between train and test; do **not** interpret it as temporal or field validation.

Nested grouped selection: five outer folds and three inner folds; each inner loop chooses between weighted and unweighted by mean validation accuracy. The weighted arm was selected in five of five outer folds; mean outer selected accuracy was `0.962434`. This is only a **weighting-selection** audit. The Gaussian membership family was fixed in advance from the preceding study and its own selection must be accounted for in any fully joint configuration-selection analysis.

## Files
- `rule_weighting.py` — complete standalone implementation
- `results/rule_weighting_results.json` — saved fold-level and summary results including software versions and dataset SHA-256
- `tests/test_rule_weighting.py` — checks rule count, confidence bounds, grouping and determinism
- `requirements.txt` — dependency requirements

## Reproduce

Run from the experiment folder with the original spreadsheet on your computer:

```bash
python -m pip install -r requirements.txt
python rule_weighting.py --data "/path/to/Disease with Weather(10).xlsx" --output results/rule_weighting_results.json
python -m pytest -q tests
```

The source spreadsheet is not redistributed here. Recompute results rather than relying on stored JSON; compare the reported SHA-256 with your file's content hash. Exact group assignments may depend on `scikit-learn` version; use the version recorded in the JSON to reproduce these reported folds.

## Original notebook comparison

The historical exploratory notebook reported `0.9552` and `0.9602` accuracy for unweighted and weighted rules respectively on the stratified 70:30 holdout. Those figures reproduce exactly. This clean version isolates confidence weighting and adds grouped and nested grouped validation. No claim is made that the tiny accuracy advantage is statistically significant or that weighting generally improves calibration.
