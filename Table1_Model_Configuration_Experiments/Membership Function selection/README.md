# Table 1: reproducible fuzzy membership-family investigation

This repository component audits the exploratory membership-function comparison
underlying Table 1 of *Evaluating Semantic–Probabilistic Uncertainty Integration
in Fuzzy–Bayesian Inference for Potato Blight Disease Prediction*.

## Scope and scientific interpretation

This experiment compares **fuzzy-only** classifiers using Gaussian, generalised
bell, and sigmoid membership functions. It does **not** reproduce the hybrid
fuzzy–Bayesian classifier, and its normalised class supports must **not** be
interpreted as calibrated posterior probabilities.

The **historical** Table 1 used a single stratified 70:30 holdout (seed 42),
with a Gaussian-trained rule base reused when evaluating the generalised bell
and sigmoid functions. This implementation provides a **corrected** comparison:
for each family and each training split, it refits membership centres/widths,
rule consequents, and confidence weights using **only that training split**.
Do not substitute these results for historical figures without updating the
manuscript and explaining the change in protocol.

## Dataset

Download the dataset from the source cited in the manuscript (Yeasmin 2023,
Kaggle: `potato-leaf-disease-based-on-weather-details`) and supply its local
Excel/CSV file with the exact columns `Temperature`, `Humidity`, `Visibility`,
and `Disease in number`. The source label coding is `0 = Late Blight`,
`1 = Early Blight`. No assumption of independent field diagnoses is made.

**The dataset is not included in this code package.** Preserve provenance and
check permissions before redistribution. The generated JSON records its SHA-256
hash and library versions to help reproduce a specific input file.

## Run

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python table1_membership.py --data "Disease with Weather.xlsx" --mode all \
  --output results/table1_results.json
```

`--mode holdout`: corrected 70:30 stratified comparison (seed 42).

`--mode grouped`: descriptive 5-fold grouped evaluation, using **exact**
temperature–humidity–visibility triples as grouping identifiers so that
identical triples never appear in both train and test partitions. This compares
all three fixed families but does **not** provide an unbiased estimate of a
family selected based on these same folds.

`--mode nested`: outer 5-fold grouped evaluation with **inner 3-fold grouped**
selection of the family using inner mean accuracy. The chosen family is then
refitted on the whole outer training partition and scored on its held-out outer
fold. This avoids using each outer test fold to choose a membership family.

Results are JSON; no hidden Jupyter state or manually copied constants.

## Model details

- Three weather features and three linguistic terms per feature, giving 27
  fuzzy antecedent configurations.
- Training-fold Q1, median, Q3 define term centres; width = (Q3-Q1)/4.
- Gaussian: `exp(-0.5*((x-centre)/width)**2)`.
- Generalised bell: `1/(1+abs((x-centre)/width)**4)`, with exponent 4.
- Sigmoid: decreasing sigmoid at Q1 for Low, product of increasing-Q1 and
  decreasing-Q3 sigmoids for Moderate, increasing sigmoid at Q3 for High;
  fixed slope 2 in original variable units.
- Rule firing is the product of membership degrees. Within each training
  partition, accumulated class supports determine the winning consequent
  (ties go to label 1) and confidence `winning_support/total_support`.
- During prediction, confidence-weighted activations are summed per class;
  class 1 wins an exact support tie. Class-support scores are **uncalibrated**.

## Limitations and decisions still needing scientific discussion

1. Exploratory 70:30 holdout results were used historically for configuration
   investigation; do **not** present them as a test of independently selected
   hyperparameters.
2. The sigmoid slope of 2 is fixed from the exploratory notebook and does not
   represent per-variable slope tuning. Additional selection would require
   training-only tuning within the inner folds.
3. No field IDs or timestamps are available to support spatial/temporal testing.
   Exact-triple grouping prevents identical-predictor overlap only.
4. The selection experiment here addresses membership families only. Other
   design choices (rule weighting, Bayesian estimator, discretisation and
   network structure) require separate, appropriately nested analyses.
5. Report class-balanced metrics and uncertainty intervals before making
   broad predictive superiority claims.

## Reproducibility

The script records the dataset hash, split seed, library versions, fold-level
metrics, selected families, and inner selection scores. The original exploratory
notebook should be retained separately as historical provenance, rather than
edited to make it appear as if the corrected experiments were performed then.
