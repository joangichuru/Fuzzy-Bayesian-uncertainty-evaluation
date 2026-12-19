# M4 — Configuration-frequency prior exponent sensitivity

This experiment reproduces the sensitivity analysis requested in Reviewer 4, Major Comment M4. It generalizes the 27-cell fuzzy–Bayesian configuration weights as

`q_j(gamma, x) = w_j(x) * P_hat(J=j)**gamma / sum_k[w_k(x) * P_hat(J=k)**gamma]`

with **gamma = 0 (UP-FBI), 0.5 (intermediate), 1 (PW-FBI)**. The compatibility functions, BDeu-smoothed cell-conditional disease probabilities (ESS = 5), and the five held-out grouped folds are held fixed. Training-set frequencies are estimated independently in each fold; for gamma=0, the frequency multiplier is 1 even for cells with no training observations (Python `0**0=1`). For gamma>0, empty cells contribute no weight.

## Reproduce

From the **repository root** (the directory containing `data/` and `experiments/`):

```bash
pip install -r requirements.txt
python experiments/M4_configuration_prior_sensitivity/run_gamma_sensitivity.py
```

The script requires two inputs already present in the earlier M1/M3 GitHub package:

- `data/Disease with Weather.xlsx` (4020 rows; disease coded 0=Late Blight, 1=Early Blight).
- `data/grouped_folds.csv` (columns `Row_Index`, `Fold`, zero-based row indices; original fixed five folds).

It writes the following files under this directory's `results/`:

- `M4_configuration_prior_gamma_fold_results.csv`: five-fold metrics for each exponent, including accuracy, AUC, log-loss, Brier, entropy, fold-level ECE, and empty-cell counts.
- `M4_configuration_prior_gamma_oof_predictions.csv`: prediction probabilities and classes for all observations at each exponent.

## Reference results (mean across five held-out folds)

| gamma | Accuracy | AUC | Log-loss | Brier | Mean entropy |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.9515 | 0.9817 | 0.1717 | 0.0445 | 0.2229 |
| 0.5 | 0.9430 | 0.9814 | 0.1925 | 0.0526 | 0.2386 |
| 1.0 | 0.9197 | 0.9810 | 0.2112 | 0.0603 | 0.2500 |

Pooled out-of-fold ECE values (rather than mean fold-level ECE) are 0.0531, 0.0593, and 0.0619, respectively. The gamma endpoints reproduce the original UP-FBI and PW-FBI results. These findings describe this dataset and evaluation protocol; they do not establish universal trends or that the weights are Bayesian posteriors. All reported performance values in the first table are **unweighted fold means**, while ECE here is pooled.

## Scientific interpretation

Multiplying by empirical configuration frequencies gives common cells additional influence. Conditional disease probabilities are already estimated from within-cell counts, but these are distinct quantities; the experiment does not mathematically establish literal double-counting of an identical probability. The weighting family resembles virtual-evidence updating algebraically but the fuzzy compatibility values are not validated observation likelihoods. Accordingly, the normalized configuration weights are model-defined aggregation weights, not justified posterior probabilities.
