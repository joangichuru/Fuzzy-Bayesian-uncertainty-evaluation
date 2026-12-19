# Reviewer 4 — M4 GitHub add-on

This add-on contains **only the new M4 experiment**. Copy the `experiments/M4_configuration_prior_sensitivity/` directory into the existing GitHub repository that already contains the M1/M3 reproducibility package. **Do not replace** the existing `data/`, `requirements.txt`, or other experiments.

Run from the root of that existing repository:

```bash
python experiments/M4_configuration_prior_sensitivity/run_gamma_sensitivity.py
```

See `experiments/M4_configuration_prior_sensitivity/README.md` for methodology, outputs, numerical reference values, and interpretation.

Add to your repository's main README:

```
- Reviewer 4 M4: `experiments/M4_configuration_prior_sensitivity/` —
  sensitivity to empirical configuration frequency weighting
  (gamma = 0, 0.5, 1) under the fixed stratified grouped five-fold evaluation.
```
