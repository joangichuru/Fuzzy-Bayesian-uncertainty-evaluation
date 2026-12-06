"""Reproducibility integrity checks; no significance tests or confidence intervals."""
from pathlib import Path
import pandas as pd
import numpy as np
p = Path(__file__).resolve().parent
folds = pd.read_csv(p/'grouped_folds_corrected_reference.csv')
metrics = pd.read_csv(p/'results/fold_metrics.csv')
summary = pd.read_csv(p/'results/mean_metrics.csv')
oof = pd.read_csv(p/'results/oof_predictions.csv')
models = {'PW-FBI', 'UP-FBI', 'NFRS', 'HDBC'}
assert len(folds) == 4020
assert (folds.Row_Index.to_numpy() == np.arange(4020)).all()
assert folds.groupby('Fold').size().tolist() == [805,805,803,804,803]
assert set(metrics.model) == set(summary.model) == set(oof.model) == models
assert len(metrics) == 20 and len(oof) == 4020*4
for model in models:
    rows = oof.loc[oof.model == model]
    assert len(rows) == 4020 and rows.row_index.is_unique
    assert rows.p_late.between(0,1).all()
    sub = metrics.loc[metrics.model == model]
    recorded = summary.loc[summary.model == model].iloc[0]
    for col in ['accuracy','macro_f1','late_recall','auc','log_loss','brier']:
        assert np.isclose(sub[col].mean(),recorded[col])
print('PASS: 4 models, 5 folds, 4,020 unique held-out records/model; means consistent.')
