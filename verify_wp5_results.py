"""Audit saved WP5 recalibration predictions without refitting any model."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, brier_score_loss

ROOT = Path(__file__).resolve().parent
p = ROOT / 'WP5_Recalibration' / 'results'
oof = pd.read_csv(p / 'oof_predictions.csv')
fold_results = pd.read_csv(p / 'fold_metrics.csv')
means = pd.read_csv(p / 'mean_metrics.csv')
folds = pd.read_csv(ROOT / 'WP5_Recalibration' / 'grouped_folds_corrected_reference.csv')
assert len(folds) == 4020 and set(folds.Fold) == set(range(1, 6))
assert len(oof) == 4020 * 4 * 3 and len(fold_results) == 5 * 4 * 3
assert oof.p_late.between(0, 1).all()
recomputed = []
for (model, method, fold), subset in oof.groupby(['model', 'method', 'fold']):
    assert len(subset) == len(subset.row_index.unique())
    assert (folds.loc[subset.row_index, 'Fold'].to_numpy() == fold).all()
    yt = subset.actual_late.to_numpy(); probs = subset.p_late.to_numpy()
    assert set(np.unique(yt)) == {0, 1}
    recomputed.append(dict(model=model, method=method, fold=fold,
        accuracy=accuracy_score(yt, probs > .5),
        auc=roc_auc_score(yt, probs),
        log_loss=log_loss(yt, probs, labels=[0, 1]),
        brier=brier_score_loss(yt, probs)))
r = pd.DataFrame(recomputed)
for _, original in fold_results.iterrows():
    v = r.query('model == @original.model and method == @original.method and fold == @original.fold').iloc[0]
    for name in ['accuracy', 'auc', 'log_loss', 'brier']:
        np.testing.assert_allclose(v[name], original[name], rtol=1e-5, atol=3e-6)
for _, original in means.iterrows():
    v = r.query('model == @original.model and method == @original.method')
    assert len(v) == 5
    for name in ['accuracy', 'auc', 'log_loss', 'brier']:
        np.testing.assert_allclose(v[name].mean(), original[name], rtol=1e-5, atol=3e-6)
print('PASS: 48,240 OOF scores, 60 fold metrics, 12 unweighted fold means, fold memberships and score recomputation.')
