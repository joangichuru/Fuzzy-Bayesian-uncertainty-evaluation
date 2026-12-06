"""Reproducible WP3 configuration-weighting ablation on fixed grouped folds.

Usage: python integration_ablation.py --data '/path/to/Disease with Weather.xlsx' --folds grouped_folds_corrected_reference.csv

Labels in source: Late Blight=0; Early Blight=1. Scores use Late Blight as positive.
"""
from __future__ import annotations
import argparse
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, brier_score_loss, f1_score, recall_score

FEATURES = ('Temperature', 'Humidity', 'Visibility')
CONFIGS = list(product(range(3), repeat=3))
CONFIG_INDEX = {c: i for i, c in enumerate(CONFIGS)}
ESS = 5.0


def fit_thresholds(frame):
    return {f: tuple(frame[f].quantile([1/3, 2/3]).to_numpy()) for f in FEATURES}


def discrete_indices(frame, thresholds):
    codes = np.column_stack([np.searchsorted(thresholds[f], frame[f].to_numpy(), side='left') for f in FEATURES])
    return np.array([CONFIG_INDEX[tuple(v)] for v in codes], dtype=int)


def fit_gaussian(frame, thresholds):
    indices = discrete_indices(frame, thresholds)
    codes = np.array(CONFIGS)[indices]
    params = {}
    for a, feature in enumerate(FEATURES):
        vals = frame[feature].to_numpy(float)
        params[feature] = []
        for s in range(3):
            subset = vals[codes[:, a] == s]
            if not len(subset):
                raise ValueError(f'No training observations for {feature} state {s}')
            params[feature].append((float(subset.mean()), max(float(subset.std(ddof=0)), 1e-6)))
    return params


def fuzzy_support(frame, params):
    mem = {}
    for feature in FEATURES:
        x = frame[feature].to_numpy(float)[:, None]
        v = np.array(params[feature], dtype=float)
        mem[feature] = np.exp(-0.5 * ((x - v[:, 0]) / v[:, 1]) ** 2)
    return np.column_stack([np.prod([mem[f][:, s] for f, s in zip(FEATURES, cfg)], axis=0) for cfg in CONFIGS])


def fit_config_model(frame, thresholds):
    j = discrete_indices(frame, thresholds)
    labels = frame['Disease in number'].to_numpy(int)
    counts = np.zeros((27, 2), dtype=int)  # column 0: late; col 1: early
    np.add.at(counts, (j, labels), 1)
    totals = counts.sum(axis=1)
    alpha = ESS / (27 * 2)
    prior = totals / totals.sum()  # Empirical prior used in the submitted hybrid
    conditional = (counts + alpha) / (totals[:, None] + 2 * alpha)
    return prior, conditional


def normalize(mass):
    total = mass.sum(axis=1, keepdims=True)
    if not np.all(np.isfinite(total)) or np.any(total <= 0):
        raise ValueError('Cannot normalize configuration weights')
    return mass / total


def model_probabilities(frame, thresholds, params, prior, cpt):
    W = fuzzy_support(frame, params)
    full = normalize(W * prior[None, :]) @ cpt
    uniform = normalize(W) @ cpt
    hard_idx = discrete_indices(frame, thresholds)
    hard = cpt[hard_idx]
    return {
        'PW-FBI': full,
        'UP-FBI': uniform,
        'HDBC': hard,
    }


def evaluate(y, proba, majority):
    # p_late means probability of label 0 (Late Blight)
    p_late = proba[:, 0]
    pred = np.where(np.isclose(p_late, 0.5, atol=1e-12, rtol=0), majority,
                    np.where(p_late > 0.5, 0, 1)).astype(int)
    actual_late = (y == 0).astype(int)
    return dict(accuracy=accuracy_score(y, pred), macro_f1=f1_score(y, pred, average='macro'), late_recall=recall_score(actual_late,(pred==0).astype(int)),
                auc=roc_auc_score(actual_late, p_late),
                log_loss=log_loss(actual_late, np.column_stack((1-p_late, p_late)), labels=[0, 1]),
                brier=brier_score_loss(actual_late, p_late)), pred, p_late


def nfrs_probabilities(train_frame, test_frame, params):
    """Original rule-confidence weighted normalized fuzzy support (not calibrated)."""
    W_train = fuzzy_support(train_frame, params)
    W_test = fuzzy_support(test_frame, params)
    y_train = train_frame['Disease in number'].to_numpy(int)
    supports = np.column_stack((W_train[y_train == 0].sum(axis=0),
                                W_train[y_train == 1].sum(axis=0)))
    consequents = np.argmax(supports, axis=1)
    confidence = supports[np.arange(27), consequents] / supports.sum(axis=1)
    weighted = W_test * confidence
    class_support = np.column_stack((
        weighted[:, consequents == 0].sum(axis=1),
        weighted[:, consequents == 1].sum(axis=1)))
    return normalize(class_support)


def run(data_path, folds_path, out_dir):
    raw = pd.read_excel(data_path)
    df = raw[list(FEATURES) + ['Disease in number']].dropna().reset_index(drop=True)
    splits = pd.read_csv(folds_path)
    assert len(df) == 4020, 'Expected complete 4020-row source dataset'
    assert list(splits.columns) == ['Row_Index', 'Fold']
    assert (splits.Row_Index.to_numpy() == np.arange(len(df))).all()
    assert set(splits.Fold) == {1, 2, 3, 4, 5}
    groups = pd.factorize(pd.MultiIndex.from_frame(df[list(FEATURES)]))[0]
    fold_records, pred_records = [], []
    for fold in range(1, 6):
        test = np.flatnonzero(splits.Fold.to_numpy() == fold)
        train = np.flatnonzero(splits.Fold.to_numpy() != fold)
        assert set(groups[train]).isdisjoint(set(groups[test]))
        tr, te = df.iloc[train], df.iloc[test]
        thresholds = fit_thresholds(tr)
        mf = fit_gaussian(tr, thresholds)
        prior, cpt = fit_config_model(tr, thresholds)
        models = model_probabilities(te, thresholds, mf, prior, cpt)
        models['NFRS'] = nfrs_probabilities(tr, te, mf)
        y = te['Disease in number'].to_numpy(int)
        majority = int(tr['Disease in number'].mode().iat[0])
        for model_name, proba in models.items():
            assert np.allclose(proba.sum(axis=1), 1)
            assert np.isfinite(proba).all()
            metrics, pred, p_late = evaluate(y, proba, majority)
            fold_records.append({'fold': fold, 'model': model_name, 'train_n': len(train), 'test_n':len(test), **metrics})
            pred_records.extend({'row_index': int(row), 'fold': fold, 'model': model_name,
                                 'actual': int(y[i]), 'prediction': int(pred[i]), 'p_late': float(p_late[i])}
                                for i, row in enumerate(test))
    fold_df = pd.DataFrame(fold_records)
    pred_df = pd.DataFrame(pred_records)
    summary = fold_df.groupby('model', sort=False)[['accuracy','macro_f1','late_recall','auc','log_loss','brier']].mean().reset_index()
    out_dir = Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    fold_df.to_csv(out_dir/'fold_metrics.csv',index=False)
    summary.to_csv(out_dir/'mean_metrics.csv',index=False)
    pred_df.to_csv(out_dir/'oof_predictions.csv',index=False)
    (out_dir/'protocol.json').write_text(json.dumps({'dataset_rows':len(df), 'folds_file':Path(folds_path).name,
       'split':'corrected 5-fold grouped, no exact T/H/V triple in train and test',
       'discretization':'train-only tertiles', 'memberships':'training state means and population standard deviations, Gaussian',
       'smoothing':'BDeu ESS 5, 27 configurations x 2 classes', 'positive_class':'Late Blight, original label 0',
       'model_selection':'none; pre-specified ablations, not nested selection', 'summary':'unweighted five-fold means; no inferential statistical tests',
       'scikit_learn':__import__('sklearn').__version__},indent=2))
    print(summary.to_string(index=False, float_format=lambda x: f'{x:.6f}'))
    return fold_df, pred_df


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--data',required=True);ap.add_argument('--folds',required=True);ap.add_argument('--out',default='results')
    a=ap.parse_args();run(a.data,a.folds,a.out)
