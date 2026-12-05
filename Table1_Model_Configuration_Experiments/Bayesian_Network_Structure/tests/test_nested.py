"""Unit and experimental-integrity tests for nested BN structure selection."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from nested_structure_selection import CANDIDATES, load_data, predict_model
from compare_structures import fit_thresholds, discretize
from compare_general_bic import hill_climb_bic,is_dag

DATA=Path('/mnt/data/Disease with Weather(10).xlsx')
SPLITS=Path(__file__).resolve().parents[1]/'grouped_folds_corrected_reference.csv'

def test_candidate_count_and_structure_dag():
    assert len(CANDIDATES)==4
    assert is_dag([(0,3),(1,3),(2,3)])
    assert not is_dag([(0,1),(1,0)])

def test_all_models_return_probabilities():
    rng=np.random.default_rng(18)
    x=rng.integers(0,3,size=(140,3)); y=rng.integers(0,2,size=140)
    for model in CANDIDATES:
        pred,p=predict_model(model,x,y,x[:16])
        assert pred.shape==(16,)
        assert p.shape==(16,)
        assert np.all(np.isfinite(p)) and np.all((p>=0)&(p<=1))

def test_fold_group_integrity():
    if not DATA.is_file():pytest.skip('Dataset not available locally')
    x,y,fold,groups=load_data(DATA,SPLITS)
    assert len(x)==4020
    for outer_fold in sorted(set(fold)):
        outer_train=np.flatnonzero(fold!=outer_fold)
        outer_test=np.flatnonzero(fold==outer_fold)
        assert not np.intersect1d(groups[outer_train],groups[outer_test]).size
        cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
        for il,iv in cv.split(x.iloc[outer_train],y[outer_train],groups[outer_train]):
            assert not np.intersect1d(groups[outer_train[il]],groups[outer_train[iv]]).size
            assert not np.intersect1d(outer_train[iv],outer_test).size
            bounds=fit_thresholds(x.iloc[outer_train[il]])
            assert len(bounds)==3
            assert discretize(x.iloc[outer_train[iv]],bounds).shape[1]==3

def test_nested_outputs_complete():
    folder=Path(__file__).resolve().parents[1]/'results'
    if not (folder/'nested_oof_predictions.csv').exists():pytest.skip('Results not yet generated')
    oof=pd.read_csv(folder/'nested_oof_predictions.csv')
    chosen=pd.read_csv(folder/'selected_structures.csv')
    assert len(oof)==4020
    assert oof.row_index.is_unique
    assert np.array_equal(oof.row_index.to_numpy(),np.arange(4020))
    assert len(chosen)==5
    assert set(chosen.chosen_structure).issubset(set(CANDIDATES))
