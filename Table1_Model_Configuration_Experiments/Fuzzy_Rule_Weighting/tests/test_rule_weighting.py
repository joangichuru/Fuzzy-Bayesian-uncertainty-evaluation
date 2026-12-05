import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rule_weighting import GaussianRuleBase,gaussian_activation,groups_for,run_holdout

def test_27_antecedents():
    X=np.array([[20.,60.,9.],[25.,70.,11.],[22.,65.,10.],[28.,75.,12.]])
    y=np.array([0,1,0,1])
    model=GaussianRuleBase.fit(X,y)
    assert gaussian_activation(X,model.centres,model.widths).shape==(4,27)
    assert len(model.confidence)==27

def test_training_only_and_bounded_confidence():
    X=np.array([[20.,60.,9.],[25.,70.,11.],[22.,65.,10.],[28.,75.,12.]])
    y=np.array([0,1,0,1])
    model=GaussianRuleBase.fit(X,y)
    assert np.all((model.confidence>=0)&(model.confidence<=1))
    np.testing.assert_equal(model.centres,np.quantile(X,[.25,.5,.75],axis=0).T)

def test_repeated_triples_receive_same_group():
    X=np.array([[20.,60.,9.],[25.,70.,11.],[20.,60.,9.]])
    g=groups_for(X)
    assert g[0]==g[2] and g[0]!=g[1]

def test_deterministic_heldout_comparison():
    X=np.array([[20.+i%7,60.+i%8,9.+i%4] for i in range(80)],dtype=float)
    y=np.array([i%2 for i in range(80)])
    assert run_holdout(X,y,42)==run_holdout(X,y,42)
