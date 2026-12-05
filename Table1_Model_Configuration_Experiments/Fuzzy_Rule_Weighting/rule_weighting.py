"""Table 1: reproducible Gaussian fuzzy-rule confidence-weighting ablation.

The same training-fitted Gaussian memberships and 27 antecedent consequents are
used in both arms. Only inference rule weights differ: 1 vs training confidence.
Source coding: 0=Late Blight, 1=Early Blight. Supports are NOT probabilities.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

FEATURES = ('Temperature', 'Humidity', 'Visibility')
LABEL = 'Disease in number'
RULES = np.asarray(list(product(range(3),repeat=3)),dtype=int)

def load_data(path: Path):
    df = pd.read_excel(path) if path.suffix.lower() in {'.xls','.xlsx'} else pd.read_csv(path)
    missing = set(FEATURES+(LABEL,))-set(df.columns)
    if missing: raise ValueError(f'Missing columns: {sorted(missing)}')
    X = df.loc[:,FEATURES].to_numpy(dtype=float)
    y = df[LABEL].to_numpy(dtype=int)
    if not np.isfinite(X).all() or set(np.unique(y)) != {0,1}: raise ValueError('Invalid predictors or classes')
    return X,y,hashlib.sha256(path.read_bytes()).hexdigest()

def groups_for(X):
    return pd.MultiIndex.from_arrays(X.T).factorize(sort=False)[0]

def gaussian_activation(X,centres,widths):
    membership=np.exp(-0.5*((X[:,:,None]-centres[None,:,:])/widths[None,:,None])**2)
    return np.prod(np.stack([membership[:,j,RULES[:,j]] for j in range(3)],axis=0),axis=0)

@dataclass
class GaussianRuleBase:
    centres: np.ndarray
    widths: np.ndarray
    consequent: np.ndarray
    confidence: np.ndarray

    @classmethod
    def fit(cls,X,y):
        centres=np.quantile(X,[.25,.5,.75],axis=0).T
        widths=np.maximum((centres[:,2]-centres[:,0])/4,1e-9)
        activation=gaussian_activation(X,centres,widths)
        zero=activation[y==0].sum(axis=0)
        one=activation[y==1].sum(axis=0)
        total=zero+one
        consequent=(one>=zero).astype(int)  # Source rule-base tie: Early Blight.
        confidence=np.divide(np.maximum(zero,one),total,out=np.zeros_like(total),where=total>0)
        return cls(centres,widths,consequent,confidence)

    def predict(self,X,weighted):
        activation=gaussian_activation(X,self.centres,self.widths)
        weights=self.confidence if weighted else np.ones_like(self.confidence)
        activation=activation*weights
        late=activation[:,self.consequent==0].sum(axis=1)
        early=activation[:,self.consequent==1].sum(axis=1)
        return np.where(late>=early,0,1)  # Original inference tie: Late Blight.

def compare(X,y,train,test):
    model=GaussianRuleBase.fit(X[train],y[train])
    base=model.predict(X[test],weighted=False)
    weighted=model.predict(X[test],weighted=True)
    a=y[test]
    return {'n_train':len(train),'n_test':len(test),
            'unweighted_accuracy':float(accuracy_score(a,base)),
            'weighted_accuracy':float(accuracy_score(a,weighted)),
            'unweighted_correct':int(sum(base==a)),
            'weighted_correct':int(sum(weighted==a)),
            'changed':int(sum(base!=weighted)),
            'corrected':int(sum((base!=a)&(weighted==a))),
            'regressed':int(sum((base==a)&(weighted!=a)))}

def run_holdout(X,y,seed):
    tr,te=train_test_split(np.arange(len(y)),test_size=.30,stratify=y,random_state=seed)
    return compare(X,y,tr,te)

def run_grouped(X,y,seed):
    groups=groups_for(X)
    folds=[]
    for k,(tr,te) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed).split(X,y,groups),1):
        assert set(groups[tr]).isdisjoint(set(groups[te]))
        folds.append({'fold':k,**compare(X,y,tr,te)})
    summary={}
    for key in ('unweighted_accuracy','weighted_accuracy'):
        values=np.array([row[key] for row in folds])
        summary[key.replace('_accuracy','')+'_mean_accuracy']=float(values.mean())
        summary[key.replace('_accuracy','')+'_sd_accuracy']=float(values.std(ddof=1))
    for key in ('changed','corrected','regressed','unweighted_correct','weighted_correct'):
        summary['total_'+key]=sum(row[key] for row in folds)
    return {'folds':folds,'summary':summary}

def run_nested(X,y,seed):
    """Use inner grouped folds to choose weighting; outer grouped folds test selection."""
    groups=groups_for(X)
    results=[]
    for k,(tr,te) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed).split(X,y,groups),1):
        inner=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed+k)
        selection=[]
        for itr,ival in inner.split(X[tr],y[tr],groups[tr]):
            selection.append(compare(X[tr],y[tr],itr,ival))
        mean_u=float(np.mean([s['unweighted_accuracy'] for s in selection]))
        mean_w=float(np.mean([s['weighted_accuracy'] for s in selection]))
        selected='weighted' if mean_w>mean_u else 'unweighted'  # tie prefers simpler option
        outer=compare(X,y,tr,te)
        results.append({'fold':k,'selected':selected,'inner_unweighted_mean_accuracy':mean_u,
                        'inner_weighted_mean_accuracy':mean_w,
                        'outer_selected_accuracy':outer[selected+'_accuracy'],
                        'outer_test_size':len(te)})
    return {'folds':results,'mean_outer_selected_accuracy':float(np.mean([r['outer_selected_accuracy'] for r in results]))}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('results/rule_weighting_results.json'))
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    X,y,digest=load_data(args.data)
    result={'experiment':'Gaussian fuzzy-rule weighting ablation','seed':args.seed,
            'data_sha256':digest,'observations':len(y),
            'unique_predictor_triples':len(np.unique(X,axis=0)),
            'source_labels':{'0':'Late Blight','1':'Early Blight'},
            'environment':{'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__},
            'holdout':run_holdout(X,y,args.seed),'grouped_five_fold':run_grouped(X,y,args.seed),
            'nested_grouped_weighting_selection':run_nested(X,y,args.seed)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('Holdout:',result['holdout'])
    print('Grouped:',result['grouped_five_fold']['summary'])
    print('Nested:',result['nested_grouped_weighting_selection'])
    print('Saved:',args.output)
if __name__=='__main__': main()
