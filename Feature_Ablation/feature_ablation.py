"""WP6 leave-one-feature-out study using WP3's fuzzy-Bayesian model construction.

Pass original row-ordered 4020-row dataset and corrected grouped folds. For each
feature subset, re-fit tertiles, Gaussian membership parameters, configuration
priors and BDeu(ESS=5) conditional disease probabilities on the *training* fold.

Unlike the full 27-cell model, the 9-cell variants use alpha=ESS/(9*2).
The exact full triple has no train/test leakage. The reduced-predictor pairs
may be repeated across partitions; the target is a paired comparison under
fixed, original full-feature grouped folds, *not* independent group holdout
on the retained subset.
"""
import argparse, json, sys
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score, log_loss, brier_score_loss

ALL_FEATURES=('Temperature','Humidity','Visibility')
ESS=5.0
VARIANTS={
 'All three':ALL_FEATURES,
 'Without Temperature':('Humidity','Visibility'),
 'Without Humidity':('Temperature','Visibility'),
 'Without Visibility':('Temperature','Humidity'),
}
MODELS=('PW-FBI','UP-FBI')

def fit_evaluate(tr,te,features):
    configs=list(product(range(3),repeat=len(features)))
    cmap={c:i for i,c in enumerate(configs)}
    t={f:np.quantile(tr[f].to_numpy(float),[1/3,2/3]) for f in features}
    def codes(x):
        return np.column_stack([np.searchsorted(t[f],x[f].to_numpy(float),side='left') for f in features])
    tr_codes=codes(tr)
    tr_idx=np.array([cmap[tuple(c)] for c in tr_codes],dtype=int)
    te_idx=np.array([cmap[tuple(c)] for c in codes(te)],dtype=int)
    params={}
    for j,f in enumerate(features):
        x=tr[f].to_numpy(float)
        vals=[]
        for state in range(3):
            subset=x[tr_codes[:,j]==state]
            if not len(subset): raise ValueError(f'empty state {f}={state}')
            vals.append((float(subset.mean()),max(float(subset.std(ddof=0)),1e-6)))
        params[f]=np.asarray(vals)
    memb={}
    for f in features:
        z=te[f].to_numpy(float)[:,None]
        par=params[f]
        memb[f]=np.exp(-0.5*((z-par[:,0])/par[:,1])**2)
    w=np.column_stack([np.prod([memb[f][:,state] for f,state in zip(features,c)],axis=0) for c in configs])
    counts=np.zeros((len(configs),2),dtype=int)
    np.add.at(counts,(tr_idx,tr['Disease in number'].to_numpy(int)),1)
    totals=counts.sum(axis=1)
    alpha=ESS/(len(configs)*2)
    cpt=(counts+alpha)/(totals[:,None]+2*alpha)
    prior=totals/totals.sum()
    models={}
    for name,weight in [('PW-FBI',w*prior[None,:]),('UP-FBI',w)]:
        den=weight.sum(axis=1,keepdims=True)
        if not np.isfinite(den).all() or not np.all(den>0):
            raise ValueError('nonpositive or nonfinite membership mass')
        score=(weight/den)@cpt
        if not np.isfinite(score).all():raise ValueError('nonfinite disease score')
        models[name]=score
    return models

def execute(data,folds,out):
    original=pd.read_excel(data)
    assert original.shape[0]==4020
    df=original[list(ALL_FEATURES)+['Disease in number']].copy().reset_index(drop=True)
    assert df.notna().all().all()
    assert set(df['Disease in number'].unique())=={0,1}
    sp=pd.read_csv(folds)
    assert sp.columns.tolist()==['Row_Index','Fold']
    assert np.array_equal(sp.Row_Index.to_numpy(),np.arange(len(df)))
    assert set(sp.Fold)=={1,2,3,4,5}
    grouped=pd.factorize(pd.MultiIndex.from_frame(df[list(ALL_FEATURES)]))[0]
    metrics=[]; predictions=[]; fold_assign=sp.Fold.to_numpy()
    for fold in range(1,6):
        ti=np.flatnonzero(fold_assign==fold)
        ri=np.flatnonzero(fold_assign!=fold)
        assert set(grouped[ti]).isdisjoint(set(grouped[ri]))
        train,test=df.iloc[ri],df.iloc[ti]
        y=test['Disease in number'].to_numpy(int)
        late=(y==0).astype(int)
        majority=int(train['Disease in number'].mode().iat[0])
        for variant,features in VARIANTS.items():
            for model,score in fit_evaluate(train,test,features).items():
                p_late=score[:,0]
                pred=np.where(np.isclose(p_late,.5,atol=1e-12,rtol=0),majority,
                              np.where(p_late>.5,0,1)).astype(int)
                values=dict(accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro'),
                            late_recall=recall_score(late,(pred==0).astype(int)),
                            auc=roc_auc_score(late,p_late),
                            brier=brier_score_loss(late,p_late),
                            log_loss=log_loss(late,np.column_stack([1-p_late,p_late]),labels=[0,1]))
                metrics.append(dict(fold=fold,variant=variant,model=model,feature_count=len(features),train_n=len(ri),test_n=len(ti),**values))
                predictions.extend(dict(row_index=int(row),fold=fold,variant=variant,model=model,
                                        actual=int(y[k]),predicted=int(pred[k]),p_late=float(p_late[k]))
                                   for k,row in enumerate(ti))
    m=pd.DataFrame(metrics);p=pd.DataFrame(predictions)
    names=['accuracy','macro_f1','late_recall','auc','brier','log_loss']
    summary=m.groupby(['model','variant'],sort=False)[names].agg(['mean','std'])
    summary.columns=['_'.join(x) for x in summary.columns]
    summary=summary.reset_index()
    full=summary[summary.variant=='All three'].set_index('model')
    for name in names:
        summary[name+'_delta_vs_full']=summary.apply(lambda r:r[name+'_mean']-full.loc[r.model,name+'_mean'],axis=1)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    m.to_csv(out/'fold_metrics.csv',index=False)
    summary.to_csv(out/'summary_metrics.csv',index=False)
    p.to_csv(out/'oof_predictions.csv',index=False)
    protocol=dict(rows=len(df),fold_sizes=sp.Fold.value_counts().sort_index().tolist(),
        fixed_folds='original complete Temperature/Humidity/Visibility grouped folds',
        within_train_test_full_feature_group_overlap=0,
        reduced_feature_group_holdout='NOT claimed; the same pair can occur across train/test',
        labels='original 0 Late Blight positive; 1 Early Blight',
        feature_variants={k:list(v) for k,v in VARIANTS.items()},
        re_estimation='training-only tertiles, Gaussian membership mean/sd, priors and BDeu CPT',
        ess=ESS, alpha_scheme='ESS/(number of configurations * 2 classes)',
        metric_aggregation='unweighted five-fold means; std sample SD',
        comparison='paired folds, descriptive only; no significance testing',
        sklearn=__import__('sklearn').__version__,numpy=np.__version__,pandas=pd.__version__)
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    print(summary[['model','variant']+[z+'_mean' for z in names]].to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',required=True);ap.add_argument('--folds',required=True);ap.add_argument('--out',default='results')
    a=ap.parse_args();execute(a.data,a.folds,a.out)
