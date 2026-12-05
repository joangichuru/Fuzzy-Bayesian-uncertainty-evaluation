"""Reproducible grouped comparison of MLE, K2, and BDeu estimators.

Data labels: 0=Late Blight, 1=Early Blight. No test-fold fitting.
The model estimates P(D | configuration) for 27 joint tertile cells.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, brier_score_loss, roc_auc_score

FEATURES = ('Temperature','Humidity','Visibility')
TARGET = 'Disease in number'
ESTIMATORS = {'MLE':0.0, 'K2':1.0, 'BDeu_ESS1':1.0/54, 'BDeu_ESS5':5.0/54, 'BDeu_ESS10':10.0/54, 'BDeu_ESS20':20.0/54}

def train_thresholds(train:pd.DataFrame)->dict:
    return {c:np.quantile(train[c].to_numpy(dtype=float),[1/3,2/3]).tolist() for c in FEATURES}

def discretise(data:pd.DataFrame, thresholds:dict)->np.ndarray:
    return np.column_stack([np.where(data[c].to_numpy()<=thresholds[c][0],0,np.where(data[c].to_numpy()<=thresholds[c][1],1,2)) for c in FEATURES]).astype(int)

def fit_counts(discrete:np.ndarray, labels:np.ndarray)->np.ndarray:
    counts=np.zeros((27,2),dtype=np.int64)
    ids=discrete[:,0]*9+discrete[:,1]*3+discrete[:,2]
    np.add.at(counts,(ids,labels.astype(int)),1)
    return counts

def predict(counts:np.ndarray, discrete:np.ndarray, alpha:float, majority:int)->tuple[np.ndarray,np.ndarray]:
    ids=discrete[:,0]*9+discrete[:,1]*3+discrete[:,2]
    n=counts[ids]
    den=n.sum(axis=1)+2*alpha
    p=np.divide(n[:,1]+alpha,den,out=np.full(len(ids),.5),where=den!=0)
    pred=np.where(p>.5,1,np.where(p<.5,0,majority)).astype(int)
    return pred,p

def audit(data_file:Path, folds_file:Path, output_dir:Path)->dict:
    df=pd.read_excel(data_file)
    df=df[list(FEATURES)+[TARGET]].copy()
    if df.isna().any().any():raise ValueError('Missing data: document exclusion rules before proceeding')
    labels=df[TARGET].to_numpy(dtype=int)
    if set(np.unique(labels))!={0,1}:raise ValueError('Expected disease codes 0 and 1')
    folds=pd.read_csv(folds_file).sort_values('Row_Index')
    if len(folds)!=len(df) or not np.array_equal(folds.Row_Index.to_numpy(),np.arange(len(df))):raise ValueError('Fold IDs do not match input row order')
    if set(folds.Fold)!={1,2,3,4,5}:raise ValueError('Expected five fold IDs')
    assignments=folds.Fold.to_numpy()
    full_groups=df[list(FEATURES)].apply(tuple,axis=1).to_numpy()
    for fold in range(1,6):
        assert not set(full_groups[assignments==fold]) & set(full_groups[assignments!=fold]),'Configuration leakage'
    rows=[]; predictions=[]; threshold_rows=[]
    for fold in range(1,6):
        train=df.loc[assignments!=fold];test=df.loc[assignments==fold]
        y_train=train[TARGET].to_numpy(dtype=int);y_test=test[TARGET].to_numpy(dtype=int)
        thresholds=train_thresholds(train)
        threshold_rows.append({'Fold':fold,**{f'{f}_{j}':thresholds[f][j] for f in FEATURES for j in (0,1)}})
        count=fit_counts(discretise(train,thresholds),y_train)
        x_test=discretise(test,thresholds)
        majority=int(np.argmax(np.bincount(y_train,minlength=2)))
        for method,alpha in ESTIMATORS.items():
            y_pred,p_early=predict(count,x_test,alpha,majority)
            # For strictly proper scores, use same clipping in every estimator.
            clipped=np.clip(p_early,1e-15,1-1e-15)
            rows.append({'Fold':fold,'Estimator':method,'n_test':len(test),'Accuracy':accuracy_score(y_test,y_pred),'Macro_F1':f1_score(y_test,y_pred,average='macro'),'AUC':roc_auc_score(y_test,p_early),'LogLoss':log_loss(y_test,clipped,labels=[0,1]),'Brier':brier_score_loss(y_test,p_early),'Unseen_configurations':int(np.sum(count[x_test[:,0]*9+x_test[:,1]*3+x_test[:,2]].sum(axis=1)==0))})
            predictions.extend({'Row_Index':int(idx),'Fold':fold,'Estimator':method,'y_true':int(yt),'y_pred':int(yp),'p_early':float(p)} for idx,yt,yp,p in zip(test.index,y_test,y_pred,p_early))
    details=pd.DataFrame(rows)
    preds=pd.DataFrame(predictions)
    summary=details.groupby('Estimator',sort=False)[['Accuracy','Macro_F1','AUC','LogLoss','Brier']].agg(['mean','std'])
    summary.columns=['_'.join(x) for x in summary.columns]
    summary=summary.reset_index()
    pooled=[]
    for method,sub in preds.groupby('Estimator',sort=False):
        pooled.append({'Estimator':method,'Accuracy':accuracy_score(sub.y_true,sub.y_pred),'Macro_F1':f1_score(sub.y_true,sub.y_pred,average='macro'),'AUC':roc_auc_score(sub.y_true,sub.p_early),'LogLoss':log_loss(sub.y_true,np.clip(sub.p_early,1e-15,1-1e-15),labels=[0,1]),'Brier':brier_score_loss(sub.y_true,sub.p_early)})
    comparisons=[]
    base=preds[preds.Estimator=='MLE'].sort_values('Row_Index').reset_index(drop=True)
    for method in ESTIMATORS:
        sub=preds[preds.Estimator==method].sort_values('Row_Index').reset_index(drop=True)
        comparisons.append({'Estimator':method,'different_classes_vs_MLE':int(np.sum(sub.y_pred!=base.y_pred)),'mean_absolute_probability_difference_vs_MLE':float(np.mean(np.abs(sub.p_early-base.p_early)))})
    output_dir.mkdir(parents=True,exist_ok=True)
    details.to_csv(output_dir/'fold_metrics.csv',index=False)
    preds.to_csv(output_dir/'out_of_fold_predictions.csv',index=False)
    summary.to_csv(output_dir/'fold_summary.csv',index=False)
    pd.DataFrame(pooled).to_csv(output_dir/'pooled_metrics.csv',index=False)
    pd.DataFrame(comparisons).to_csv(output_dir/'mle_comparison.csv',index=False)
    pd.DataFrame(threshold_rows).to_csv(output_dir/'thresholds_by_fold.csv',index=False)
    metadata={'dataset_rows':len(df),'target_coding':{'0':'Late Blight','1':'Early Blight'},'folds':'Fixed corrected grouped five-fold assignments indexed by Row_Index','discretisation':'Training-only tertiles for each fold','alpha':ESTIMATORS,'tie_policy':'Training majority class; unseen MLE p=0.5','log_loss_clip':1e-15,'note':'Estimator comparison only; not nested selection; dataset source required separately'}
    (output_dir/'metadata.json').write_text(json.dumps(metadata,indent=2))
    return {'fold_summary':summary,'pooled':pd.DataFrame(pooled),'differences':pd.DataFrame(comparisons)}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--folds',type=Path,required=True);p.add_argument('--output',type=Path,default=Path('results'));a=p.parse_args()
    result=audit(a.data,a.folds,a.output)
    for k,v in result.items():print('\n'+k+'\n'+v.to_string(index=False))
