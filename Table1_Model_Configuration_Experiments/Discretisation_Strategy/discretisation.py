"""Training-only discretisation comparison for the direct conditional blight model.

Dataset encoding: Late Blight=0, Early Blight=1. No data is bundled.
Outer splits are the separately archived corrected grouped folds.
Inner model selection uses independent StratifiedGroupKFold partitions of each outer train set.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss, brier_score_loss

FEATURES=('Temperature','Humidity','Visibility')
TARGET='Disease in number'
SCHEMES={'tertiles':(1/3,2/3), 'quartiles_Q1_Q3':(.25,.75)}
ESS=5.0
ALPHA=ESS/54.0

def thresholds_of(train: pd.DataFrame, scheme: str):
    return {f:np.quantile(train[f].to_numpy(dtype=float),SCHEMES[scheme]).tolist() for f in FEATURES}

def encode(df: pd.DataFrame, thresholds: dict):
    return np.column_stack([np.where(df[f].to_numpy()<=thresholds[f][0],0,np.where(df[f].to_numpy()<=thresholds[f][1],1,2)) for f in FEATURES]).astype(int)

def infer(train:pd.DataFrame,test:pd.DataFrame,scheme:str):
    th=thresholds_of(train,scheme)
    tr=encode(train,th);te=encode(test,th)
    ids=tr[:,0]*9+tr[:,1]*3+tr[:,2]
    counts=np.zeros((27,2),dtype=np.int64)
    np.add.at(counts,(ids,train[TARGET].to_numpy(dtype=int)),1)
    tid=te[:,0]*9+te[:,1]*3+te[:,2]
    p=(counts[tid,1]+ALPHA)/(counts[tid].sum(axis=1)+2*ALPHA)
    major=np.argmax(np.bincount(train[TARGET].to_numpy(dtype=int),minlength=2))
    pred=np.where(p>.5,1,np.where(p<.5,0,major)).astype(int)
    return pred,p,th

def metrics(y,pred,p):
    return dict(Accuracy=float(accuracy_score(y,pred)),Macro_F1=float(f1_score(y,pred,average='macro')),
                AUC=float(roc_auc_score(y,p)),LogLoss=float(log_loss(y,np.clip(p,1e-15,1-1e-15),labels=[0,1])),
                Brier=float(brier_score_loss(y,p)))

def raw_groups(df):
    # tuple factorisation avoids numeric-string concatenation collisions
    return pd.factorize(pd.MultiIndex.from_frame(df[list(FEATURES)]))[0]

def audit(data:Path,folds:Path,output:Path):
    df=pd.read_excel(data)[list(FEATURES)+[TARGET]].copy()
    if df.isna().any().any():raise ValueError('Missing data detected')
    if set(df[TARGET].unique())!={0,1}:raise ValueError('Expected 0=Late,1=Early')
    fold_df=pd.read_csv(folds).sort_values('Row_Index').reset_index(drop=True)
    if len(fold_df)!=len(df) or not np.array_equal(fold_df.Row_Index,np.arange(len(df))):raise ValueError('Fold map not aligned with dataset rows')
    if set(fold_df.Fold)!={1,2,3,4,5}:raise ValueError('Need folds 1..5')
    assignments=fold_df.Fold.to_numpy();groups=raw_groups(df)
    for k in range(1,6):
        if set(groups[assignments==k]) & set(groups[assignments!=k]):raise ValueError('Leaking exact raw configurations')
    outer_metrics=[];out_preds=[];threshold_log=[];inner_metrics=[];selected=[];nested_metrics=[];nested_preds=[]
    for fold in range(1,6):
        train=df.iloc[np.where(assignments!=fold)[0]];test=df.iloc[np.where(assignments==fold)[0]]
        yt=test[TARGET].to_numpy(dtype=int)
        for scheme in SCHEMES:
            pred,p,th=infer(train,test,scheme)
            outer_metrics.append({'Fold':fold,'Scheme':scheme,'n_test':len(test),**metrics(yt,pred,p)})
            out_preds.extend({'Row_Index':int(idx),'Fold':fold,'Scheme':scheme,'y_true':int(y),'y_pred':int(z),'p_early':float(prob)} for idx,y,z,prob in zip(test.index,yt,pred,p))
            threshold_log.append({'Fold':fold,'Scheme':scheme,**{f'{f}_{i}':float(th[f][i]) for f in FEATURES for i in (0,1)}})
        # Inner splits created strictly from the outer training partition.
        outer_train_groups=raw_groups(train)
        cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42+fold)
        for inner_fold,(itr,ival) in enumerate(cv.split(train[list(FEATURES)],train[TARGET],groups=outer_train_groups),1):
            itrain=train.iloc[itr];ivalid=train.iloc[ival]
            for scheme in SCHEMES:
                pred,p,_=infer(itrain,ivalid,scheme)
                inner_metrics.append({'Outer_Fold':fold,'Inner_Fold':inner_fold,'Scheme':scheme,'n_val':len(ivalid),**metrics(ivalid[TARGET].to_numpy(),pred,p)})
        inner_frame=pd.DataFrame([r for r in inner_metrics if r['Outer_Fold']==fold])
        scores=inner_frame.groupby('Scheme')['LogLoss'].mean()
        best=sorted(SCHEMES,key=lambda s:(scores[s],s))[0]
        selected.append({'Outer_Fold':fold,'Selected_Scheme':best,'inner_mean_logloss':float(scores[best]),'tertiles_inner_logloss':float(scores['tertiles']),'quartiles_inner_logloss':float(scores['quartiles_Q1_Q3'])})
        pred,p,_=infer(train,test,best)
        nested_metrics.append({'Outer_Fold':fold,'Selected_Scheme':best,'n_test':len(test),**metrics(yt,pred,p)})
        nested_preds.extend({'Row_Index':int(idx),'Outer_Fold':fold,'Selected_Scheme':best,'y_true':int(y),'y_pred':int(z),'p_early':float(prob)} for idx,y,z,prob in zip(test.index,yt,pred,p))
    output.mkdir(parents=True,exist_ok=True)
    for fname,rows in [('outer_fold_metrics.csv',outer_metrics),('out_of_fold_predictions.csv',out_preds),('thresholds_by_fold.csv',threshold_log),('inner_fold_metrics.csv',inner_metrics),('selected_schemes.csv',selected),('nested_outer_metrics.csv',nested_metrics),('nested_oof_predictions.csv',nested_preds)]:pd.DataFrame(rows).to_csv(output/fname,index=False)
    outer=pd.DataFrame(outer_metrics)
    summary=outer.groupby('Scheme')[['Accuracy','Macro_F1','AUC','LogLoss','Brier']].agg(['mean','std']);summary.columns=['_'.join(t) for t in summary.columns]
    summary.to_csv(output/'summary.csv')
    nested=pd.DataFrame(nested_metrics)
    pooled=[]
    for scheme in SCHEMES:
        rows=pd.DataFrame(out_preds).query('Scheme==@scheme')
        pooled.append({'Scheme':scheme,**metrics(rows.y_true,rows.y_pred,rows.p_early)})
    pd.DataFrame(pooled).to_csv(output/'pooled_metrics.csv',index=False)
    meta={'n_rows':len(df),'sklearn_version':sklearn_version,'outer_folds':'corrected grouped fixed mapping; row order must be unchanged','inner_folds':'3-fold StratifiedGroupKFold(random_state=42+outer_fold)','class_labels':'0 Late Blight; 1 Early Blight; p_early scores','comparison':'train-only tertiles vs train-only Q1/Q3, fixed direct conditional 27-cell BDeu ESS 5','selection_criterion':'lowest mean inner-fold log-loss','dataset_included':False}
    (output/'metadata.json').write_text(json.dumps(meta,indent=2))
    print('Fixed grouped CV summary:\n',summary.to_string())
    print('\nNested structure selection:\n',pd.DataFrame(selected).to_string(index=False))
    print('\nNested CV mean:\n',nested[['Accuracy','Macro_F1','AUC','LogLoss','Brier']].mean().to_string())
    return summary,pd.DataFrame(selected),nested

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',required=True,type=Path);ap.add_argument('--folds',required=True,type=Path);ap.add_argument('--output',type=Path,default=Path('results'))
    a=ap.parse_args();audit(a.data,a.folds,a.output)
