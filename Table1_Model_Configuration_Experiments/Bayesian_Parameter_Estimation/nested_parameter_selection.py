"""Nested grouped estimator selection, outer splits from corrected reference folds.
Selection minimizes average inner-fold log-loss; use no outer labels during selection.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score,roc_auc_score,log_loss,brier_score_loss
from parameter_estimation import FEATURES,TARGET,ESTIMATORS,train_thresholds,discretise,fit_counts,predict

def nested(data_file:Path, folds_file:Path, output_dir:Path):
    df=pd.read_excel(data_file)[list(FEATURES)+[TARGET]].copy()
    folds=pd.read_csv(folds_file).sort_values('Row_Index')
    assert len(folds)==len(df) and (folds.Row_Index.to_numpy()==np.arange(len(df))).all()
    assignment=folds.Fold.to_numpy()
    group_ids=pd.factorize(df[list(FEATURES)].apply(tuple,axis=1))[0]
    outputs=[];inner_rows=[];selection_rows=[]
    for outer in range(1,6):
        train_idx=np.where(assignment!=outer)[0]
        test_idx=np.where(assignment==outer)[0]
        y_outer_train=df.iloc[train_idx][TARGET].to_numpy(dtype=int)
        groups_outer=group_ids[train_idx]
        sgkf=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
        for inner,(tr_local,va_local) in enumerate(sgkf.split(df.iloc[train_idx][list(FEATURES)],y_outer_train,groups_outer),1):
            tr=df.iloc[train_idx[tr_local]];va=df.iloc[train_idx[va_local]]
            th=train_thresholds(tr);counts=fit_counts(discretise(tr,th),tr[TARGET].to_numpy(dtype=int))
            disc=discretise(va,th);majority=int(np.argmax(np.bincount(tr[TARGET].to_numpy(dtype=int),minlength=2)))
            for method,alpha in ESTIMATORS.items():
                _,p=predict(counts,disc,alpha,majority)
                score=log_loss(va[TARGET].to_numpy(dtype=int),np.clip(p,1e-15,1-1e-15),labels=[0,1])
                inner_rows.append({'Outer_Fold':outer,'Inner_Fold':inner,'Estimator':method,'LogLoss':score,'n_validation':len(va)})
        scores=pd.DataFrame(inner_rows)
        score_means=scores[scores.Outer_Fold==outer].groupby('Estimator')['LogLoss'].mean()
        chosen=min(ESTIMATORS,key=lambda m:(score_means[m],list(ESTIMATORS).index(m)))
        selection_rows.append({'Outer_Fold':outer,'Estimator_Selected':chosen,'Mean_Inner_LogLoss':float(score_means[chosen])})
        tr=df.iloc[train_idx];te=df.iloc[test_idx]
        th=train_thresholds(tr);ct=fit_counts(discretise(tr,th),tr[TARGET].to_numpy(dtype=int))
        pr,pp=predict(ct,discretise(te,th),ESTIMATORS[chosen],int(np.argmax(np.bincount(tr[TARGET].to_numpy(dtype=int),minlength=2))))
        outputs.extend({'Row_Index':int(i),'Outer_Fold':outer,'Estimator_Selected':chosen,'y_true':int(t),'y_pred':int(p),'p_early':float(prob)} for i,t,p,prob in zip(test_idx,te[TARGET],pr,pp))
    outer_df=pd.DataFrame(outputs)
    metrics=[]
    for fold,s in outer_df.groupby('Outer_Fold'):
        metrics.append({'Outer_Fold':fold,'Accuracy':accuracy_score(s.y_true,s.y_pred),'AUC':roc_auc_score(s.y_true,s.p_early),'LogLoss':log_loss(s.y_true,np.clip(s.p_early,1e-15,1-1e-15),labels=[0,1]),'Brier':brier_score_loss(s.y_true,s.p_early)})
    output_dir.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(inner_rows).to_csv(output_dir/'nested_inner_scores.csv',index=False)
    pd.DataFrame(selection_rows).to_csv(output_dir/'nested_selected_estimators.csv',index=False)
    outer_df.to_csv(output_dir/'nested_outer_predictions.csv',index=False)
    pd.DataFrame(metrics).to_csv(output_dir/'nested_outer_metrics.csv',index=False)
    return pd.DataFrame(selection_rows),pd.DataFrame(metrics)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True,type=Path);p.add_argument('--folds',required=True,type=Path);p.add_argument('--output',type=Path,default=Path('results'));x=p.parse_args()
    a,b=nested(x.data,x.folds,x.output);print(a.to_string(index=False));print(b.to_string(index=False));print('Mean:',b.mean(numeric_only=True).to_dict())
