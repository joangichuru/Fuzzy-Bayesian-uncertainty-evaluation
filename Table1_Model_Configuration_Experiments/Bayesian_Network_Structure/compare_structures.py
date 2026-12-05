"""Reproducible grouped evaluation of direct configuration vs naive Bayes classifiers.

The direct classifier estimates P(D|T,H,V) from joint configuration counts,
not the full weather-root factorization of a four-node BN. Labels: 0 Late, 1 Early.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss, brier_score_loss

FEATURES = ['Temperature', 'Humidity', 'Visibility']
TARGET = 'Disease in number'


def fit_thresholds(train, scheme='tertile'):
    qs = (1/3, 2/3) if scheme == 'tertile' else (0.25, 0.75)
    return {c: tuple(train[c].quantile(qs).to_numpy()) for c in FEATURES}


def discretize(data, thresholds):
    return np.column_stack([np.where(data[c].to_numpy() <= thresholds[c][0], 0,
                    np.where(data[c].to_numpy() <= thresholds[c][1], 1, 2)) for c in FEATURES]).astype(int)


def direct_predict(train_x, y, test_x, ess=5):
    # BDeu smoothing for 27 configurations and 2 possible class states.
    alpha = ess/(2*27)
    counts = np.zeros((3,3,3,2),dtype=int)
    for (t,h,v), d in zip(train_x,y): counts[t,h,v,d] += 1
    selected = counts[test_x[:,0], test_x[:,1], test_x[:,2]]
    p_early = (selected[:,1]+alpha)/(selected.sum(axis=1)+2*alpha)
    majority = np.bincount(y,minlength=2).argmax()
    pred = np.where(p_early > 0.5, 1, np.where(p_early < 0.5,0, majority))
    return pred.astype(int), p_early


def naive_predict(train_x, y, test_x, ess=5):
    # Match exact estimator conventions in RevisedBN.ipynb cell 4.
    alpha_d = ess/2
    alpha_x = ess/(3*2)
    prior = (np.bincount(y,minlength=2)+alpha_d)/(len(y)+2*alpha_d)
    likelihoods = []
    for j in range(3):
        cnt = np.array([np.bincount(train_x[y==d,j], minlength=3) for d in (0,1)])
        likelihoods.append((cnt+alpha_x)/(cnt.sum(axis=1,keepdims=True)+3*alpha_x))
    logs=np.tile(np.log(prior),(len(test_x),1))
    for j in range(3): logs += np.log(likelihoods[j][:,test_x[:,j]].T)
    logs-=logs.max(axis=1,keepdims=True)
    probs=np.exp(logs);probs/=probs.sum(axis=1,keepdims=True)
    return probs.argmax(axis=1), probs[:,1]


def evaluate(dataset, split_file, scheme='tertile', ess=5):
    data=pd.read_excel(dataset)
    x=data[FEATURES].copy()
    y=data[TARGET].astype(int).to_numpy()
    splits=pd.read_csv(split_file)
    if len(splits)!=len(data) or not np.array_equal(splits['Row_Index'].to_numpy(),np.arange(len(data))):
        raise ValueError('Split row indices do not match the dataset ordering')
    fold_assignments=splits['Fold'].to_numpy()
    # Explicitly verify that identical predictor tuples do not cross folds.
    group=pd.DataFrame({'key': list(map(tuple,x.to_numpy())), 'fold':fold_assignments})
    if (group.groupby('key')['fold'].nunique()>1).any(): raise ValueError('Exact configuration leakage across folds')
    rows=[]; pred_rows=[]; all_pred={}
    for model in ['Direct configuration','Naive Bayes']:
        all_pred[model]=np.empty(len(data),dtype=int)
        for fold in sorted(np.unique(fold_assignments)):
            test=fold_assignments==fold; train=~test
            thresholds=fit_thresholds(x.iloc[train], scheme=scheme)
            train_x=discretize(x.iloc[train], thresholds)
            test_x=discretize(x.iloc[test], thresholds)
            pred,p1=(direct_predict if model=='Direct configuration' else naive_predict)(train_x,y[train],test_x,ess)
            yt=y[test]
            all_pred[model][test]=pred
            rows.append({'model':model,'fold':int(fold),'n':int(sum(test)), 'accuracy':accuracy_score(yt,pred), 'macro_f1':f1_score(yt,pred,average='macro'), 'auc_early':roc_auc_score(yt,p1),'log_loss':log_loss(yt,p1,labels=[0,1]),'brier':brier_score_loss(yt,p1)})
            for idx, yy, pp, prob in zip(np.where(test)[0],yt,pred,p1):
                pred_rows.append({'row_index':int(idx),'fold':int(fold),'model':model,'y_true':int(yy),'y_pred':int(pp),'p_early':float(prob)})
    summary=[]
    folds=pd.DataFrame(rows)
    for model,g in folds.groupby('model',sort=False):
        record={'model':model}
        for col in ['accuracy','macro_f1','auc_early','log_loss','brier']:
            record[col+'_mean']=g[col].mean();record[col+'_sd']=g[col].std(ddof=1)
        summary.append(record)
    diag={'direct_better_naive':int(((all_pred['Direct configuration']==y)&(all_pred['Naive Bayes']!=y)).sum()),'naive_better_direct':int(((all_pred['Naive Bayes']==y)&(all_pred['Direct configuration']!=y)).sum())}
    return folds, pd.DataFrame(summary),pd.DataFrame(pred_rows),diag


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',required=True,type=Path)
    parser.add_argument('--splits',required=True,type=Path)
    parser.add_argument('--out',default='results',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    folds,summary,preds,diag=evaluate(args.dataset,args.splits)
    folds.to_csv(args.out/'fold_metrics.csv',index=False)
    summary.to_csv(args.out/'summary.csv',index=False)
    preds.to_csv(args.out/'oof_predictions.csv',index=False)
    (args.out/'metadata.json').write_text(json.dumps({'dataset':str(args.dataset.name),'splits':str(args.splits.name),'scikit_learn':sklearn_version,'scheme':'tertile','estimator':'bdeu','ess':5,'class_encoding':{'0':'Late Blight','1':'Early Blight'},'paired_diagnostics':diag},indent=2))
    print(summary.to_string(index=False, float_format=lambda x:f'{x:.6f}'))
    print('Paired diagnostics:',diag)

if __name__=='__main__': main()
