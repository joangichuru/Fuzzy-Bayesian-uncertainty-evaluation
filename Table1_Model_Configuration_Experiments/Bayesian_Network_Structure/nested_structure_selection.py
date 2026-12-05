"""Leakage-controlled nested grouped cross-validation for BN structure selection.

Outer folds are the previously published corrected grouped partition. The three
inner folds are generated *only* among each outer training partition, grouped
by exact raw predictor triples. Models are selected by mean inner log loss.
The selected model is refit on the full outer training fold before testing.

This is a reconstructed comparison (tertiles; BDeu ESS=5), not a historical
reproduction of the earlier quartile/MLE Table 1 study.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss, brier_score_loss
from compare_structures import FEATURES, TARGET, fit_thresholds, discretize, direct_predict, naive_predict
from compare_tan import tan_predict
from compare_general_bic import general_predict

CANDIDATES = ('Direct configuration', 'Naive Bayes', 'Tree-augmented naive Bayes', 'General learned BN')

def predict_model(name, xt, yt, xv, ess=5):
    if name == 'Direct configuration':
        pred, prob = direct_predict(xt, yt, xv, ess)
    elif name == 'Naive Bayes':
        pred, prob = naive_predict(xt, yt, xv, ess)
    elif name == 'Tree-augmented naive Bayes':
        pred, prob, _, _ = tan_predict(xt, yt, xv, ess)
    elif name == 'General learned BN':
        pred, prob, _, _ = general_predict(xt, yt, xv, ess)
    else:
        raise ValueError(f'Unknown candidate: {name}')
    return np.asarray(pred, int), np.asarray(prob, float)

def scores(y, pred, p):
    return dict(accuracy=float(accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, average='macro')),
                auc_early=float(roc_auc_score(y, p)),
                log_loss=float(log_loss(y, p, labels=[0, 1])),
                brier=float(brier_score_loss(y, p)))

def load_data(dataset, splits):
    df=pd.read_excel(dataset)
    x=df[FEATURES].copy()
    y=df[TARGET].astype(int).to_numpy()
    sp=pd.read_csv(splits)
    if len(sp)!=len(df) or not np.array_equal(sp.Row_Index.to_numpy(),np.arange(len(df))):
        raise ValueError('Split file must match row count and exact source row order')
    folds=sp.Fold.to_numpy()
    key=list(map(tuple,x.to_numpy()))
    grouper=pd.DataFrame({'key':key,'fold':folds})
    if (grouper.groupby('key').fold.nunique()>1).any():
        raise ValueError('Repeated predictor triple crossed outer folds')
    return x, y, folds, pd.factorize(pd.Series(key), sort=False)[0]

def run(dataset, splits, seed=42, ess=5):
    x,y,folds,groups=load_data(dataset,splits)
    inner_rows=[]; outer_rows=[]; pred_rows=[]; selected_rows=[]
    for fold in sorted(np.unique(folds)):
        outer_train=np.flatnonzero(folds!=fold)
        outer_test=np.flatnonzero(folds==fold)
        # Distinct groups with a fixed seed; outer test rows never enter inner CV.
        cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed)
        splits_inner=list(cv.split(x.iloc[outer_train],y[outer_train],groups[outer_train]))
        inner_metrics={m:[] for m in CANDIDATES}
        for inner_idx,(tr_local,va_local) in enumerate(splits_inner,1):
            tr=outer_train[tr_local]; va=outer_train[va_local]
            assert not np.intersect1d(groups[tr],groups[va]).size
            assert not np.intersect1d(tr,outer_test).size
            assert not np.intersect1d(va,outer_test).size
            th=fit_thresholds(x.iloc[tr])
            train_x=discretize(x.iloc[tr],th)
            valid_x=discretize(x.iloc[va],th)
            for model in CANDIDATES:
                pred,p=predict_model(model,train_x,y[tr],valid_x,ess)
                result=scores(y[va],pred,p)
                inner_rows.append({'outer_fold':int(fold),'inner_fold':inner_idx,
                                   'candidate':model,'n_train':len(tr),'n_validation':len(va),**result})
                inner_metrics[model].append(result['log_loss'])
        means={m:float(np.mean(vals)) for m,vals in inner_metrics.items()}
        # Stable candidate order handles exact ties.
        chosen=min(CANDIDATES,key=lambda m:means[m])
        selected_rows.append({'outer_fold':int(fold),'n_train':len(outer_train),'n_test':len(outer_test),
                              'chosen_structure':chosen,'selection_metric':'mean_inner_log_loss',
                              **{'inner_logloss_'+m.lower().replace(' ','_').replace('-','_'):means[m] for m in CANDIDATES}})
        th=fit_thresholds(x.iloc[outer_train]); xt=discretize(x.iloc[outer_train],th)
        xv=discretize(x.iloc[outer_test],th)
        pred,p=predict_model(chosen,xt,y[outer_train],xv,ess)
        outer_rows.append({'outer_fold':int(fold),'chosen_structure':chosen,'n_test':len(outer_test),
                           **scores(y[outer_test],pred,p)})
        for idx,yy,yp,prob in zip(outer_test,y[outer_test],pred,p):
            pred_rows.append({'row_index':int(idx),'outer_fold':int(fold),'chosen_structure':chosen,
                              'y_true':int(yy),'y_pred':int(yp),'p_early':float(prob)})
    outer=pd.DataFrame(outer_rows)
    inner=pd.DataFrame(inner_rows)
    picks=pd.DataFrame(selected_rows)
    preds=pd.DataFrame(pred_rows).sort_values('row_index').reset_index(drop=True)
    if not np.array_equal(preds.row_index.to_numpy(), np.arange(len(x))):
        raise AssertionError('Outer predictions do not cover each observation exactly once')
    summary={'n_observations':int(len(x)),'candidate_models':list(CANDIDATES),
             'selection_metric':'unweighted mean of three inner-fold log losses',
             'selection_frequency':{model:int((picks.chosen_structure==model).sum()) for model in CANDIDATES},
             'mean_outer_fold_metrics':{metric:float(outer[metric].mean()) for metric in ['accuracy','macro_f1','auc_early','log_loss','brier']},
             'sd_outer_fold_metrics':{metric:float(outer[metric].std(ddof=1)) for metric in ['accuracy','macro_f1','auc_early','log_loss','brier']},
             'pooled_oof_metrics':scores(preds.y_true.to_numpy(),preds.y_pred.to_numpy(),preds.p_early.to_numpy()),
             'sklearn_version':sklearn.__version__, 'python_version':platform.python_version(),
             'seed':seed,'bdeu_equivalent_sample_size':ess,
             'data':Path(dataset).name,'outer_splits':Path(splits).name,
             'dataset_sha256':hashlib.sha256(Path(dataset).read_bytes()).hexdigest(),
             'fold_assignments_sha256':hashlib.sha256(Path(splits).read_bytes()).hexdigest(),
             'label_convention':'0 Late Blight; 1 Early Blight',
             'protocol_note':'Outer corrected grouped folds; inner StratifiedGroupKFold; train-only tertiles; train-only learned BIC DAG and TAN edges; no hyperparameter search beyond structure; not a historical Table 1 replication'}
    return inner,outer,picks,preds,summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',required=True,type=Path)
    p.add_argument('--splits',default=Path(__file__).with_name('grouped_folds_corrected_reference.csv'),type=Path)
    p.add_argument('--output',default=Path(__file__).with_name('results'),type=Path)
    args=p.parse_args()
    inner,outer,picks,preds,summary=run(args.dataset,args.splits)
    args.output.mkdir(parents=True,exist_ok=True)
    inner.to_csv(args.output/'inner_fold_metrics.csv',index=False)
    outer.to_csv(args.output/'outer_fold_metrics.csv',index=False)
    picks.to_csv(args.output/'selected_structures.csv',index=False)
    preds.to_csv(args.output/'nested_oof_predictions.csv',index=False)
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(picks[['outer_fold','chosen_structure']].to_string(index=False))
    print('\nMean outer-fold metrics:')
    print(json.dumps(summary['mean_outer_fold_metrics'],indent=2))
    print('\nSelection frequency:',summary['selection_frequency'])
if __name__=='__main__':main()
