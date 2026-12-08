import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss, accuracy_score
from scipy.special import logit
sys.path.insert(0, str(Path(__file__).parent))
from integration_ablation import FEATURES, fit_thresholds,fit_gaussian, fit_config_model, model_probabilities, nfrs_probabilities

out=Path(__file__).parent / 'results';out.mkdir(exist_ok=True)
raw=pd.read_excel(Path(__file__).parent / 'Disease with Weather.xlsx')
df=raw[list(FEATURES)+['Disease in number']].reset_index(drop=True)
folds=pd.read_csv(Path(__file__).parent / 'grouped_folds_corrected_reference.csv').Fold.to_numpy()
y=(df['Disease in number'].to_numpy()==0).astype(int)
groups=pd.factorize(pd.MultiIndex.from_frame(df[list(FEATURES)]))[0]
models=['PW-FBI','UP-FBI','NFRS','HDBC']

def predict_model(tr_idx,te_idx):
    tr,te=df.iloc[tr_idx],df.iloc[te_idx]
    thresh=fit_thresholds(tr);mf=fit_gaussian(tr,thresh); prior,cpt=fit_config_model(tr,thresh)
    preds=model_probabilities(te,thresh,mf,prior,cpt)
    preds['NFRS']=nfrs_probabilities(tr,te,mf)
    return {name:preds[name][:,0] for name in models}

def evaluate(yt,p):
    return {'auc':roc_auc_score(yt,p),'log_loss':log_loss(yt,p,labels=[0,1]),'brier':brier_score_loss(yt,p),'accuracy':accuracy_score(yt,p>0.5)}

all_rows=[]; oof=[]
for fold in range(1,6):
    outer_tr=np.flatnonzero(folds!=fold); outer_te=np.flatnonzero(folds==fold)
    assert not set(groups[outer_tr]) & set(groups[outer_te])
    split=StratifiedGroupKFold(n_splits=3, shuffle=True,random_state=42)
    inn={name:np.full(len(outer_tr),np.nan) for name in models}
    for ii,(tr_pos,val_pos) in enumerate(split.split(df.iloc[outer_tr][list(FEATURES)],y[outer_tr],groups[outer_tr])):
        pp=predict_model(outer_tr[tr_pos],outer_tr[val_pos])
        for name in models:inn[name][val_pos]=pp[name]
    assert all(np.isfinite(z).all() for z in inn.values())
    test_preds=predict_model(outer_tr,outer_te)
    for name in models:
        base=test_preds[name];calibration_x=inn[name];yt=y[outer_te]
        # Platt on logit score to flexibly correct slopes and intercepts.
        cal_lr=LogisticRegression(C=1e6,max_iter=3000,random_state=42)
        cal_lr.fit(logit(np.clip(calibration_x,1e-8,1-1e-8)).reshape(-1,1),y[outer_tr])
        platt=cal_lr.predict_proba(logit(np.clip(base,1e-8,1-1e-8)).reshape(-1,1))[:,1]
        iso=IsotonicRegression(out_of_bounds='clip',y_min=0,y_max=1)
        iso.fit(calibration_x,y[outer_tr])
        isotonic=iso.predict(base)
        for method,p in [('Uncalibrated',base),('Platt',platt),('Isotonic',isotonic)]:
            m=evaluate(yt,p)
            all_rows.append({'fold':fold,'model':name,'method':method,'n_test':len(outer_te),**m})
            oof.extend({'row_index':int(ix),'fold':fold,'model':name,'method':method,'actual_late':int(y[ix]),'p_late':float(prob)} for ix,prob in zip(outer_te,p))
    print('fold',fold,'complete',flush=True)
rows=pd.DataFrame(all_rows);rows.to_csv(out/'fold_metrics.csv',index=False)
means=rows.groupby(['model','method'],sort=False)[['accuracy','auc','log_loss','brier']].mean().reset_index();means.to_csv(out/'mean_metrics.csv',index=False)
preds=pd.DataFrame(oof);preds.to_csv(out/'oof_predictions.csv',index=False)
(out/'protocol.json').write_text(json.dumps({'data':'Disease with Weather(10).xlsx; original row order','outer':'corrected 5 grouped folds', 'inner':'3 StratifiedGroupKFold folds inside each outer training fold; training-only calibration labels','calibration_methods':['Platt logistic recalibration of logit input score','Isotonic regression'], 'positive_class':'Late Blight, source class 0','reported_statistics':'mean of five outer test folds, descriptive only','no_statistical_tests':True},indent=2))
print(means.to_string(index=False,float_format=lambda x:f'{x:.5f}'))
