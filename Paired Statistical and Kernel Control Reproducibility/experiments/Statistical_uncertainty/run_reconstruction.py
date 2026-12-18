"""M1: fixed corrected grouped folds, four models; paired intervals/tests.
Dataset and fold data from supplied artifacts. Reconstructs HDBC and logistic baseline;
NFRS final fuzzy-rule classifier from preliminary m2 code; UP-FBI from audited M3 OOF.
"""
from pathlib import Path
from itertools import product
import numpy as np, pandas as pd
from scipy.stats import rankdata, norm, binomtest
from sklearn.metrics import accuracy_score,roc_auc_score,log_loss,brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold,GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from artifact_tool import Blob,SpreadsheetFile
R=Path(__file__).resolve().parents[2]
DATA=R / "data"
OUT=Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True,exist_ok=True)
s=SpreadsheetFile.import_xlsx(Blob.load(str(DATA/'Disease with Weather.xlsx'))).worksheets.items[0]
v=s.get_range('A1:H4021').values
X=np.asarray([[float(a[i]) for i in (0,1,4)] for a in v[1:]],float)
y=np.asarray([int(a[7]) for a in v[1:]],int)
f=pd.read_csv(DATA/'grouped_folds.csv').Fold.to_numpy(int)
assert len(y)==4020 and set(f)==set(range(1,6))
_,groups=np.unique(X,axis=0,return_inverse=True)
assert all(len(set(f[groups==g]))==1 for g in np.unique(groups))
N=len(y);late=(y==0).astype(int)
up=pd.read_csv(R/'experiments'/'M3_gaussian_kernel_control'/'results'/'M3_standardized_cell_centroid_oof_predictions.csv')
up=up[up.method=='UP-FBI (fuzzy memberships)'].sort_values('Row_Index').reset_index(drop=True)
assert np.array_equal(up.Row_Index.to_numpy(),np.arange(N)) and np.array_equal(up.Actual.to_numpy(),y)
p={name:np.full(N,np.nan) for name in ['UP-FBI','NFRS','HDBC','Logistic regression']}
p['UP-FBI'][:]=up.p_late.to_numpy()
fold_details=[]
config=np.array(list(product(range(3),repeat=3)))
for fold in range(1,6):
 tr=np.where(f!=fold)[0];te=np.where(f==fold)[0]
 xt=X[tr];xv=X[te];yt=y[tr]
 cut=np.quantile(xt,[1/3,2/3],axis=0)
 states=np.sum(xt[:,:,None]>cut.T[None,:,:],axis=2) if False else (xt>cut[0]).astype(int)+(xt>cut[1]).astype(int)
 st_test=(xv>cut[0]).astype(int)+(xv>cut[1]).astype(int)
 idx=states[:,0]*9+states[:,1]*3+states[:,2]
 idx_test=st_test[:,0]*9+st_test[:,1]*3+st_test[:,2]
 counts=np.zeros((27,2));np.add.at(counts,(idx,yt),1)
 alpha=5/(2*27)
 cpt=(counts+alpha)/(counts.sum(axis=1,keepdims=True)+2*alpha)
 p['HDBC'][te]=cpt[idx_test,0]
 # fuzzy-only final NFRS: train rule confidence and infer class support
 mu=np.zeros((3,3));sd=np.zeros((3,3))
 for j in range(3):
  for k in range(3):
   a=xt[states[:,j]==k,j]
   mu[j,k]=a.mean();sd[j,k]=max(a.std(ddof=0),1e-6)
 def activ(z):
  memb=np.exp(-.5*((z[:,:,None]-mu[None,:,:])/sd[None,:,:])**2)
  return memb[:,0,config[:,0]]*memb[:,1,config[:,1]]*memb[:,2,config[:,2]]
 a=activ(xt)
 support=np.column_stack([a[yt==c].sum(axis=0) for c in (0,1)])
 winner=support.argmax(axis=1)
 confidence=support[np.arange(27),winner]/support.sum(axis=1)
 weighted=activ(xv)*confidence
 classsupport=np.column_stack([weighted[:,winner==c].sum(axis=1) for c in (0,1)])
 p['NFRS'][te]=classsupport[:,0]/classsupport.sum(axis=1)
 # manuscript logistic: train-only normalization, inner 3-fold SGKF, optimize Late Blight ROC AUC
 sgkf=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=42)
 pipe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=4000,solver='lbfgs'))
 gs=GridSearchCV(pipe,{'logisticregression__C':[.1,1.,10.]},scoring='roc_auc',cv=sgkf,n_jobs=1)
 # sklearn binary roc_auc score assumes class 1; ranks inverted from Late but equivalent if consistent.
 gs.fit(xt,yt,groups=groups[tr])
 p['Logistic regression'][te]=gs.predict_proba(xv)[:,list(gs.best_estimator_.classes_).index(0)]
 fold_details.append({'fold':fold,'n_test':len(te),'logistic_best_C':gs.best_params_['logisticregression__C'],
  'up_acc':accuracy_score(y[te],(p['UP-FBI'][te]<.5).astype(int)),
  'nfrs_acc':accuracy_score(y[te],(p['NFRS'][te]<.5).astype(int)),
  'hdbc_acc':accuracy_score(y[te],(p['HDBC'][te]<.5).astype(int)),
  'logistic_acc':accuracy_score(y[te],(p['Logistic regression'][te]<.5).astype(int))})
print('Fold-level checks:',pd.DataFrame(fold_details).to_string(index=False),flush=True)
for name,pr in p.items():
 assert np.isfinite(pr).all()
 print(name,'mean-fold acc',np.mean([accuracy_score(y[f==k],(pr[f==k]<.5).astype(int)) for k in range(1,6)]), 'auc',np.mean([roc_auc_score(late[f==k],pr[f==k]) for k in range(1,6)]),flush=True)
# probability and hard prediction records
pd.DataFrame({'Row_Index':np.arange(N),'Fold':f,'Actual':y,**{k+'_p_late':v for k,v in p.items()},**{k+'_pred':(v<.5).astype(int) for k,v in p.items()}}).to_csv(OUT/'M1_pooled_OOF_predictions.csv',index=False)
pd.DataFrame(fold_details).to_csv(OUT/'M1_fold_reconstruction_checks.csv',index=False)

