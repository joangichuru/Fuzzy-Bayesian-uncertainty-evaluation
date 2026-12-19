"""Reviewer 4 M4: grouped-five-fold configuration-frequency exponent sensitivity.
Fixed folds and BDeu ESS5; gamma in {0,.5,1}.
Dataset 0=Late Blight, 1=Early Blight. Reproduces original UP/PW endpoints.
"""
from pathlib import Path
from itertools import product
import numpy as np,pandas as pd
from artifact_tool import Blob, SpreadsheetFile
from sklearn.metrics import accuracy_score,roc_auc_score,log_loss,brier_score_loss,f1_score
R=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent/'results'
OUT.mkdir(parents=True, exist_ok=True)
s=SpreadsheetFile.import_xlsx(Blob.load(str(R/'data'/'Disease with Weather.xlsx'))).worksheets.items[0]
v=s.get_range('A1:H4021').values
X=np.asarray([[float(a[i]) for i in (0,1,4)] for a in v[1:]])
y=np.asarray([int(a[7]) for a in v[1:]])
fold_table=pd.read_csv(R/'data'/'grouped_folds.csv').sort_values('Row_Index')
assert np.array_equal(fold_table.Row_Index.to_numpy(), np.arange(len(y))), 'Fold indices do not match dataset rows'
f=fold_table.Fold.to_numpy(int)
assert sorted(np.unique(f).tolist())==[1,2,3,4,5] and len(f)==len(y)
configs=np.array(list(product(range(3),repeat=3)),int)
alpha=5/(2*27)
rows=[];pred=[]
for fold in range(1,6):
 tr=np.flatnonzero(f!=fold);te=np.flatnonzero(f==fold);xt=X[tr];xv=X[te]
 cut=np.quantile(xt,[1/3,2/3],axis=0)
 st=(xt>cut[0]).astype(int)+(xt>cut[1]).astype(int)
 idx=st[:,0]*9+st[:,1]*3+st[:,2]
 mu=np.zeros((3,3));sd=np.zeros((3,3))
 for j in range(3):
  for k in range(3):
   z=xt[st[:,j]==k,j];mu[j,k]=z.mean();sd[j,k]=max(z.std(ddof=0),1e-6)
 z=(xv[:,:,None]-mu[None,:,:])/sd[None,:,:]
 m=np.exp(-.5*z*z)
 w=m[:,0,configs[:,0]]*m[:,1,configs[:,1]]*m[:,2,configs[:,2]]
 counts=np.zeros((27,2));np.add.at(counts,(idx,y[tr]),1)
 cj=counts.sum(axis=1)
 prior=cj/cj.sum()
 cpt=(counts+alpha)/(cj[:,None]+2*alpha)
 for gamma in (0.,.5,1.):
  wg=w*(prior[None,:]**gamma)
  q=wg/np.maximum(wg.sum(axis=1,keepdims=True),1e-300)
  p=q@cpt
  late=(y[te]==0).astype(int);pl=np.clip(p[:,0],1e-14,1-1e-14)
  predclass=p.argmax(axis=1)
  en=-np.sum(p*np.log(np.maximum(p,1e-300)),axis=1)
  bins=np.minimum((pl*10).astype(int),9);ece=0.
  for b in range(10):
   sel=bins==b
   if sel.any():ece+=sel.mean()*abs(late[sel].mean()-pl[sel].mean())
  rows.append(dict(Fold=fold,Gamma=gamma,N=len(te),Accuracy=accuracy_score(y[te],predclass),Macro_F1=f1_score(y[te],predclass,average='macro'),ROC_AUC=roc_auc_score(late,pl),Log_loss=log_loss(late,pl,labels=[0,1]),Brier=brier_score_loss(late,pl),ECE=ece,Mean_entropy=float(en.mean()),Empty_cells=int((cj==0).sum())))
  pred.extend(dict(Row_Index=int(i),Fold=fold,Gamma=gamma,Actual=int(y[i]),P_Late=float(prob[0]),Pred=int(prob.argmax())) for i,prob in zip(te,p))
res=pd.DataFrame(rows);oof=pd.DataFrame(pred)
res.to_csv(OUT/'M4_configuration_prior_gamma_fold_results.csv',index=False)
oof.to_csv(OUT/'M4_configuration_prior_gamma_oof_predictions.csv',index=False)
print(res.groupby('Gamma')[['Accuracy','ROC_AUC','Log_loss','Brier','ECE','Mean_entropy']].agg(['mean','std']).to_string(float_format=lambda z:f'{z:.7f}'))
print('\nFOLD DETAIL\n',res[['Fold','Gamma','Accuracy','ROC_AUC','Log_loss','Brier','ECE','Mean_entropy']].to_string(index=False,float_format=lambda z:f'{z:.6f}'))

# Pooled ECE is distinct from the mean of fold ECE values.
for gamma, g in oof.groupby('Gamma'):
    actual=(g.Actual.to_numpy()==0).astype(int)
    pl=g.P_Late.to_numpy()
    bins=np.minimum((pl*10).astype(int),9)
    ece=sum(float((bins==b).mean()*abs(actual[bins==b].mean()-pl[bins==b].mean())) for b in range(10) if (bins==b).any())
    print(f'gamma={gamma:g} pooled ECE={ece:.6f}')
