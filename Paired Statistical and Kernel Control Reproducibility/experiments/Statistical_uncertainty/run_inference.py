from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata, binomtest, norm
R=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent / "results";OUT.mkdir(parents=True,exist_ok=True);r=OUT; d=pd.read_csv(r/'M1_pooled_OOF_predictions.csv'); y=d.Actual.to_numpy(); late=(y==0).astype(int); n=len(d)
names=['UP-FBI','NFRS','HDBC','Logistic regression'];p={k:d[k+'_p_late'].to_numpy() for k in names}; metrics=['Accuracy','ROC-AUC','Log-loss','Brier score']
def measure(yy,pr):
 yy=(yy==0).astype(int);pr=np.clip(pr,1e-15,1-1e-15);m=yy.sum();n=len(yy)-m
 auc=(rankdata(pr)[yy==1].sum()-m*(m+1)/2)/(m*n)
 return np.array([((pr>=.5)==yy).mean(),auc,-(yy*np.log(pr)+(1-yy)*np.log1p(-pr)).mean(),((pr-yy)**2).mean()])
observed={k:measure(y,p[k]) for k in names};B=2000;rng=np.random.default_rng(20261218)
boots={k:np.empty((B,4)) for k in names}
for b in range(B):
 ix=rng.integers(n,size=n)
 for k in names:boots[k][b]=measure(y[ix],p[k][ix])
rows=[]
for k in names:
 for j,metric in enumerate(metrics):
  low,high=np.percentile(boots[k][:,j],[2.5,97.5]);rows.append(dict(model=k,metric=metric,pooled_value=observed[k][j],ci95_lower=low,ci95_upper=high,resamples=B))
pd.DataFrame(rows).to_csv(r/'M1_bootstrap_95CI.csv',index=False)
rr=[];a=d['UP-FBI_pred'].to_numpy()==y
for k in names[1:]:
 b=d[k+'_pred'].to_numpy()==y; n10=int((a&~b).sum());n01=int((~a&b).sum())
 rr.append(dict(comparison='UP-FBI vs '+k,UP_correct_other_wrong=n10,UP_wrong_other_correct=n01,discordant=n10+n01,exact_McNemar_p=binomtest(n10,n10+n01,0.5).pvalue if n10+n01 else 1.0))
pd.DataFrame(rr).to_csv(r/'M1_mcnemar_tests.csv',index=False)
def delong(sc1,sc2):
 pos=late==1;neg=~pos;m=pos.sum();n=neg.sum();v10=[];v01=[];aucs=[]
 for sc in (sc1,sc2):
  posvals=sc[pos];negvals=sc[neg]
  cm=(posvals[:,None]>negvals[None,:]).astype('float32')+0.5*(posvals[:,None]==negvals[None,:])
  v10.append(cm.mean(1));v01.append(cm.mean(0));aucs.append(float(cm.mean()))
 cov=np.cov(v10,ddof=1)/m+np.cov(v01,ddof=1)/n
 delta=aucs[0]-aucs[1];se=np.sqrt(max(cov[0,0]+cov[1,1]-2*cov[0,1],0));z=delta/se if se>0 else np.nan
 return dict(auc_up=aucs[0],auc_other=aucs[1],delta_auc=delta,SE=se,z=z,delong_p=2*norm.sf(abs(z)),delta_ci95_lower=delta-1.96*se,delta_ci95_upper=delta+1.96*se)
rows=[dict(comparison='UP-FBI vs '+k,**delong(p['UP-FBI'],p[k])) for k in names[1:]]
pd.DataFrame(rows).to_csv(r/'M1_paired_DeLong_tests.csv',index=False)
print('CIs\n',pd.read_csv(r/'M1_bootstrap_95CI.csv').to_string(index=False,float_format=lambda x:f'{x:.6f}'))
print('McNemar\n',pd.read_csv(r/'M1_mcnemar_tests.csv').to_string(index=False))
print('DeLong\n',pd.read_csv(r/'M1_paired_DeLong_tests.csv').to_string(index=False,float_format=lambda x:f'{x:.6f}'))
