import pandas as pd,numpy as np
from scipy.stats import rankdata
from pathlib import Path
R=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent / "results";OUT.mkdir(parents=True,exist_ok=True);r=OUT;d=pd.read_csv(r/'M1_pooled_OOF_predictions.csv'); y=d.Actual.to_numpy();n=len(d); p={k:d[k+'_p_late'].to_numpy() for k in ['UP-FBI','NFRS','HDBC','Logistic regression']}
def met(yy,pv):
 lab=yy==0;pv=np.clip(pv,1e-15,1-1e-15);m=lab.sum();v=len(yy)-m
 return np.array([((pv>=.5)==lab).mean(),(rankdata(pv)[lab].sum()-m*(m+1)/2)/(m*v),-(lab*np.log(pv)+(1-lab)*np.log1p(-pv)).mean(),((pv-lab)**2).mean()])
rng=np.random.default_rng(20261218);B=2000;rows=[]
for name in ['NFRS','HDBC','Logistic regression']:
 v=[]
 for _ in range(B):
  ix=rng.integers(n,size=n);v.append(met(y[ix],p['UP-FBI'][ix])-met(y[ix],p[name][ix]))
 v=np.asarray(v);ob=met(y,p['UP-FBI'])-met(y,p[name]);
 for j,m in enumerate(['Accuracy','ROC-AUC','Log-loss','Brier score']):
  lo,hi=np.quantile(v[:,j],[.025,.975]);rows.append(dict(comparison='UP-FBI minus '+name,metric=m,pooled_difference=ob[j],ci95_lower=lo,ci95_upper=hi))
pd.DataFrame(rows).to_csv(r/'M1_paired_bootstrap_differences.csv',index=False)
print(pd.DataFrame(rows).to_string(index=False,float_format=lambda x:f'{x:.6f}'))
