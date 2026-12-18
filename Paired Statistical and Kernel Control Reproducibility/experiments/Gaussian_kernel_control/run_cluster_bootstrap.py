"""Paired cluster bootstrap for fixed OOF predictions of M3 literal control.
Resamples identical predictor triples as clusters. Post-hoc descriptive intervals.
"""
import numpy as np,pandas as pd
from pathlib import Path
from artifact_tool import Blob,SpreadsheetFile
R=Path(__file__).resolve().parents[2]
DATA=R / "data"
OUT=Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True,exist_ok=True)
o=pd.read_csv(OUT/'M3_standardized_cell_centroid_oof_predictions.csv')
methods=['UP-FBI (fuzzy memberships)','Standardized-cell centroid Gaussian kernel']
p=o.pivot(index='Row_Index',columns='method',values='p_late').sort_index()
assert list(p.index)==list(range(4020)) and set(p.columns)==set(methods)
y=o[o.method==methods[0]].sort_values('Row_Index').Actual.to_numpy()
late=(y==0).astype(float)
p1=p[methods[0]].to_numpy();p2=p[methods[1]].to_numpy()
s=SpreadsheetFile.import_xlsx(Blob.load(str(DATA/'Disease with Weather.xlsx'))).worksheets.items[0]
v=s.get_range('A2:H4021').values
X=np.asarray([[float(a[i]) for i in [0,1,4]] for a in v],float)
_,group=np.unique(X,axis=0,return_inverse=True)
G=group.max()+1
acc1=(np.where(p1>=.5,0,1)==y).astype(float)
acc2=(np.where(p2>=.5,0,1)==y).astype(float)
b1=(p1-late)**2;b2=(p2-late)**2
ll1=-(late*np.log(np.clip(p1,1e-14,1-1e-14))+(1-late)*np.log(np.clip(1-p1,1e-14,1-1e-14)))
ll2=-(late*np.log(np.clip(p2,1e-14,1-1e-14))+(1-late)*np.log(np.clip(1-p2,1e-14,1-1e-14)))
N=np.bincount(group,minlength=G)
diff=np.stack([np.bincount(group,weights=arr,minlength=G) for arr in (acc2-acc1,b1-b2,ll1-ll2)])
rng=np.random.default_rng(20261218)
B=2000
boot=np.empty((B,3))
for i in range(B):
    draw=rng.integers(0,G,size=G)
    boot[i]=diff[:,draw].sum(axis=1)/N[draw].sum()
point=diff.sum(axis=1)/N.sum()
lo=np.quantile(boot,.025,axis=0);hi=np.quantile(boot,.975,axis=0)
labels=['Accuracy: kernel minus UP-FBI','Brier: UP-FBI minus kernel','Log-loss: UP-FBI minus kernel']
res=pd.DataFrame(dict(metric=labels,observed_difference=point,ci95_lower=lo,ci95_upper=hi,n_clusters=G,bootstrap_samples=B))
res.to_csv(OUT/'M3_standardized_cell_centroid_bootstrap.csv',index=False)
print(res.to_string(index=False,float_format=lambda z:f'{z:.6f}'))
print('Prediction discordance kernel-only-correct, fuzzy-only-correct:',int(((acc2==1)&(acc1==0)).sum()),int(((acc2==0)&(acc1==1)).sum()))
