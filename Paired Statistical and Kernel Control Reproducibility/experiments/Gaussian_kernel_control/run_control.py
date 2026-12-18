"""Reviewer 4 M3: literal standardized-cell-centroid Gaussian kernel control.

Uses the corrected, fixed stratified grouped 5 folds. Within each outer training
fold, (i) standardize numerical features, (ii) discretize using training tertile
thresholds to form 27 cells, (iii) calculate each *joint* cell centroid from
its observed training rows, (iv) apply a training-only single isotropic Gaussian
bandwidth to distances to these centroids. The CPT, BDeu ESS5 smoothing, and
UP-FBI fuzzy implementation are kept unchanged. No test-fold tuning.
"""
import numpy as np, pandas as pd
from itertools import product
from pathlib import Path
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,log_loss,brier_score_loss
from artifact_tool import Blob,SpreadsheetFile
R=Path(__file__).resolve().parents[2]
DATA=R / "data"
OUT=Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True,exist_ok=True)
s=SpreadsheetFile.import_xlsx(Blob.load(str(DATA/'Disease with Weather.xlsx'))).worksheets.items[0]
v=s.get_range('A1:H4021').values
assert v[0][0]=='Temperature' and v[0][1]=='Humidity' and v[0][4]=='Visibility' and v[0][7]=='Disease in number'
X=np.asarray([[float(a[i]) for i in (0,1,4)] for a in v[1:]],float)
y=np.asarray([int(a[7]) for a in v[1:]],int)
f=pd.read_csv(DATA/'grouped_folds.csv').Fold.to_numpy(int)
assert X.shape==(4020,3) and len(f)==4020 and set(f)==set(range(1,6))
_,g=np.unique(X,axis=0,return_inverse=True)
assert all(np.unique(f[g==i]).size==1 for i in range(g.max()+1))
configs=np.array(list(product(range(3),repeat=3)),int)
alpha=5/(2*27)

def states_fit(train):
    cut=np.quantile(train,[1/3,2/3],axis=0)
    st=(train>cut[0]).astype(int)+(train>cut[1]).astype(int)
    mu=np.zeros((3,3));sd=np.zeros((3,3))
    for j in range(3):
        for k in range(3):
            x=train[st[:,j]==k,j]
            assert len(x)>0
            mu[j,k]=x.mean();sd[j,k]=max(x.std(ddof=0),1e-6)
    return st,mu,sd

def fuzzy_weights(test,mu,sd):
    z=(test[:,:,None]-mu[None,:,:])/sd[None,:,:]
    m=np.exp(-.5*z*z)
    return m[:,0,configs[:,0]]*m[:,1,configs[:,1]]*m[:,2,configs[:,2]]

def metrics(y_test,p):
    late=(y_test==0).astype(int)
    q=np.clip(p[:,0],1e-14,1-1e-14)
    return dict(accuracy=accuracy_score(y_test,p.argmax(axis=1)),
                macro_f1=f1_score(y_test,p.argmax(axis=1),average='macro'),
                auc=roc_auc_score(late,q),
                log_loss=log_loss(late,q,labels=[0,1]),
                brier=brier_score_loss(late,q))

rows=[];pred=[];centroid_rows=[]
for fold in range(1,6):
    tr=np.flatnonzero(f!=fold);te=np.flatnonzero(f==fold)
    xt=X[tr];xv=X[te]
    st,mu,sd=states_fit(xt)
    idx=st[:,0]*9+st[:,1]*3+st[:,2]
    counts=np.zeros((27,2),float);np.add.at(counts,(idx,y[tr]),1)
    cpt=(counts+alpha)/(counts.sum(axis=1,keepdims=True)+2*alpha)
    wf=fuzzy_weights(xv,mu,sd)
    # Standardize *using outer train only* and compute empirical joint cell centroids.
    mean=xt.mean(axis=0);scale=np.maximum(xt.std(axis=0,ddof=0),1e-10)
    zt=(xt-mean)/scale;zv=(xv-mean)/scale
    centroids=np.zeros((27,3));present=np.zeros(27,bool)
    for c in range(27):
        sample=zt[idx==c]
        if len(sample):
            centroids[c]=sample.mean(axis=0);present[c]=True
        else:
            # Fallback only if cell vacant: training-only marginal mean centre.
            centroids[c]=(mu[np.arange(3),configs[c]]-mean)/scale
        centroid_rows.append(dict(fold=fold,cell=c,temperature_state=int(configs[c,0]),
                                  humidity_state=int(configs[c,1]),visibility_state=int(configs[c,2]),
                                  n_train_cell=int(len(sample)),empirical_centroid=bool(len(sample)),
                                  centroid_z_temp=centroids[c,0],centroid_z_hum=centroids[c,1],centroid_z_vis=centroids[c,2]))
    # One global bandwidth (distance units: standardized feature space),
    # estimated solely using TRAIN rows' distances to their own joint cell centroid.
    d2=np.sum((zt-centroids[idx])**2,axis=1)
    # RMS residual distance per dimension, meaning Gaussian kernel expected 
    # per-coordinate h estimated from training pooled within-cell variability.
    bandwidth=max(np.sqrt(d2.mean()/3),1e-6)
    test_d2=np.sum((zv[:,None,:]-centroids[None,:,:])**2,axis=2)
    wk=np.exp(-0.5*test_d2/(bandwidth**2))
    # Avoid underflow: stable softmax of negative distance squared.
    lw=-0.5*test_d2/(bandwidth**2)
    lw-=lw.max(axis=1,keepdims=True)
    wk=np.exp(lw)
    for method,w in [('UP-FBI (fuzzy memberships)',wf),('Standardized-cell centroid Gaussian kernel',wk)]:
        q=w/w.sum(axis=1,keepdims=True)
        p=q@cpt
        m=metrics(y[te],p)
        entropy=-np.sum(q*np.log(np.maximum(q,1e-300)),axis=1)
        rows.append(dict(fold=fold,method=method,n_test=len(te),**m,
                         effective_configurations=np.mean(np.exp(entropy)),
                         kernel_bandwidth_z=bandwidth,n_empty_cells=int((~present).sum())))
        pred.extend(dict(Row_Index=int(i),Fold=fold,Actual=int(y[i]),method=method,
                         p_late=float(prob[0]),pred=int(prob.argmax())) for i,prob in zip(te,p))
res=pd.DataFrame(rows);oof=pd.DataFrame(pred)
res.to_csv(OUT/'M3_standardized_cell_centroid_fold_results.csv',index=False)
oof.to_csv(OUT/'M3_standardized_cell_centroid_oof_predictions.csv',index=False)
pd.DataFrame(centroid_rows).to_csv(OUT/'M3_standardized_cell_centroids.csv',index=False)
print('Training-fold cell coverage and bandwidth:')
print(res.drop_duplicates('fold')[['fold','kernel_bandwidth_z','n_empty_cells']].to_string(index=False))
print('\nFIVE-FOLD MEANS +/- SD')
print(res.groupby('method')[['accuracy','macro_f1','auc','log_loss','brier','effective_configurations']].agg(['mean','std']).to_string(float_format=lambda z:f'{z:.6f}'))
print('\nFOLD RESULTS')
print(res[['fold','method','accuracy','auc','log_loss','brier']].to_string(index=False,float_format=lambda z:f'{z:.6f}'))
