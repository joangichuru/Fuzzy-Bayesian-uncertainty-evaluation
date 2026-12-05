"""Grouped, train-only BIC hill-climbing comparison for a discrete 4-node BN.

Reconstruction rather than a pgmpy reproduction. Learns a general discrete DAG
on (temperature, humidity, visibility, disease) per training fold; BIC score;
symmetric BDeu ESS=5 CPTs; exact joint enumeration at prediction time.
"""
from pathlib import Path
import argparse, itertools, json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss, brier_score_loss
from compare_structures import fit_thresholds, discretize, direct_predict, naive_predict
from compare_tan import tan_predict
from sklearn import __version__ as sklearn_version

STATES=(3,3,3,2)
NAMES=('Temperature','Humidity','Visibility','Disease')

def is_dag(edges):
    edges=set(edges)
    reachable={u:set() for u in range(4)}
    for u,v in edges: reachable[u].add(v)
    for k in range(4):
        for i in range(4):
            if k in reachable[i]: reachable[i].update(reachable[k])
    return all(i not in reachable[i] for i in range(4))

def local_score(data, node, parents):
    parents=tuple(sorted(parents)); n=len(data)
    r=STATES[node]; q=int(np.prod([STATES[p] for p in parents]))
    tab=np.zeros((q,r),dtype=np.int64)
    if parents:
        idx=np.ravel_multi_index(tuple(data[:,p] for p in parents), tuple(STATES[p] for p in parents))
    else: idx=np.zeros(n,dtype=int)
    np.add.at(tab,(idx,data[:,node]),1)
    totals=tab.sum(axis=1,keepdims=True)
    nz=tab>0
    ll=(tab[nz]*np.log(tab[nz]/np.broadcast_to(totals,tab.shape)[nz])).sum()
    return float(ll - 0.5*q*(r-1)*np.log(n))

def hill_climb_bic(data):
    cache={}
    def score(node, parents):
        key=(node,tuple(sorted(parents)))
        if key not in cache: cache[key]=local_score(data,*key)
        return cache[key]
    edges=set()
    while True:
        best_delta=1e-9; best=None
        for u in range(4):
            for v in range(4):
                if u==v: continue
                cur_par={a for a,b in edges if b==v}
                if (u,v) not in edges and (v,u) not in edges:
                    cand=edges|{(u,v)}
                    if is_dag(cand):
                        delta=score(v,cur_par|{u})-score(v,cur_par)
                        if delta>best_delta:best_delta=delta;best=('add',u,v)
                if (u,v) in edges:
                    delta=score(v,cur_par-{u})-score(v,cur_par)
                    if delta>best_delta:best_delta=delta;best=('remove',u,v)
                    cand=(edges-{(u,v)})|{(v,u)}
                    if is_dag(cand):
                        cur_u={a for a,b in edges if b==u}
                        delta=(score(v,cur_par-{u})-score(v,cur_par)
                               +score(u,cur_u|{v})-score(u,cur_u))
                        if delta>best_delta:best_delta=delta;best=('reverse',u,v)
        if best is None:break
        operation,u,v=best
        if operation=='add':edges.add((u,v))
        if operation=='remove':edges.remove((u,v))
        if operation=='reverse':edges.remove((u,v));edges.add((v,u))
    return tuple(sorted(edges)),sum(score(i,{a for a,b in edges if b==i}) for i in range(4))

def fit_cpts(data,edges,ess=5):
    cpts=[]
    for j in range(4):
        parents=tuple(sorted(u for u,v in edges if v==j))
        shape=tuple(STATES[p] for p in parents)+(STATES[j],)
        counts=np.zeros(shape,dtype=int)
        np.add.at(counts,tuple(data[:,p] for p in parents)+(data[:,j],),1)
        q=int(np.prod(shape[:-1])); r=shape[-1]
        alpha=ess/(q*r)
        cpts.append((parents,(counts+alpha)/(counts.sum(axis=-1,keepdims=True)+r*alpha)))
    return cpts

def general_predict(train_x,y,test_x,ess=5):
    train=np.column_stack([train_x,y]).astype(int)
    edges,score=hill_climb_bic(train)
    cpts=fit_cpts(train,edges,ess)
    joint=np.zeros(STATES,dtype=float)
    for t,h,v,d in itertools.product(*(range(n) for n in STATES)):
        state=(t,h,v,d);p=1.
        for i,(parents,cpt) in enumerate(cpts):p*=cpt[tuple(state[k] for k in parents)+(state[i],)]
        joint[state]=p
    den=joint.sum(axis=-1)
    cond=np.divide(joint[:,:,:,1],den,out=np.zeros_like(den),where=den>0)
    p1=cond[test_x[:,0],test_x[:,1],test_x[:,2]]
    # deterministic tie handling; same as direct baseline
    majority=np.bincount(y,minlength=2).argmax()
    pred=np.where(p1>.5,1,np.where(p1<.5,0,majority)).astype(int)
    return pred,p1,edges,score

def evaluate(dataset,splits):
    df=pd.read_excel(dataset);x=df[list(NAMES[:3])]; y=df['Disease in number'].astype(int).to_numpy()
    sp=pd.read_csv(splits);assignment=sp['Fold'].to_numpy()
    if len(sp)!=len(df) or not np.array_equal(sp['Row_Index'].to_numpy(),np.arange(len(df))):raise ValueError('Split row order mismatch')
    keys=pd.DataFrame({'key':list(map(tuple,x.to_numpy())),'fold':assignment})
    if (keys.groupby('key')['fold'].nunique()>1).any():raise ValueError('Group leakage')
    scores=[];pred_rows=[];edge_rows=[]
    for fold in sorted(np.unique(assignment)):
        tr=assignment!=fold;te=~tr
        bounds=fit_thresholds(x.iloc[tr]);xt=discretize(x.iloc[tr],bounds);xv=discretize(x.iloc[te],bounds)
        direct=direct_predict(xt,y[tr],xv,ess=5)
        naive=naive_predict(xt,y[tr],xv,ess=5)
        tp,tprob,tedges,_=tan_predict(xt,y[tr],xv,ess=5)
        gp,gprob,gedges,bic=general_predict(xt,y[tr],xv,ess=5)
        edge_rows.append({'fold':int(fold),'general_edges':json.dumps([(NAMES[a],NAMES[b]) for a,b in gedges]),'general_training_bic':bic,'tan_weather_edges':json.dumps([(NAMES[a],NAMES[b]) for a,b in tedges])})
        for model,(pred,p1) in [('Direct configuration',direct),('Naive Bayes',naive),('Tree-augmented naive Bayes',(tp,tprob)),('General learned BN',(gp,gprob))]:
            true=y[te]
            scores.append({'model':model,'fold':int(fold),'n':int(te.sum()),'accuracy':accuracy_score(true,pred),'macro_f1':f1_score(true,pred,average='macro'),'auc_early':roc_auc_score(true,p1),'log_loss':log_loss(true,p1,labels=[0,1]),'brier':brier_score_loss(true,p1)})
            for ix,yy,yp,prob in zip(np.where(te)[0],true,pred,p1):
                pred_rows.append({'row_index':int(ix),'fold':int(fold),'model':model,'y_true':int(yy),'y_pred':int(yp),'p_early':float(prob)})
    return pd.DataFrame(scores),pd.DataFrame(pred_rows),pd.DataFrame(edge_rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--dataset',required=True);ap.add_argument('--splits',required=True);ap.add_argument('--out',default='results'); a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    scores,pred,edges=evaluate(a.dataset,a.splits)
    summary=scores.groupby('model',sort=False)[['accuracy','macro_f1','auc_early','log_loss','brier']].agg(['mean','std'])
    scores.to_csv(out/'fold_metrics.csv',index=False);pred.to_csv(out/'oof_predictions.csv',index=False);edges.to_csv(out/'learned_edges.csv',index=False);summary.to_csv(out/'summary.csv')
    (out/'metadata.json').write_text(json.dumps({'dataset':Path(a.dataset).name,'split_file':Path(a.splits).name,'sklearn':sklearn_version,'discretization':'training-fold tertiles','estimators':'general BN: BIC greedy hill climb, max 3 parents, BDeu ESS 5; other structures BDeu ESS 5','historical_comparability':'Reconstruction, NOT historical pgmpy MLE quartile experiment','target':'Disease in number; 0 Late Blight, 1 Early Blight'},indent=2))
    print(summary.to_string(float_format=lambda a:f'{a:.6f}'))
    print(edges.to_string(index=False))
if __name__=='__main__':main()
