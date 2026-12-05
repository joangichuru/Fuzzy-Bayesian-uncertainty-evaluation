"""Grouped evaluation of direct configuration, Naive Bayes, and TAN.

A standalone extension of Stage 2. This is NOT a re-execution of the historical
pgmpy MLE/quartile experiment. All model fitting is training-fold only.
"""
import argparse
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss, brier_score_loss
from sklearn import __version__ as sklearn_version
from sklearn.model_selection import StratifiedGroupKFold
import json
import sys
sys.path.insert(0,str(Path(__file__).parent))
from compare_structures import fit_thresholds,discretize,direct_predict,naive_predict

# All three features have three discrete states. Class states: 0 Late, 1 Early.
def cmi_weights(x,y):
    """Empirical conditional mutual information I(Xa; Xb | D), in nats."""
    out={}
    for a,b in itertools.combinations(range(3),2):
        m=0.0
        for d in (0,1):
            z=x[y==d]; p_d=len(z)/len(x)
            if not len(z): continue
            counts=np.zeros((3,3),dtype=float)
            np.add.at(counts,(z[:,a],z[:,b]),1)
            joint=counts/len(z);pa=joint.sum(axis=1);pb=joint.sum(axis=0)
            for i,j in itertools.product(range(3),repeat=2):
                if joint[i,j]>0:
                    m+=p_d*joint[i,j]*np.log(joint[i,j]/(pa[i]*pb[j]))
        out[(a,b)]=m
    return out

def tan_tree(x,y):
    """Find maximum spanning tree, orient away from Temperature (index 0)."""
    weights=cmi_weights(x,y)
    chosen=[]; seen={0}
    while len(seen)<3:
        candidates=[]
        for i in sorted(seen):
            for j in range(3):
                if j in seen: continue
                edge=tuple(sorted((i,j)))
                candidates.append((-weights[edge],i,j))
        _,i,j=min(candidates)
        chosen.append((i,j));seen.add(j)
    return chosen,weights

def tan_predict(train_x,y,test_x,ess=5):
    """TAN with symmetric BDeu pseudocount ESS/(r*q) for each CPT."""
    edges,weights=tan_tree(train_x,y)
    parents={child:parent for parent,child in edges}
    prior_counts=np.bincount(y,minlength=2)
    prior=(prior_counts+ess/2)/(len(y)+ess)
    factors={}
    for j in range(3):
        if j not in parents:
            ct=np.zeros((2,3),dtype=int)
            np.add.at(ct,(y,train_x[:,j]),1)
            alpha=ess/(2*3)
            factors[j]=(ct+alpha)/(ct.sum(axis=-1,keepdims=True)+3*alpha)
        else:
            k=parents[j];ct=np.zeros((2,3,3),dtype=int)
            np.add.at(ct,(y,train_x[:,k],train_x[:,j]),1)
            alpha=ess/(2*3*3)
            factors[j]=(ct+alpha)/(ct.sum(axis=-1,keepdims=True)+3*alpha)
    lp=np.broadcast_to(np.log(prior), (len(test_x),2)).copy()
    for j in range(3):
        if j not in parents:
            lp+=np.log(factors[j][:,test_x[:,j]].T)
        else:
            lp+=np.log(factors[j][:,test_x[:,parents[j]],test_x[:,j]].T)
    lp-=lp.max(axis=1,keepdims=True)
    p=np.exp(lp);p/=p.sum(axis=1,keepdims=True)
    return p.argmax(axis=1),p[:,1],edges,weights

def evaluate(dataset,splits):
    data=pd.read_excel(dataset);x=data[['Temperature','Humidity','Visibility']];y=data['Disease in number'].astype(int).to_numpy()
    sp=pd.read_csv(splits);folds=sp['Fold'].to_numpy()
    if len(sp)!=len(data) or not np.array_equal(sp['Row_Index'].to_numpy(),np.arange(len(data))):raise ValueError('Fold row indices do not match data')
    keys=pd.DataFrame({'key':list(map(tuple,x.to_numpy())),'fold':folds})
    if (keys.groupby('key').fold.nunique()>1).any():raise ValueError('Group leakage')
    scores=[]; details=[]; structures=[]
    for fold in sorted(set(folds)):
        train=folds!=fold;test=~train
        th=fit_thresholds(x.iloc[train]); xt=discretize(x.iloc[train],th); xv=discretize(x.iloc[test],th)
        outputs={}
        outputs['Direct configuration']=direct_predict(xt,y[train],xv,ess=5)
        outputs['Naive Bayes']=naive_predict(xt,y[train],xv,ess=5)
        pred,p,edges,w=tan_predict(xt,y[train],xv,ess=5)
        outputs['Tree-augmented naive Bayes']=(pred,p)
        structures.append({'fold':int(fold),'weather_tree_edges':str(edges),'conditional_mutual_information':str(w)})
        for name,(pred,p) in outputs.items():
            yt=y[test]
            scores.append({'model':name,'fold':int(fold),'n':int(test.sum()),'accuracy':accuracy_score(yt,pred),'macro_f1':f1_score(yt,pred,average='macro'),'auc_early':roc_auc_score(yt,p),'log_loss':log_loss(yt,p,labels=[0,1]),'brier':brier_score_loss(yt,p)})
            for ix,yy,pp,prob in zip(np.where(test)[0],yt,pred,p):details.append({'row_index':int(ix),'fold':int(fold),'model':name,'y_true':int(yy),'y_pred':int(pp),'p_early':float(prob)})
    return pd.DataFrame(scores),pd.DataFrame(details),pd.DataFrame(structures)

def main():
    pa=argparse.ArgumentParser();pa.add_argument('--dataset',required=True);pa.add_argument('--splits',required=True);pa.add_argument('--out',default='results');args=pa.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    folds,oof,trees=evaluate(args.dataset,args.splits)
    means=folds.groupby('model',sort=False)[['accuracy','macro_f1','auc_early','log_loss','brier']].agg(['mean','std'])
    folds.to_csv(out/'fold_metrics.csv',index=False);oof.to_csv(out/'oof_predictions.csv',index=False);trees.to_csv(out/'tree_edges.csv',index=False);means.to_csv(out/'summary.csv')
    (out/'metadata.json').write_text(json.dumps({'sklearn':sklearn_version,'split_filename':Path(args.splits).name,'dataset_filename':Path(args.dataset).name,'model_note':'Reconstructed TAN conditional-MI tree, BDeu ESS 5; tertile split thresholds, class 1 Early Blight; not historical pgmpy MLE'},indent=2))
    print(means.to_string(float_format=lambda a:f'{a:.6f}'))
    print(trees.to_string(index=False))
if __name__=='__main__':main()
