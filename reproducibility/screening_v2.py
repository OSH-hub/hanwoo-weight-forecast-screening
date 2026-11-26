"""Prespecified endpoint sensitivities; no animal-level outputs are written."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd

GRID=np.linspace(.70,1.05,71)
def scores(y,p):
    tp=int(np.sum(y&p));fp=int(np.sum(~y&p));fn=int(np.sum(y&~p));tn=int(np.sum(~y&~p));den=2*tp+fp+fn
    return dict(n=len(y),positive_n=int(y.sum()),flagged_n=int(p.sum()),TP=tp,FP=fp,FN=fn,TN=tn,precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.,F1=2*tp/den if den else 0.,specificity=tn/(tn+fp) if tn+fp else 0.)

def choose(y,x):
    p=x[None,:]<GRID[:,None];tp=(p&y).sum(1);fp=(p&~y).sum(1);fn=(~p&y).sum(1);den=2*tp+fp+fn
    f=np.divide(2*tp,den,out=np.zeros(len(GRID)),where=den!=0);i=int(np.argmax(f));return float(GRID[i]),float(f[i])

def main(a):
    base=a.root/'system/research/growth_lstm/data';ds=[pd.read_csv(base/f'dedup/{s}/{s}_dataset.csv') for s in ['train','validation','test']];tr,va,te=ds
    assert [len(x) for x in ds]==[427,92,92]
    assert all(not set(ds[i].BRCD_INFO)&set(ds[j].BRCD_INFO) for i,j in [(0,1),(0,2),(1,2)])
    sex=[x.SEX_NM.map({'F':0,'M':1,'N':2}).to_numpy() for x in ds];ys=[x.MM12_WT.to_numpy(float) for x in ds];groups=[[np.flatnonzero(s==k) for k in range(3)] for s in sex]
    obs=[np.column_stack([x.MM6_WT,x.MM9_WT]) for x in ds];age=(pd.to_datetime(te.MM12_MSMT_YMD.astype(str),format='%Y%m%d')-pd.to_datetime(te.BRTH_YMD.astype(str),format='%Y%m%d')).dt.days.to_numpy()
    point=[];original_age=[];full_boot=[];primary=[]
    means=np.array([obs[0][g].mean(0) for g in groups[0]])
    for window,wi in [('6mo',0),('9mo',1)]:
        for q in [.1,.2,.3]:
            thresh=np.array([np.quantile(ys[0][g],q) for g in groups[0]]);yv=ys[1]<=thresh[sex[1]];yt=ys[2]<=thresh[sex[2]]
            theta,vf=choose(yv,obs[1][:,wi]/means[sex[1],wi]);pred=obs[2][:,wi]/means[sex[2],wi]<theta
            point.append(dict(window=window,quantile=q,theta=theta,validation_F1=vf,**scores(yt,pred),all_positive_F1=scores(yt,np.ones(len(yt),bool))['F1'],**{f'threshold_{s}':float(thresh[j]) for j,s in enumerate(['F','M','N'])}))
        threshv=np.array([np.quantile(ys[1][g],.2) for g in groups[1]]);thresht=np.array([np.quantile(ys[2][g],.2) for g in groups[2]])
        yv=ys[1]<=threshv[sex[1]];yt=ys[2]<=thresht[sex[2]];theta,vf=choose(yv,obs[1][:,wi]/means[sex[1],wi]);pred=obs[2][:,wi]/means[sex[2],wi]<theta
        s=scores(yt,pred);primary.append(dict(window=window,theta=theta,**s))
        expected={'6mo':(13,16,7,56),'9mo':(12,1,8,71)}[window];assert tuple(s[k] for k in ['TP','FP','FN','TN'])==expected
        for label,mask in [('under335',age<335),('335to395',(age>=335)&(age<=395)),('over395',age>395)]:original_age.append(dict(window=window,age_group=label,theta_frozen=theta,**scores(yt[mask],pred[mask])))
    rng=np.random.default_rng(42);boot={0:[],1:[]};no_pos={0:0,1:0}
    for b in range(2000):
        ix=[np.concatenate([rng.choice(g,len(g),replace=True) for g in gg]) for gg in groups]
        ss=[sex[k][ix[k]] for k in range(3)];yy=[ys[k][ix[k]] for k in range(3)];xx=[obs[k][ix[k]] for k in range(3)]
        thresh=np.array([np.quantile(yy[0][ss[0]==j],.2) for j in range(3)]);mm=np.array([xx[0][ss[0]==j].mean(0) for j in range(3)])
        yv=yy[1]<=thresh[ss[1]];yt=yy[2]<=thresh[ss[2]]
        for wi in [0,1]:
            theta,_=choose(yv,xx[1][:,wi]/mm[ss[1],wi]);pred=xx[2][:,wi]/mm[ss[2],wi]<theta;s=scores(yt,pred);s['theta']=theta;boot[wi].append(s);no_pos[wi]+=int(not yt.any())
    for wi,window in [(0,'6mo'),(1,'9mo')]:
        v=pd.DataFrame(boot[wi]);r={'window':window,'quantile':.2,'replicates':2000,'no_test_positive_replicates':no_pos[wi]}
        for m in ['precision','recall','F1','specificity','positive_n','theta']:r[m+'_lo'],r[m+'_hi']=map(float,v[m].quantile([.025,.975]))
        full_boot.append(r)
    raw=pd.read_csv(base/'TB_BEEF_WT_INFO-2025.csv').drop_duplicates('BRCD_INFO',keep='first');calendar=[]
    birth=pd.to_datetime(raw.BRTH_YMD.astype(str),format='%Y%m%d')
    for col in ['IYU_MSMT_YMD','MM6_MSMT_YMD','MM9_MSMT_YMD','MM12_MSMT_YMD']:
        days=(pd.to_datetime(raw[col].astype(str),format='%Y%m%d')-birth).dt.days
        calendar.append(dict(checkpoint=col,n=len(days),min_days=int(days.min()),q25_days=float(days.quantile(.25)),median_days=float(days.median()),q75_days=float(days.quantile(.75)),max_days=int(days.max())))
    result=dict(protocol='Frozen before results; trainanchored quantile sensitivity and independently sex-stratified train/validation/test bootstrap, refit references and validation threshold within each replicate.',primary_preserved=primary,quantile_sensitivity=point,full_pipeline_bootstrap=full_boot,original_endpoint_age_subsets=original_age,checkpoint_ages=calendar,input_sha256=hashlib.sha256((base/'TB_BEEF_WT_INFO-2025.csv').read_bytes()).hexdigest(),identifiers_exported=False)
    a.out.mkdir(parents=True,exist_ok=True);f=a.out/'screening_v2.json'
    if f.exists():raise RuntimeError('Refuse to overwrite results')
    f.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    for name,rows in [('screening_quantile',point),('screening_full_bootstrap',full_boot),('screening_target_age',original_age),('checkpoint_ages',calendar)]:pd.DataFrame(rows).to_csv(a.out/(name+'.csv'),index=False)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
