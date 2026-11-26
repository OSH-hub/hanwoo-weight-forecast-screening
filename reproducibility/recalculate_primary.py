"""Recalculate P3 baselines and screening without neural-network dependencies.

Reads confidential source records locally; writes aggregate outputs only.
No animal identifiers or individual measurements are exported.
Usage: python recalculate_primary.py --hanwoo-root PATH_TO_HANWOO_SCI --out EMPTY_SCRATCH_PATH
This v2-safe adaptation never writes the final manuscript or submission directories.
"""
from pathlib import Path
import argparse, hashlib, json, platform
import numpy as np
import pandas as pd
import scipy, sklearn
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

P = argparse.ArgumentParser()
P.add_argument('--hanwoo-root', type=Path, required=True)
P.add_argument('--out', type=Path, required=True, help='A new empty scratch directory, never the submission root')
A = P.parse_args()
ROOT=A.hanwoo_root.resolve(); OUT=A.out.resolve()
if OUT.exists() and any(OUT.iterdir()): raise RuntimeError('Refuse to overwrite nonempty output directory')
DATA=ROOT/'system/research/growth_lstm/data'
OLD=ROOT/'system/research/p3_forecasting'
for name in ['tables','figures','reproducibility/results']:
    (OUT/name).mkdir(parents=True,exist_ok=True)

def dump(name,obj):
    (OUT/'reproducibility/results'/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def metrics(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    return dict(MAPE=float(100*np.mean(np.abs(y-p)/y)),RMSE=float(np.sqrt(np.mean((y-p)**2))),MAE=float(np.mean(np.abs(y-p))),R2=float(1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)))

raw=pd.read_csv(DATA/'TB_BEEF_WT_INFO-2025.csv')
df=raw.drop_duplicates('BRCD_INFO',keep='first').reset_index(drop=True)
splits={s:pd.read_csv(DATA/f'dedup/{s}/{s}_dataset.csv') for s in ['train','validation','test']}
assert len(df)==611 and [len(splits[s]) for s in splits]==[427,92,92]
assert all(len(set(splits[a].BRCD_INFO)&set(splits[b].BRCD_INFO))==0 for a,b in [('train','validation'),('train','test'),('validation','test')])
assert set(df.BRCD_INFO)==set(pd.concat(splits.values()).BRCD_INFO)
numeric=['DELV_WT','IYU_WT','MM6_WT','MM9_WT','IYU_DILY_INCR_WGH','MM6_DILY_INCR_WGH','MM9_DILY_INCR_WGH']
def xmat(d):
    month=pd.to_datetime(d.BRTH_YMD,format='%Y%m%d').dt.month.to_numpy()
    # Fixed F/M/N vocabulary; reference F. No outcome is used to encode sex.
    return np.column_stack([d[numeric].to_numpy(float),month,(d.SEX_NM=='M').astype(int),(d.SEX_NM=='N').astype(int)])

def daygap(d,a,b):
    return (pd.to_datetime(d[b],format='%Y%m%d')-pd.to_datetime(d[a],format='%Y%m%d')).dt.days.to_numpy(float)

def fit_baselines(tr,va,te):
    Xtr,Xva,Xte=xmat(tr),xmat(va),xmat(te); ytr=tr.MM12_WT.to_numpy(float)
    result={}; selected={}
    sexmeans=tr.groupby('SEX_NM').MM12_WT.mean()
    result['Sex_mean']=te.SEX_NM.map(sexmeans).to_numpy()
    result['OLS']=make_pipeline(StandardScaler(),LinearRegression()).fit(Xtr,ytr).predict(Xte)
    best=None
    for alpha in np.logspace(-4,4,9):
        model=make_pipeline(StandardScaler(),Ridge(alpha=float(alpha))).fit(Xtr,ytr)
        loss=metrics(va.MM12_WT,model.predict(Xva))['MAPE']
        if best is None or loss<best[0]: best=(loss,float(alpha),model)
    result['Ridge']=best[2].predict(Xte);selected['ridge_alpha']=best[1]
    # Target measurement dates from the test animals are never used as predictors.
    delay=pd.Series(daygap(tr,'MM9_MSMT_YMD','MM12_MSMT_YMD')).groupby(tr.SEX_NM.reset_index(drop=True)).median()
    gain=(te.MM9_WT.to_numpy()-te.MM6_WT.to_numpy())/daygap(te,'MM6_MSMT_YMD','MM9_MSMT_YMD')
    result['Recent_gain']=te.MM9_WT.to_numpy()+gain*te.SEX_NM.map(delay).to_numpy()
    return {m:metrics(te.MM12_WT,p) for m,p in result.items()},selected

cv_rows=[];audit=[]
for fold,(outer,test) in enumerate(KFold(10,shuffle=True,random_state=42).split(df),1):
    inner,valid=train_test_split(outer,test_size=.2,random_state=42+7*(fold-1),stratify=df.iloc[outer].SEX_NM)
    tr,va,te=[df.iloc[ix].reset_index(drop=True) for ix in [inner,valid,test]]
    scores,selected=fit_baselines(tr,va,te)
    for model,score in scores.items():cv_rows.append(dict(fold=fold,model=model,**score,**(selected if model=='Ridge' else {})))
    oldvalid=outer[-max(4,int(.2*len(outer))):]
    audit.append(dict(fold=fold,n_test=len(test),n_inner_train=len(inner),n_inner_val=len(valid),old_val_neutered=int((df.iloc[oldvalid].SEX_NM=='N').sum()),**{f'new_val_{s}':int((va.SEX_NM==s).sum()) for s in ['F','M','N']}))
oldcv=json.loads((OLD/'kfold_dedup_results.json').read_text(encoding='utf-8'))
for model in ['LSTM','Transformer']:
    for f in range(10):cv_rows.append(dict(fold=f+1,model=model+'_archived',**{m:oldcv['cv_results'][m][model]['folds'][f] for m in ['MAPE','RMSE','MAE','R2']}))
neural_path=Path(__file__).resolve().parent/'results/archive_v1/neural/corrected_neural_cv.json'
if neural_path.exists():
    neural=json.loads(neural_path.read_text(encoding='utf-8'))
    raw_hash=hashlib.sha256((DATA/'TB_BEEF_WT_INFO-2025.csv').read_bytes()).hexdigest()
    for fold in neural['folds']:
        assert fold['input_sha256']==raw_hash
        assert fold['n_train']==audit[fold['fold']-1]['n_inner_train']
        for model in ['LSTM','Transformer']:
            cv_rows.append(dict(fold=fold['fold'],model=model+'_corrected',**{m:fold['models'][model][m] for m in ['MAPE','RMSE','MAE','R2']}))
cv=pd.DataFrame(cv_rows);cv.to_csv(OUT/'tables/forecasting_by_fold.csv',index=False)
summary=[]
for model,rows in cv.groupby('model',sort=False):
    summary.append(dict(model=model,**{f'{m}_{stat}':float(getattr(rows[m],stat)(ddof=1) if stat=='std' else rows[m].mean()) for m in ['MAPE','RMSE','MAE','R2'] for stat in ['mean','std']}))
pd.DataFrame([r for r in summary if not r['model'].endswith('_archived')]).to_csv(OUT/'tables/table2_forecasting_cv.csv',index=False)
fixed,sel=fit_baselines(splits['train'],splits['validation'],splits['test'])
oldfixed=json.loads((OLD/'dedup_results.json').read_text(encoding='utf-8'))
for m in ['LSTM','Transformer']:fixed[m+'_archived']=oldfixed[m+'_new']
pd.DataFrame([dict(model=m,**v) for m,v in fixed.items()]).to_csv(OUT/'tables/forecasting_fixed_split.csv',index=False)
pd.DataFrame(audit).to_csv(OUT/'tables/internal_validation_audit.csv',index=False)

def labels(d,reference):
    thresholds=reference.groupby('SEX_NM').MM12_WT.quantile(.2)
    return (d.MM12_WT<=d.SEX_NM.map(thresholds)).to_numpy(),thresholds

def det(y,p):
    tp=int(np.sum(y&p));fp=int(np.sum(~y&p));fn=int(np.sum(y&~p));tn=int(np.sum(~y&~p))
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,specificity=tn/(tn+fp) if tn+fp else 0.)

def bootstrap(y,p,interval,seed=42,n=10000):
    rng=np.random.default_rng(seed);pos=np.flatnonzero(y);neg=np.flatnonzero(~y)
    # Same positive/negative stratification and percentile convention as the archived analysis.
    vals=[]
    for b in range(n):
        ix=np.r_[rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]
        r=det(y[ix],p[ix]);tp=interval[ix][y[ix]&p[ix]]
        r['measurement_interval_days']=float(tp.mean()) if len(tp) else 0.
        vals.append(r)
    bt=pd.DataFrame(vals)
    result={}
    for col in ['precision','recall','F1','specificity','measurement_interval_days']:
        result[col+'_lo']=float(bt[col].quantile(.025));result[col+'_hi']=float(bt[col].quantile(.975))
    return result

tr,va,te=[splits[s] for s in splits]
yte,_=labels(te,te); yva,_=labels(va,va)
screen=[];cal=[];sensitivity=[]
for window,obs,date in [('6mo','MM6_WT','MM6_MSMT_YMD'),('9mo','MM9_WT','MM9_MSMT_YMD')]:
    means=tr.groupby('SEX_NM')[obs].mean();medians=tr.groupby('SEX_NM')[obs].median()
    vscore=(va[obs]/va.SEX_NM.map(means)).to_numpy();tscore=(te[obs]/te.SEX_NM.map(means)).to_numpy()
    theta=max(np.linspace(.70,1.05,71),key=lambda t:det(yva,vscore<t)['F1'])
    vdev=va[obs]-va.SEX_NM.map(medians);tdev=te[obs]-te.SEX_NM.map(medians)
    cuts={}
    for sex in ['F','M','N']:
        z=vdev[(va.SEX_NM==sex)&yva].to_numpy()
        cuts[sex]=float(np.quantile(z,.2)) if len(z)>1 else (float(z[0]-1) if len(z)==1 else float(np.quantile(vdev[yva],.2)))
        cal.append(dict(window=window,sex=sex,n_validation_positive=len(z),train_mean=float(means[sex]),train_median=float(medians[sex]),empirical_cutoff=cuts[sex],reldev_theta=float(theta),validation_F1=det(yva,vscore<theta)['F1']))
    flags={'RelDev':tscore<theta,'Empirical_quantile':(tdev<te.SEX_NM.map(cuts)).to_numpy(),'All_positive':np.ones(len(te),bool)}
    interval=daygap(te,date,'MM12_MSMT_YMD')
    for rule,p in flags.items():
        point=det(yte,p);tp=interval[yte&p]
        screen.append(dict(window=window,rule=rule,n_test=len(te),n_positive=int(yte.sum()),**point,measurement_interval_days=float(tp.mean()),**bootstrap(yte,p,interval)))
    # Frozen original flags; only evaluation definition changes, matching archived sensitivity.
    for ref,refdf in [('test',te),('train',tr),('validation',va)]:
        yy,thr=labels(te,refdf);p=flags['RelDev'];tp=interval[yy&p]
        sensitivity.append(dict(window=window,definition_reference=ref,n_positive=int(yy.sum()),**det(yy,p),measurement_interval_days=float(tp.mean()) if len(tp) else None,**{f'threshold_{s}':float(thr[s]) for s in ['F','M','N']}))
    # Additional operational scenario: train-anchored labels for both tuning and testing.
    yvt,thr=labels(va,tr);ytt,_=labels(te,tr)
    theta2=max(np.linspace(.70,1.05,71),key=lambda t:det(yvt,vscore<t)['F1'])
    p=tscore<theta2;tp=interval[ytt&p]
    sensitivity.append(dict(window=window,definition_reference='train_recalibrated',n_positive=int(ytt.sum()),**det(ytt,p),measurement_interval_days=float(tp.mean()) if len(tp) else None,recalibrated_theta=float(theta2),**{f'threshold_{s}':float(thr[s]) for s in ['F','M','N']}))
pd.DataFrame(screen).to_csv(OUT/'tables/table3_screening.csv',index=False)
pd.DataFrame(cal).to_csv(OUT/'tables/screening_calibration.csv',index=False)
pd.DataFrame(sensitivity).to_csv(OUT/'tables/screening_outcome_definition_sensitivity.csv',index=False)

cohort=[]
for name,d in [('all',df),*splits.items()]:
    cohort.append(dict(split=name,n=len(d),**{f'n_{s}':int((d.SEX_NM==s).sum()) for s in ['F','M','N']},**{f'{c}_mean':float(d[c].mean()) for c in ['DELV_WT','IYU_WT','MM6_WT','MM9_WT','MM12_WT']},**{f'{c}_sd':float(d[c].std(ddof=1)) for c in ['DELV_WT','IYU_WT','MM6_WT','MM9_WT','MM12_WT']}))
pd.DataFrame(cohort).to_csv(OUT/'tables/table1_cohort.csv',index=False)

# Public independent trajectories: frozen, deterministic recent-growth extrapolation.
# This is NOT an external validation of the four-checkpoint neural models.
external=[]
for name,treat in [('weight_ku1','level'),('weight_ku2','treat')]:
    d=pd.read_csv(ROOT/f'data/external/P3_growth/derived/{name}.csv')
    ambiguous=d.groupby('animal')[treat].nunique();ambiguous=ambiguous[ambiguous>1].index
    clean=d[~d.animal.isin(ambiguous)].dropna(subset=['month','weight'])
    pred=[];target=[];ages=[]
    for _,g in clean.groupby('animal'):
        g=g.sort_values('month');prior=g[g.month<=10]
        future=g[(g.month>=11)&(g.month<=13)]
        if len(prior)<2 or len(future)==0:continue
        first,last=prior.iloc[-2],prior.iloc[-1]
        end=future.iloc[np.argmin(abs(future.month.to_numpy()-12))]
        if last.month<8 or last.month-first.month<=0:continue
        p=last.weight+(last.weight-first.weight)/(last.month-first.month)*(end.month-last.month)
        pred.append(p);target.append(end.weight);ages.append([first.month,last.month,end.month])
    external.append(dict(dataset=name,n_rows=len(d),unique_codes=int(d.animal.nunique()),ambiguous_codes_excluded=len(ambiguous),n_evaluable=len(pred),**metrics(target,pred),mean_input1_month=float(np.mean(np.asarray(ages)[:,0])),mean_input2_month=float(np.mean(np.asarray(ages)[:,1])),mean_target_month=float(np.mean(np.asarray(ages)[:,2])),scope='Independent deterministic extrapolation; not neural-model validation; no diagnoses'))
pd.DataFrame(external).to_csv(OUT/'tables/external_steers_extrapolation.csv',index=False)

# New figures generated only from aggregate data; no identifiers or individual records.
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(figsize=(7.5,4.2))
suffix='_corrected' if neural_path.exists() else '_archived'
order=['Sex_mean','Recent_gain','OLS','Ridge','LSTM'+suffix,'Transformer'+suffix]
ss=pd.DataFrame(summary).set_index('model').loc[order]
ax.barh(np.arange(len(order)),ss.MAPE_mean,xerr=ss.MAPE_std,color=['#969696','#969696','#2f6c9f','#2f6c9f','#bd8447','#bd8447'],capsize=3)
ax.set_yticks(range(len(order)),['Sex mean','Recent gain','Linear regression','Ridge','LSTM','Transformer']);ax.invert_yaxis();ax.set_xlabel('MAPE (%) across the same ten outer test folds')
ax.set_title('Forecasting recipes; error bars show fold SD')
fig.tight_layout();fig.savefig(OUT/'figures/figure1_forecasting.png',dpi=300);fig.savefig(OUT/'figures/figure1_forecasting.svg');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(8.5,3.8),sharey=True)
for ax,w in zip(axs,['6mo','9mo']):
    rows=pd.DataFrame(screen);rows=rows[rows.window==w].set_index('rule')
    for j,rule in enumerate(['RelDev','Empirical_quantile']):
        z=rows.loc[rule];means=np.array([z[m] for m in ['precision','recall','F1']]);low=np.array([z[m+'_lo'] for m in ['precision','recall','F1']]);high=np.array([z[m+'_hi'] for m in ['precision','recall','F1']])
        ax.bar(np.arange(3)+(j-.5)*.32,means,width=.30,yerr=[means-low,high-means],capsize=3,label=['Relative deviation','Empirical lower quantile'][j],color=['#2f6c9f','#bd8447'][j])
    ax.hlines(rows.loc['All_positive','F1'],1.58,2.42,ls='--',color='#555555',lw=1.2,label='All-positive F1' if w=='6mo' else None)
    ax.set_xticks(range(3),['Precision','Recall','F1']);ax.set_title(('a  ' if w=='6mo' else 'b  ')+w.replace('mo',' months'));ax.set_ylim(0,1.06)
axs[0].set_ylabel('Screening metric');fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,fontsize=8);fig.tight_layout(rect=[0,.10,1,1]);fig.savefig(OUT/'figures/figure2_screening.png',dpi=300);fig.savefig(OUT/'figures/figure2_screening.svg');plt.close(fig)

sources=[DATA/'TB_BEEF_WT_INFO-2025.csv',OLD/'kfold_dedup_results.json',OLD/'dedup_results.json',OLD/'proxy_a_dedup_results.json']+[DATA/f'dedup/{s}/{s}_dataset.csv' for s in splits]+[ROOT/f'data/external/P3_growth/derived/{n}.csv' for n in ['weight_ku1','weight_ku2']]
dump('input_manifest.json',[dict(path=str(p.relative_to(ROOT)).replace('\\','/'),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in sources])
dump('recalculation_summary.json',dict(cohort=cohort,forecasting_cv=summary,forecasting_fixed=fixed,fixed_ridge_alpha=sel['ridge_alpha'],screening=screen,calibration=cal,label_sensitivity=sensitivity,external_feasibility=external,cv_audit=audit,software=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__),neural_models_retrained=neural_path.exists()))
# Regression checks assert recovered original estimates, not newly chosen targets.
archive=json.loads((OLD/'proxy_a_dedup_results.json').read_text(encoding='utf-8'))
for r in screen:
    if r['rule']=='All_positive':continue
    oldkey={'RelDev':'RelDev','Empirical_quantile':'PI_fixed'}[r['rule']]
    z=archive['results_by_window'][r['window']]['point_metrics'][oldkey]
    for m in ['TP','FP','FN','TN']:assert r[m]==z[m],(r['window'],m,r[m],z[m])
assert all(row['old_val_neutered']==0 for row in audit)
assert all(row['new_val_N']>0 for row in audit)
assert abs([r['F1'] for r in screen if r['rule']=='All_positive'][0]-5/14)<1e-12
print(json.dumps({'status':'ok','n_animals':len(df),'cv_MAPE':{r['model']:r['MAPE_mean'] for r in summary},'external':external},ensure_ascii=False,indent=2))
