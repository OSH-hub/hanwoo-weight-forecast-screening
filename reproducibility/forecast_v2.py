"""Prespecified P3 v2 forecasting; aggregate public outputs, separate private predictions.

Raw records never leave the supplied data path. Private NPZs contain row positions
and predictions and must NOT be included in a submission/public package.
"""
import os
for k,v in {'CUDA_VISIBLE_DEVICES':'-1','OMP_NUM_THREADS':'4','TF_NUM_INTRAOP_THREADS':'4','TF_NUM_INTEROP_THREADS':'1','TF_CPP_MIN_LOG_LEVEL':'2'}.items():os.environ.setdefault(k,v)
import argparse,json,hashlib,time,platform,traceback
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold,train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression,Ridge
from sklearn.pipeline import make_pipeline

CONDITIONS=['provided','no_gains','recomputed','recomputed_age']
MODELS=['OLS','Ridge','Sex_mean','Recent_gain','LSTM','Transformer']
WEIGHTS=['DELV_WT','IYU_WT','MM6_WT','MM9_WT']
DATES=['BRTH_YMD','IYU_MSMT_YMD','MM6_MSMT_YMD','MM9_MSMT_YMD']
GAINS=['IYU_DILY_INCR_WGH','MM6_DILY_INCR_WGH','MM9_DILY_INCR_WGH']

def metrics(y,p):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    if not len(y):return {'n':0,'MAPE':None,'RMSE':None,'MAE':None,'R2':None}
    sst=np.sum((y-y.mean())**2)
    return dict(n=len(y),MAPE=float(np.mean(abs(p-y)/y)*100),RMSE=float(np.sqrt(np.mean((p-y)**2))),MAE=float(np.mean(abs(p-y))),R2=float(1-np.sum((p-y)**2)/sst) if sst>0 else None)

def load(data):
    d=pd.read_csv(data).drop_duplicates('BRCD_INFO',keep='first').reset_index(drop=True)
    assert len(d)==611
    dt={k:pd.to_datetime(d[k],format='%Y%m%d') for k in DATES+['MM12_MSMT_YMD']}
    ages=np.column_stack([(dt[k]-dt['BRTH_YMD']).dt.days for k in DATES]).astype(float)
    targetage=(dt['MM12_MSMT_YMD']-dt['BRTH_YMD']).dt.days.to_numpy()
    gains=np.column_stack([(d[WEIGHTS[i]]-d[WEIGHTS[i-1]])/(dt[DATES[i]]-dt[DATES[i-1]]).dt.days for i in range(1,4)])
    assert np.isfinite(gains).all()
    return d,dt,ages,targetage,gains

def matrices(d,ages,recomputed,condition):
    sex=d.SEX_NM.map({'F':0,'M':1,'N':2}).to_numpy();month=pd.to_datetime(d.BRTH_YMD,format='%Y%m%d').dt.month.to_numpy()
    gains=d[GAINS].to_numpy(float) if condition=='provided' else recomputed
    channels=7 if condition=='recomputed_age' else 6
    X=np.zeros((len(d),4,channels),np.float32)
    for i,col in enumerate(WEIGHTS):
        X[:,i,0]=d[col];X[:,i,1]=sex;X[:,i,2]=month
        if condition!='no_gains':
            for j in range(3):
                if i>=j+1:X[:,i,3+j]=gains[:,j]
        if channels==7:X[:,i,6]=ages[:,i]
    parts=[d[WEIGHTS].to_numpy(float)]
    if condition!='no_gains':parts.append(gains)
    parts.extend([month[:,None],(d.SEX_NM=='M').to_numpy()[:,None],(d.SEX_NM=='N').to_numpy()[:,None]])
    if condition=='recomputed_age':parts.append(ages[:,1:])
    return X,np.column_stack(parts)

def partition(d,part):
    if part=='temporal':
        years=pd.to_datetime(d.BRTH_YMD,format='%Y%m%d').dt.year
        return tuple(np.where(mask)[0] for mask in [years<=2019,years==2020,years==2021]),42
    fold=int(part);outer,te=list(KFold(10,shuffle=True,random_state=42).split(d))[fold-1];seed=42+7*(fold-1)
    tr,va=train_test_split(outer,test_size=.2,random_state=seed,stratify=d.iloc[outer].SEX_NM)
    return (tr,va,te),seed

def bootstrap_mape(y,p,sex,seed=42,n=2000):
    rng=np.random.default_rng(seed);groups=[np.where(sex==s)[0] for s in np.unique(sex)];vals=[]
    for _ in range(n):
        ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]);vals.append(np.mean(abs(p[ix]-y[ix])/y[ix])*100)
    lo,hi=np.quantile(vals,[.025,.975]);return [float(lo),float(hi)]

def write(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def run(a):
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(1);tf.config.experimental.enable_op_determinism()
    class PositionEmbedding(layers.Layer):
        def build(self,input_shape):self.positions=self.add_weight(name='positions',shape=(4,32),initializer='uniform',trainable=True)
        def call(self,x):return x+self.positions
    def transformer(channels):
        inp=keras.Input((4,channels));x=layers.Dense(32)(inp);x=PositionEmbedding()(x)
        att=layers.MultiHeadAttention(num_heads=2,key_dim=16,dropout=.15)(x,x);x=layers.LayerNormalization(epsilon=1e-6)(x+att)
        f=layers.Dense(64,activation='relu')(x);f=layers.Dropout(.15)(f);f=layers.Dense(32)(f);x=layers.LayerNormalization(epsilon=1e-6)(x+f)
        x=layers.GlobalAveragePooling1D()(x);x=layers.Dense(32,activation='relu')(x);x=layers.Dropout(.15)(x)
        m=keras.Model(inp,layers.Dense(1)(x));m.compile(optimizer=keras.optimizers.Adam(.001),loss='mse');return m
    def lstm(channels):
        m=keras.Sequential([keras.Input((4,channels)),layers.LSTM(128,return_sequences=True),layers.Dropout(.3),layers.BatchNormalization(),layers.LSTM(64,return_sequences=True),layers.Dropout(.3),layers.BatchNormalization(),layers.LSTM(32),layers.Dropout(.2),layers.BatchNormalization(),layers.Dense(64,activation='relu'),layers.Dropout(.2),layers.Dense(32,activation='relu'),layers.Dense(1)])
        m.compile(optimizer=keras.optimizers.Adam(.001),loss='mse');return m
    def dataset(x,y,batch,training,seed):
        z=tf.data.Dataset.from_tensor_slices((x,y))
        if training:z=z.shuffle(len(y),seed=seed,reshuffle_each_iteration=True)
        opts=tf.data.Options();opts.threading.private_threadpool_size=1;opts.threading.max_intra_op_parallelism=4
        return z.batch(batch).with_options(opts).prefetch(1)
    d,dt,ages,targetage,recomputed=load(a.data);(tr,va,te),seed=partition(d,a.partition);yf=d.MM12_WT.to_numpy(float);yn=d.MM12_WT.to_numpy(np.float32)
    a.out.mkdir(parents=True,exist_ok=True);a.private.mkdir(parents=True,exist_ok=True)
    out=a.out/f'partition_{a.partition}.json';private=a.private/f'partition_{a.partition}.npz'
    if out.exists():raise RuntimeError('Refuse to overwrite completed/partial run; inspect and preserve before rerun')
    result=dict(partition=a.partition,seed=seed,n_train=len(tr),n_val=len(va),n_test=len(te),sex_counts={name:{s:int((d.iloc[ix].SEX_NM==s).sum()) for s in ['F','M','N']} for name,ix in [('train',tr),('validation',va),('test',te)]},input_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),software=dict(python=platform.python_version(),tensorflow=tf.__version__,keras=keras.__version__,numpy=np.__version__),conditions={},failures=[])
    if a.partition=='temporal':
        result['latest_validation_outcome_date']=dt['MM12_MSMT_YMD'].iloc[va].max().isoformat()[:10]
        result['earliest_test_nine_month_date']=dt['MM9_MSMT_YMD'].iloc[te].min().isoformat()[:10]
        result['validation_outcomes_precede_test_prediction']=bool(dt['MM12_MSMT_YMD'].iloc[va].max()<dt['MM9_MSMT_YMD'].iloc[te].min())
        assert result['validation_outcomes_precede_test_prediction']
    predsave={'row_position':te,'y':yf[te],'targetage':targetage[te],'sex':d.iloc[te].SEX_NM.to_numpy(dtype='U1')}
    for condition in CONDITIONS:
        X,Z=matrices(d,ages,recomputed,condition);r={};result['conditions'][condition]=r
        pred={};pred['OLS']=make_pipeline(StandardScaler(),LinearRegression()).fit(Z[tr],yf[tr]).predict(Z[te]);best=None
        for alpha in np.logspace(-4,4,9):
            model=make_pipeline(StandardScaler(),Ridge(alpha=float(alpha))).fit(Z[tr],yf[tr]);loss=metrics(yf[va],model.predict(Z[va]))['MAPE']
            if best is None or loss<best[0]:best=(loss,float(alpha),model)
        pred['Ridge']=best[2].predict(Z[te]);result.setdefault('ridge_alpha',{})[condition]=best[1]
        means=d.iloc[tr].groupby('SEX_NM').MM12_WT.mean();pred['Sex_mean']=d.iloc[te].SEX_NM.map(means).to_numpy()
        delays=(dt['MM12_MSMT_YMD']-dt['MM9_MSMT_YMD']).dt.days
        sexdelay=pd.Series(delays.iloc[tr].to_numpy()).groupby(d.iloc[tr].SEX_NM.to_numpy()).median()
        pred['Recent_gain']=d.iloc[te].MM9_WT.to_numpy()+recomputed[te,2]*d.iloc[te].SEX_NM.map(sexdelay).to_numpy()
        for name,prediction in pred.items():
            r[name]=metrics(yf[te],prediction);predsave[condition+'__'+name]=prediction
            if a.partition=='temporal':r[name]['MAPE_ci95']=bootstrap_mape(yf[te],prediction,d.iloc[te].SEX_NM.to_numpy())
        channels=X.shape[-1];sx=StandardScaler().fit(X[tr].reshape(-1,channels));sy=StandardScaler().fit(yn[tr,None]);xt,xv,xe=[sx.transform(X[ix].reshape(-1,channels)).reshape(-1,4,channels).astype(np.float32) for ix in [tr,va,te]]
        yt,yv=[sy.transform(yn[ix,None]).reshape(-1).astype(np.float32) for ix in [tr,va]]
        for name,builder,batch,epochs,patience,lrpatience in [('LSTM',lstm,32,300,30,15),('Transformer',transformer,16,400,40,20)]:
            start=time.monotonic()
            try:
                keras.backend.clear_session();keras.utils.set_random_seed(seed);model=builder(channels)
                callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=patience,restore_best_weights=True),keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=.5,patience=lrpatience,min_lr=1e-5)]
                h=model.fit(dataset(xt,yt,batch,True,seed),validation_data=dataset(xv,yv,batch,False,seed),epochs=epochs,callbacks=callbacks,verbose=0)
                prediction=sy.inverse_transform(model(xe,training=False).numpy()).reshape(-1).astype(float);r[name]=metrics(yn[te].astype(float),prediction)
                r[name].update(parameters=model.count_params(),epochs=len(h.history['loss']),best_epoch=int(np.argmin(h.history['val_loss']))+1,seconds=time.monotonic()-start)
                if a.partition=='temporal':r[name]['MAPE_ci95']=bootstrap_mape(yf[te],prediction,d.iloc[te].SEX_NM.to_numpy())
                predsave[condition+'__'+name]=prediction
                print(json.dumps(dict(partition=a.partition,condition=condition,model=name,**r[name])),flush=True)
            except Exception as exc:
                result['failures'].append(dict(condition=condition,model=name,error=repr(exc),traceback=traceback.format_exc()));print(traceback.format_exc(),flush=True)
            write(out,result);np.savez_compressed(private,**predsave)
    result['complete']=not result['failures'];write(out,result)

def aggregate(a):
    d,dt,ages,targetage,gains=load(a.data);records=[json.loads((a.out/f'partition_{p}.json').read_text()) for p in ['temporal']+list(map(str,range(1,11)))];assert all(r.get('complete') for r in records)
    summary=[];folds=[];agegroups=[];sexgroups=[]
    for c in CONDITIONS:
        for m in MODELS:
            rows=[r['conditions'][c][m] for r in records[1:]];s={'condition':c,'model':m}
            for metric in ['MAPE','RMSE','MAE','R2']:s[metric+'_mean']=float(np.mean([x[metric] for x in rows]));s[metric+'_sd']=float(np.std([x[metric] for x in rows],ddof=1))
            summary.append(s)
            for r in records:folds.append(dict(partition=r['partition'],condition=c,model=m,**r['conditions'][c][m]))
            for scope,parts in [('cv',list(map(str,range(1,11)))),('temporal',['temporal'])]:
                z=[np.load(a.private/f'partition_{p}.npz') for p in parts];y=np.concatenate([x['y'] for x in z]);pred=np.concatenate([x[c+'__'+m] for x in z]);age=np.concatenate([x['targetage'] for x in z]);sex=np.concatenate([x['sex'] for x in z]);indices=np.concatenate([x['row_position'] for x in z]);assert len(np.unique(indices))==len(indices)
                for label,mask in [('all',np.ones(len(y),bool)),('under335',age<335),('335to395',(age>=335)&(age<=395)),('over395',age>395)]:agegroups.append(dict(scope=scope,condition=c,model=m,age_group=label,**metrics(y[mask],pred[mask])))
                for s in ['F','M','N']:sexgroups.append(dict(scope=scope,condition=c,model=m,sex=s,**metrics(y[sex==s],pred[sex==s])))
    write(a.out/'forecast_summary.json',dict(cv=summary,folds=folds,target_age_groups=agegroups,sex_groups=sexgroups,temporal=records[0],raw_predictions_published=False))
    for name,rows in [('forecast_cv',summary),('forecast_partitions',folds),('forecast_target_age',agegroups),('forecast_sex',sexgroups)]:pd.DataFrame(rows).to_csv(a.out/(name+'.csv'),index=False)
    print('Aggregate complete: 88 neural models; private predictions excluded from public JSON/CSV',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--private',type=Path,required=True);p.add_argument('--partition');p.add_argument('--aggregate',action='store_true');a=p.parse_args()
    aggregate(a) if a.aggregate else run(a)
