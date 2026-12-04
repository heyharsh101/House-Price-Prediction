"""Frozen, checkpointed training-only continuation experiments; see audit protocol."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import json
import time
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from scripts.train import estimator
from scripts.robustness import eligible_cells, masks
from src.preparation import ROOT, FEATURES, NUM, CAT, load_sales, preprocessing

OUT=ROOT/'results/audit'
EXTRA_NUM=['fireplaces','bsmt_full_bath','bsmt_half_bath','wood_deck_sf']
EXTRA_CAT=['bsmt_qual','heating_qc','functional','fireplace_qu','lot_config','garage_finish']
EXP_NUM=list(NUM)+EXTRA_NUM
EXP_CAT=CAT+EXTRA_CAT
EXP_FEATURES=EXP_NUM+EXP_CAT
DERIVED=['total_area','bathrooms','quality_area']

def expanded_frame(frame, engineered=False):
    frame=pd.DataFrame(frame).reindex(columns=EXP_FEATURES).copy()
    for col in EXP_NUM:
        frame[col]=pd.to_numeric(frame[col].replace('',np.nan),errors='raise').astype(float)
    for col in EXP_CAT:
        vals=frame[col].astype('string').str.strip().replace('',pd.NA)
        if col in ('garage_type','bsmt_qual','fireplace_qu','garage_finish'):
            vals=vals.replace('NA','Absent')
        frame[col]=vals.astype(object).where(vals.notna(),np.nan)
    if engineered:
        frame['total_area']=frame.gr_liv_area+frame.total_bsmt_sf
        frame['bathrooms']=frame.full_bath+.5*frame.half_bath+frame.bsmt_full_bath+.5*frame.bsmt_half_bath
        frame['quality_area']=frame.overall_qual*frame.gr_liv_area
    return frame

def pipeline(schema, params):
    if schema=='A': prep=preprocessing()
    else:
        engineered=schema=='C'
        prep=Pipeline([('normalize',FunctionTransformer(expanded_frame,kw_args={'engineered':engineered})),
            ('columns',ColumnTransformer([('num',SimpleImputer(strategy='median',keep_empty_features=True),EXP_NUM+(DERIVED if engineered else [])),
                ('cat',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='Unknown')),
                                 ('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),EXP_CAT)]))])
    return Pipeline([('preprocessing',prep),('model',estimator('xgb',42,params))])

def score(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float)
    return dict(mae=float(mean_absolute_error(y,p)),rmse=float(mean_squared_error(y,p)**.5),
                r2=float(r2_score(y,p)),bias=float(np.mean(p-y)),success=int(np.isfinite(p).sum()),n=len(y))

def output(path,rows):
    pd.DataFrame(rows).to_csv(OUT/path,index=False)

def main():
    data=load_sales(); ref=json.loads((ROOT/'results/experiments/phase3/random_42/xgb/fit.json').read_text())['best']['params']
    alt=dict(ref,n_estimators=300,max_depth=2); records={}
    for protocol in ('random','neighborhood'):
        m=pd.read_csv(ROOT/f'data/processed/{protocol}_42.csv',dtype={'order':str}).set_index('order')
        train=m[m.partition=='train']; records[protocol]=(data.loc[train.index],train)
    rows=[]
    for protocol,(d,m) in records.items():
        for fold in range(5):
            v=m.validation_fold.astype(int)==fold
            for schema in ('A','B','C'):
                start=time.perf_counter(); model=pipeline(schema,ref); model.fit(d.loc[~v],d.loc[~v,'saleprice'].astype(float))
                r=dict(protocol=protocol,fold=fold,schema=schema,seconds=time.perf_counter()-start,**score(d.loc[v,'saleprice'],model.predict(d.loc[v])))
                rows.append(r); output('feature_experiments.csv',rows)
                print(f'FEATURE xgb {protocol} schema={schema} fold={fold+1}/5 MAE={r["mae"]:.2f} elapsed={r["seconds"]:.1f}s',flush=True)
    rows=[]
    for protocol,(d,m) in records.items():
        groups=d.neighborhood if protocol=='neighborhood' else None
        outer=GroupKFold(3) if groups is not None else KFold(3,shuffle=True,random_state=42)
        for fold,(it,iv) in enumerate(outer.split(d,groups=groups)):
            dt=d.iloc[it]; dv=d.iloc[iv]; gt=dt.neighborhood if groups is not None else None
            for schema in ('A','B'):
                inner=GroupKFold(3) if gt is not None else KFold(3,shuffle=True,random_state=43)
                candidate_scores=[]
                for trial,params in enumerate((ref,alt)):
                    fold_maes=[]
                    for j,(ii,ij) in enumerate(inner.split(dt,groups=gt)):
                        start=time.perf_counter(); model=pipeline(schema,params); model.fit(dt.iloc[ii],dt.iloc[ii].saleprice.astype(float)); val=score(dt.iloc[ij].saleprice,model.predict(dt.iloc[ij])); fold_maes.append(val['mae'])
                        print(f'NESTED xgb {protocol} schema={schema} outer={fold+1}/3 trial={trial+1}/2 inner={j+1}/3 MAE={val["mae"]:.2f} elapsed={time.perf_counter()-start:.1f}s',flush=True)
                    candidate_scores.append(float(np.mean(fold_maes)))
                winner=int(np.argmin(candidate_scores)); start=time.perf_counter(); model=pipeline(schema,(ref,alt)[winner]); model.fit(dt,dt.saleprice.astype(float))
                row=dict(protocol=protocol,schema=schema,outer_fold=fold,selected_trial=winner,inner_mae=candidate_scores[winner],seconds=time.perf_counter()-start,**score(dv.saleprice,model.predict(dv)))
                rows.append(row); output('nested_validation.csv',rows)
                print(f'NESTED OUTER COMPLETE {protocol} {schema} fold={fold+1} MAE={row["mae"]:.2f}',flush=True)
    d,m=records['random']; rows=[]
    for fold in range(5):
        v=m.validation_fold.astype(int)==fold; xt=d.loc[~v,FEATURES]; yt=d.loc[~v,'saleprice'].astype(float); xv=d.loc[v,FEATURES]; yv=d.loc[v,'saleprice'].astype(float)
        trainmask=dict(masks(eligible_cells(xt),1200+fold))[20]; variants={'original':(xt,yt),'augmentation':(pd.concat([xt,xt.mask(trainmask,'')]),pd.concat([yt,yt]))}
        validation_masks=dict(masks(eligible_cells(xv),1300+fold))
        for variant,(a,b) in variants.items():
            start=time.perf_counter(); model=pipeline('A',ref); model.fit(a,b); seconds=time.perf_counter()-start
            for level in (0,10,20,30,40):
                r=dict(fold=fold,variant=variant,mask_pct=level,fit_seconds=seconds,**score(yv,model.predict(xv.mask(validation_masks[level],'')))); rows.append(r)
            output('robustness_improvement.csv',rows); print(f'ROBUST xgb fold={fold+1}/5 variant={variant} elapsed={seconds:.1f}s',flush=True)
    rows=[]
    for fold in range(5):
        v=m.validation_fold.astype(int)==fold; tr=d.loc[~v]; va=d.loc[v]; order=np.random.default_rng(1400+fold).permutation(len(tr))
        for fraction in (.2,.4,.6,.8,1.):
            sub=tr.iloc[order[:round(len(tr)*fraction)]]; start=time.perf_counter(); model=pipeline('A',ref); model.fit(sub,sub.saleprice.astype(float))
            row=dict(fold=fold,fraction=fraction,n_train=len(sub),train_mae=mean_absolute_error(sub.saleprice.astype(float),model.predict(sub)),validation_mae=mean_absolute_error(va.saleprice.astype(float),model.predict(va)),seconds=time.perf_counter()-start)
            rows.append(row); output('learning_curves.csv',rows); print(f'LEARNING xgb fold={fold+1}/5 fraction={fraction:.1f} validation_MAE={row["validation_mae"]:.2f} elapsed={row["seconds"]:.1f}s',flush=True)
if __name__=='__main__': main()
