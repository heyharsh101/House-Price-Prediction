"""Independent, read-only verification and isolated training experiments."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import hashlib
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from scripts.train import XGB, estimator
from src.preparation import ROOT, FEATURES, load_sales, preprocessing
from src.conformal import calibrate

OUT = ROOT / 'results/audit'
def emit(msg):
    print(msg, flush=True)
def scores(y, p):
    return dict(mae=mean_absolute_error(y,p), rmse=mean_squared_error(y,p)**.5,
                r2=r2_score(y,p), median_ae=median_absolute_error(y,p), bias=float(np.mean(p-y)))
def main():
    data = load_sales(); verification=[]; split_audit={}
    saved = pd.read_csv(ROOT/'results/metrics/phase4/test_predictions.csv', dtype={'order':str})
    for protocol in ('random','neighborhood'):
        for seed in (42,52,62):
            split=f'{protocol}_{seed}'
            m=pd.read_csv(ROOT/f'data/processed/{split}.csv',dtype={'order':str,'pid':str}).set_index('order')
            assert m.index.equals(data.index) and m.pid.equals(data.pid)
            assert m.groupby('pid').partition.nunique().max()==1
            assert set(m.partition)=={'train','calibration','test'}
            if protocol=='neighborhood':
                assert m.groupby('neighborhood').partition.nunique().max()==1
                assert m[m.partition=='train'].groupby('neighborhood').validation_fold.nunique().max()==1
            split_audit[split]={'counts':m.partition.value_counts().to_dict(), 'parcel_disjoint':True,
                                'neighborhood_disjoint':bool(m.groupby('neighborhood').partition.nunique().max()==1)}
            for family in ('linear','forest','xgb'):
                fit=json.loads((ROOT/f'results/experiments/phase3/{split}/{family}/fit.json').read_text())
                inp=json.loads((ROOT/f'results/experiments/phase3/{split}/{family}/inputs.json').read_text())
                path=ROOT/fit['artifact']; digest=hashlib.sha256(path.read_bytes()).hexdigest()
                assert digest==fit['sha256'] and inp['raw']==hashlib.sha256((ROOT/'data/raw/AmesHousing.txt').read_bytes()).hexdigest()
                assert inp['manifest']==hashlib.sha256((ROOT/f'data/processed/{split}.csv').read_bytes()).hexdigest()
                pipe=joblib.load(path); model=pipe.named_steps['model']; prep=pipe.named_steps['preprocessing']
                assert hasattr(model, {'linear':'coef_','forest':'estimators_','xgb':'n_features_in_'}[family])
                assert hasattr(prep.named_steps['columns'],'transformers_')
                test=data.loc[m.partition=='test']; y=test.saleprice.to_numpy(float)
                t=time.perf_counter(); p=pipe.predict(test[FEATURES]).astype(float); elapsed=time.perf_counter()-t
                prior=saved.query('protocol==@protocol and seed==@seed and model==@family').set_index('order').loc[test.index]
                delta=float(np.max(np.abs(p-prior.predicted.to_numpy())))
                assert delta < .05, (split,family,delta)
                cal=data.loc[m.partition=='calibration']; k,q=calibrate(cal.saleprice.astype(float),pipe.predict(cal[FEATURES]))
                meta=json.loads((ROOT/f'artifacts/phase4/{split}_{family}.json').read_text())
                assert k==meta['k'] and abs(q-meta['q_usd'])<.05 and meta['model_sha256']==digest
                row=dict(split=split,model=family,n=len(y),max_prediction_difference=delta,artifact_bytes=path.stat().st_size,
                         inference_seconds=elapsed,calibration_k=k,calibration_q=q,coverage=float(np.mean(np.abs(y-p)<=q)),
                         negative_lower=int(np.sum(p-q<0)), **scores(y,p))
                verification.append(row); emit(f'VERIFIED {split} {family} n={len(y)} MAE={row["mae"]:.2f} max_delta={delta:.6f}')
    pd.DataFrame(verification).to_csv(OUT/'model_verification.csv',index=False)
    audit=json.loads((ROOT/'results/experiments/audit.json').read_text())
    split_audit['data']={'rows':len(data),'columns':len(data.columns)+1,'repeated_pid':int(data.pid.duplicated().sum()),
        'chronology_counts':{k:len(v) for k,v in audit['flagged_orders'].items()},'raw_sha256':hashlib.sha256((ROOT/'data/raw/AmesHousing.txt').read_bytes()).hexdigest()}
    (OUT/'data_leakage_audit.json').write_text(json.dumps(split_audit,indent=2),encoding='utf-8')
    # Refit exact frozen configuration without touching deployment.
    m=pd.read_csv(ROOT/'data/processed/random_42.csv',dtype={'order':str}).set_index('order')
    tr=m[m.partition=='train']; x=data.loc[tr.index,FEATURES]; y=data.loc[tr.index,'saleprice'].astype(float); folds=tr.validation_fold.astype(int)
    fit=json.loads((ROOT/'results/experiments/phase3/random_42/xgb/fit.json').read_text()); params=fit['best']['params']
    emit('TRAIN xgb random_42 seed=42 stage=reproduce exact frozen parameters')
    start=time.perf_counter(); pipe=Pipeline([('preprocessing',preprocessing()),('model',estimator('xgb',42,params))]); pipe.fit(x,y)
    duration=time.perf_counter()-start; ref=joblib.load(ROOT/fit['artifact']); delta=float(np.max(np.abs(pipe.predict(x.iloc[:100])-ref.predict(x.iloc[:100]))))
    joblib.dump(pipe,OUT/'reproduced_xgb.joblib',compress=3)
    emit(f'COMPLETE reproduce elapsed={duration:.2f}s max_prediction_difference={delta:.8f} saved={OUT / "reproduced_xgb.joblib"}')
    (OUT/'reproduction.json').write_text(json.dumps({'seconds':duration,'max_prediction_difference_first_100_train':delta,'parameters':params},indent=2),encoding='utf-8')
    # Freeze and reuse only fold-specific training transformations, never calibration or test.
    cache=[]
    for fold in range(5):
        valid=folds==fold; prep=preprocessing(); a=prep.fit_transform(x.loc[~valid]); b=prep.transform(x.loc[valid]); cache.append((a,y.loc[~valid],b,y.loc[valid]))
    candidates=[params]+list(ParameterSampler(XGB,n_iter=10,random_state=913)); rows=[]
    for i,conf in enumerate(candidates):
        start=time.perf_counter(); fold_scores=[]
        for f,(a,b,c,d) in enumerate(cache):
            model=estimator('xgb',42,conf).fit(a,b); p=model.predict(c); s=scores(d.to_numpy(),p); fold_scores.append(s)
            emit(f'TRAIN xgb random_42 seed=42 trial={i}/10 fold={f+1}/5 MAE={s["mae"]:.2f} elapsed={time.perf_counter()-start:.1f}s')
        row={'trial':i,'params':json.dumps(conf,sort_keys=True),'seconds':time.perf_counter()-start,
             'mae':np.mean([s['mae'] for s in fold_scores]),'mae_sd':np.std([s['mae'] for s in fold_scores]),
             'rmse':np.mean([s['rmse'] for s in fold_scores]),'r2':np.mean([s['r2'] for s in fold_scores])}
        rows.append(row); pd.DataFrame(rows).to_csv(OUT/'optimization_results.csv',index=False)
    best=min(rows,key=lambda r:(r['mae'],r['rmse'])); params=json.loads(best['params']); start=time.perf_counter()
    candidate=Pipeline([('preprocessing',preprocessing()),('model',estimator('xgb',42,params))]); candidate.fit(x,y)
    joblib.dump(candidate,OUT/'candidate_xgb.joblib',compress=3)
    emit(f'COMPLETE candidate trial={best["trial"]} MAE={best["mae"]:.2f} refit_seconds={time.perf_counter()-start:.1f} saved={OUT / "candidate_xgb.joblib"}')
if __name__=='__main__': main()
