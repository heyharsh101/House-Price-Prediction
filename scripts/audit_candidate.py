"""Nested assessment and separate refit of prespecified screened schema C."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import json
import sys
import time
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import KFold, GroupKFold
from scripts.audit_continuation import OUT, pipeline, score
from src.preparation import ROOT, load_sales
from src.conformal import calibrate

def main():
    data=load_sales(); ref=json.loads((ROOT/'results/experiments/phase3/random_42/xgb/fit.json').read_text())['best']['params']; alt=dict(ref,n_estimators=300,max_depth=2)
    if '--finish-only' in sys.argv:
        finish(data,joblib.load(OUT/'experimental_schema_c.joblib'))
        return
    existing=pd.read_csv(OUT/'nested_validation.csv'); rows=[]
    for protocol in ('random','neighborhood'):
        m=pd.read_csv(ROOT/f'data/processed/{protocol}_42.csv',dtype={'order':str}).set_index('order'); d=data.loc[m.partition=='train']; group=d.neighborhood if protocol=='neighborhood' else None
        outer=GroupKFold(3) if group is not None else KFold(3,shuffle=True,random_state=42)
        for fold,(it,iv) in enumerate(outer.split(d,groups=group)):
            tr=d.iloc[it]; va=d.iloc[iv]; g=tr.neighborhood if group is not None else None; inner=GroupKFold(3) if g is not None else KFold(3,shuffle=True,random_state=43); averages=[]
            for trial,params in enumerate((ref,alt)):
                maes=[]
                for i,(a,b) in enumerate(inner.split(tr,groups=g)):
                    start=time.perf_counter(); model=pipeline('C',params); model.fit(tr.iloc[a],tr.iloc[a].saleprice.astype(float)); s=score(tr.iloc[b].saleprice,model.predict(tr.iloc[b])); maes.append(s['mae'])
                    print(f'NESTED xgb {protocol} schema=C outer={fold+1}/3 trial={trial+1}/2 inner={i+1}/3 MAE={s["mae"]:.2f} elapsed={time.perf_counter()-start:.1f}s',flush=True)
                averages.append(float(np.mean(maes)))
            best=int(np.argmin(averages)); start=time.perf_counter(); model=pipeline('C',(ref,alt)[best]); model.fit(tr,tr.saleprice.astype(float))
            row=dict(protocol=protocol,schema='C',outer_fold=fold,selected_trial=best,inner_mae=averages[best],seconds=time.perf_counter()-start,**score(va.saleprice,model.predict(va))); rows.append(row)
            pd.concat([existing,pd.DataFrame(rows)],ignore_index=True).to_csv(OUT/'nested_validation.csv',index=False)
            print(f'NESTED OUTER COMPLETE {protocol} C fold={fold+1} MAE={row["mae"]:.2f}',flush=True)
    m=pd.read_csv(ROOT/'data/processed/random_42.csv',dtype={'order':str}).set_index('order'); train=data.loc[m.partition=='train']; cal=data.loc[m.partition=='calibration']; test=data.loc[m.partition=='test']
    start=time.perf_counter(); model=pipeline('C',ref); model.fit(train,train.saleprice.astype(float)); path=OUT/'experimental_schema_c.joblib'; joblib.dump(model,path,compress=3)
    print(f'CANDIDATE xgb random_42 schema=C fit_seconds={time.perf_counter()-start:.2f} saved={path}',flush=True)
    finish(data,model)

def finish(data,model):
    m=pd.read_csv(ROOT/'data/processed/random_42.csv',dtype={'order':str}).set_index('order'); train=data.loc[m.partition=='train']; cal=data.loc[m.partition=='calibration']; test=data.loc[m.partition=='test']
    # Frozen candidate: calibration and held-out test metrics below are retrospective.
    k,q=calibrate(cal.saleprice.astype(float),model.predict(cal)); p=model.predict(test).astype(float); y=test.saleprice.to_numpy(float)
    result=dict(partition='previously_evaluated_test_retrospective',**score(y,p),calibration_n=len(cal),k=k,q=q,coverage=float(np.mean(np.abs(y-p)<=q)),mean_width=float(2*q))
    (OUT/'candidate_retrospective.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    prep=model.named_steps['preprocessing']; tree=model.named_steps['model']; bg=train.sample(64,random_state=42); sample=test.sample(60,random_state=931)
    zbg=prep.transform(bg); z=prep.transform(sample); explainer=shap.TreeExplainer(tree,zbg,feature_perturbation='interventional',model_output='raw'); explanation=explainer(z)
    bases=np.asarray(explanation.base_values).reshape(-1); delta=np.abs(bases+np.asarray(explanation.values).sum(axis=1)-model.predict(sample)); tolerance=.05+2e-6*np.abs(model.predict(sample))
    assert np.all(delta<=tolerance)
    shap_result={'n':len(sample),'background_ids':bg.index.tolist(),'evaluation_ids':sample.index.tolist(),'max_error_usd':float(delta.max()),'max_error_as_tolerance_fraction':float((delta/tolerance).max()),'feature_count':int(z.shape[1]),'scope':'transformed features including engineered fields; not yet integrated with application source-field explanations'}
    (OUT/'candidate_shap.json').write_text(json.dumps(shap_result,indent=2),encoding='utf-8'); print(f'CANDIDATE SHAP complete n={len(sample)} max_delta={delta.max():.4f} retrospective MAE={result["mae"]:.2f}',flush=True)
if __name__=='__main__': main()
