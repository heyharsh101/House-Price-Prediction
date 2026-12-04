"""Read-only verification of saved HouseXAI evidence; never fits a model."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import hashlib
import json
import math
import re
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.preparation import ROOT, FEATURES
from src.explanation import explain_batch

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def out(name,obj): print(name,json.dumps(obj,default=str,sort_keys=True),flush=True)
def main():
    raw=ROOT/'data/raw/AmesHousing.txt'; data=pd.read_csv(raw,sep='\t',dtype=str,keep_default_na=False); raw_sha=sha(raw)
    out('DATA',{'shape':data.shape,'target':'SalePrice','target_present':'SalePrice' in data,'sha256':raw_sha})
    data.columns=[re.sub(r'[^a-z0-9]+','_',c.lower()) for c in data.columns]; data=data.set_index('order'); m=pd.read_csv(ROOT/'data/processed/random_42.csv',dtype={'order':str,'pid':str}).set_index('order')
    assert m.index.equals(data.index) and m.pid.equals(data.pid)
    sets={p:set(m.index[m.partition==p]) for p in ('train','calibration','test')}
    assert not sets['train']&sets['calibration'] and not sets['train']&sets['test'] and not sets['calibration']&sets['test']
    out('SPLIT',{'counts':{k:len(v) for k,v in sets.items()},'pid_unique':bool(data.pid.is_unique),'disjoint':True})
    artifacts=list((ROOT/'artifacts/phase3').glob('*.joblib')); counts={}; mismatches=[]
    for path in sorted(artifacts):
        split,family=path.stem.rsplit('_',1); fit=json.loads((ROOT/f'results/experiments/phase3/{split}/{family}/fit.json').read_text()); obj=joblib.load(path); model=obj.named_steps['model']; prep=obj.named_steps['preprocessing']
        structure={'linear':lambda:len(model.coef_), 'forest':lambda:len(model.estimators_), 'xgb':lambda:len(model.get_booster().get_dump())}[family]()
        fitted=hasattr(prep.named_steps['columns'],'transformers_') and structure>0; match=sha(path)==fit['sha256']; counts[family]=counts.get(family,0)+1
        if not fitted or not match: mismatches.append(path.name)
        out('MODEL_ARTIFACT',{'path':str(path.relative_to(ROOT)),'sha256_matches_fit':match,'fitted':fitted,'coefficients_or_trees':structure})
    out('MODEL_INVENTORY',{'counts':counts,'mismatches':mismatches,'expected_18':len(artifacts)==18})
    paths={'original':ROOT/'artifacts/phase3/random_42_xgb.joblib','experimental':ROOT/'results/audit/experimental_schema_c.joblib'}
    cal=data.loc[m.partition=='calibration']; test=data.loc[m.partition=='test']; y=test.saleprice.to_numpy(float); results={}
    for name,path in paths.items():
        pipe=joblib.load(path); prep=pipe.named_steps['preprocessing']; model=pipe.named_steps['model']; cp=pipe.predict(cal).astype(float); p=pipe.predict(test).astype(float)
        residual=np.sort(np.abs(cal.saleprice.to_numpy(float)-cp)); n=len(residual); k=math.ceil(.9*(n+1)); q=float(residual[k-1]); lower=p-q; upper=p+q
        transformed=prep.transform(test.iloc[:2]); normalizer=prep.named_steps['normalize']; columns=prep.named_steps['columns']; feats=[str(c) for _,_,cols in columns.transformers_ if isinstance(cols,list) for c in cols]
        results[name]={'sha256':sha(path),'n':len(y),'mae':mean_absolute_error(y,p),'rmse':mean_squared_error(y,p)**.5,'r2':r2_score(y,p),'cal_n':n,'k':k,'q':q,'coverage_count':int(((lower<=y)&(y<=upper)).sum()),'width':float(np.mean(upper-lower)),'trees':len(model.get_booster().get_dump()),'model_n_features':model.n_features_in_,'transformed_shape':transformed.shape,'normalizer':str(normalizer.func),'normalizer_kwargs':normalizer.kw_args,'column_transformer_inputs':feats,'hyperparameters':{key:model.get_params().get(key) for key in ('n_estimators','max_depth','learning_rate','min_child_weight','subsample','colsample_bytree','reg_alpha','reg_lambda','random_state','n_jobs')}}
        if name=='original':
            saved=pd.read_csv(ROOT/'results/metrics/phase4/test_predictions.csv',dtype={'order':str}); saved=saved[(saved.protocol=='random')&(saved.seed==42)&(saved.model=='xgb')].set_index('order').loc[test.index]; results[name]['max_saved_prediction_delta']=float(np.max(np.abs(p-saved.predicted.to_numpy())))
        out('FRESH_PREDICTIONS_'+name.upper(),results[name])
    a,b=results['original'],results['experimental']; out('TEST_DIFFERENCE',{'mae_abs':b['mae']-a['mae'],'mae_pct':100*(b['mae']-a['mae'])/a['mae'],'rmse_abs':b['rmse']-a['rmse'],'rmse_pct':100*(b['rmse']-a['rmse'])/a['rmse'],'r2_abs':b['r2']-a['r2'],'coverage_count_diff':b['coverage_count']-a['coverage_count'],'width_abs':b['width']-a['width'],'width_pct':100*(b['width']-a['width'])/a['width'],'partition':'previously evaluated test, retrospective'})
    comp=pd.read_csv(ROOT/'results/audit/before_after_comparison.csv'); new=comp[comp.comparison.str.startswith('continuation_')]; diff=(100*(new['new']-new.original)/new.original-new.percentage_difference).abs(); out('COMPARISON_CSV_ARITHMETIC',{'rows':len(new),'max_percentage_point_discrepancy':float(diff.max())})
    for file,keys,expected in [('feature_experiments.csv',['protocol','schema'],set(range(5))),('nested_validation.csv',['protocol','schema'],set(range(3)))]:
        df=pd.read_csv(ROOT/'results/audit'/file); fold='fold' if file.startswith('feature') else 'outer_fold'; groups={}; missing={}
        for group,g in df.groupby(keys):
            label='/'.join(group); present=set(g[fold]); groups[label]={'folds':sorted(present),'mean_mae':float(g.mae.mean()),'mean_rmse':float(g.rmse.mean()),'mean_r2':float(g.r2.mean()),'n_rows':len(g)}
            if present!=expected or len(g)!=len(expected): missing[label]={'missing':sorted(expected-present),'duplicate_rows':len(g)-len(present)}
        for protocol in ('random','neighborhood'):
            for schema in ('A','B','C'):
                if f'{protocol}/{schema}' not in groups: missing[f'{protocol}/{schema}']={'missing':sorted(expected)}
        out('SAVED_FOLDS_'+file,{'groups':groups,'missing':missing,'evidence':'saved scores; no model fitting rerun'})
    for file,groupcols,valuecols in [('robustness_improvement.csv',['variant','mask_pct'],['mae','rmse','r2','bias','success','n']),('learning_curves.csv',['fraction'],['train_mae','validation_mae'])]:
        df=pd.read_csv(ROOT/'results/audit'/file); sizes=df.groupby(groupcols).fold.agg(['count','nunique']); means=df.groupby(groupcols)[valuecols].mean().round(6).reset_index().to_dict('records'); out('SAVED_'+file,{'means':means,'all_groups_five_distinct_folds':bool(((sizes['count']==5)&(sizes['nunique']==5)).all())})
    # Existing raw log records inner-fold metrics to cents; complete per-trial predictions are not saved.
    logs=[]
    for file in ('continuation_training.log','candidate_training.log'):
        b=(ROOT/'results/audit'/file).read_bytes(); content=b.decode('utf-16' if b.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig'); logs.extend(re.findall(r'NESTED xgb (random|neighborhood) schema=([ABC]) outer=([1-3])/3 trial=([1-2])/2 inner=([1-3])/3 MAE=([0-9.]+)',content))
    out('NESTED_INNER_LOG',{'records':len(logs),'unique_combinations':len(set(tuple(r[:5]) for r in logs)),'expected':108,'precision':'logged to cents; full-precision individual inner scores and predictions unavailable'})
    sample=test[FEATURES].sample(100,random_state=2024); shapevidence={}
    for label,frame in [('clean',sample),('missing',sample.assign(gr_liv_area='',kitchen_qual='')),('unseen',sample.assign(neighborhood='__UNSEEN_AUDIT__'))]:
        pred,base,vals,meta=explain_batch(frame); err=np.abs(base+vals.sum(axis=1)-pred); tol=.05+2e-6*np.abs(pred); shapevidence[label]={'n':len(pred),'max_error':float(err.max()),'max_tolerance_fraction':float((err/tol).max()),'pass':bool(np.all(err<=tol)),'background_training_only':set(meta['background_ids']).issubset(sets['train'])}
    cand=joblib.load(paths['experimental']); prep=cand.named_steps['preprocessing']; train=data.loc[m.partition=='train']; bg=train.sample(64,random_state=42); cases=test.sample(60,random_state=931); explainer=shap.TreeExplainer(cand.named_steps['model'],prep.transform(bg),feature_perturbation='interventional',model_output='raw'); ex=explainer(prep.transform(cases)); p=cand.predict(cases); err=np.abs(np.asarray(ex.base_values).reshape(-1)+np.asarray(ex.values).sum(axis=1)-p); tol=.05+2e-6*np.abs(p); shapevidence['experimental']={'n':len(p),'max_error':float(err.max()),'max_tolerance_fraction':float((err/tol).max()),'pass':bool(np.all(err<=tol)),'background_training_only':set(bg.index).issubset(sets['train'])}
    out('FRESH_SHAP',shapevidence)
    base=pd.read_csv(ROOT/'results/audit/baseline_hashes.csv'); checked=0; changed=[]; unreadable=[]
    for row in base.itertuples(index=False):
        path=Path(row.Path)
        try:
            value=sha(path); checked+=1
            if value.lower()!=row.Hash.lower(): changed.append(str(path))
        except OSError as exc: unreadable.append({'path':str(path),'reason':str(exc)})
    out('BASELINE_MANIFEST_CHECK',{'entries':len(base),'checked':checked,'changed':changed,'unreadable':unreadable,'note':'manifest itself omitted three locked server logs at initial capture'})
    summary=json.loads((ROOT/'results/summary.json').read_text(encoding='utf-8-sig')); out('APP_SELECTION',summary['selection'])
if __name__=='__main__': main()
