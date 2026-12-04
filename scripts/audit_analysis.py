"""Produce retrospective baseline and error tables from fixed saved models."""
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from scripts.audit_verify import OUT, scores
from src.preparation import ROOT, FEATURES, load_sales
from src.explanation import explain_batch

def main():
    data=load_sales(); verified=pd.read_csv(OUT/'model_verification.csv'); baseline=[]; groups=[]; uncertainty=[]
    for protocol in ('random','neighborhood'):
        for seed in (42,52,62):
            split=f'{protocol}_{seed}'; m=pd.read_csv(ROOT/f'data/processed/{split}.csv',dtype={'order':str}).set_index('order')
            train=data.loc[m.partition=='train']; test=data.loc[m.partition=='test']; y=test.saleprice.to_numpy(float)
            start=time.perf_counter(); dummy=DummyRegressor(strategy='median').fit(np.zeros((len(train),1)),train.saleprice.astype(float)); seconds=time.perf_counter()-start
            pred=dummy.predict(np.zeros((len(test),1))); base=scores(y,pred)
            baseline.append(dict(split=split,model='median',n=len(y),fit_seconds=seconds,**base))
            for family in ('linear','forest','xgb'):
                row=verified[(verified.split==split)&(verified.model==family)].iloc[0]
                baseline.append(dict(split=split,model=family,n=len(y),fit_seconds=json.loads((ROOT/f'results/experiments/phase3/{split}/{family}/fit.json').read_text())['refit_seconds'],**{k:row[k] for k in base}))
            if seed==42:
                fit=json.loads((ROOT/f'results/experiments/phase3/{split}/xgb/fit.json').read_text()); pipe=joblib.load(ROOT/fit['artifact']); p=pipe.predict(test[FEATURES]); q=verified[(verified.split==split)&(verified.model=='xgb')].iloc[0].calibration_q
                lower=p-q; clipped=np.maximum(lower,0); upper=p+q
                for label,lo in [('unclipped',lower),('nonnegative_clipped_analysis_only',clipped)]:
                    uncertainty.append(dict(split=split,policy=label,n=len(y),coverage=np.mean((lo<=y)&(y<=upper)),mean_width=np.mean(upper-lo),negative_lower=int(np.sum(lo<0))))
                frame=test.copy(); frame['actual']=y; frame['predicted']=p; frame['error']=p-y
                thresholds=train.saleprice.astype(float).quantile([.33,.67,.95]).to_numpy()
                frame['price_band']=pd.cut(y,[-np.inf,*thresholds,np.inf],labels=['low','medium','high','top_5pct_training_threshold'])
                frame['quality']=frame.overall_qual; frame['living_area_band']=pd.cut(pd.to_numeric(frame.gr_liv_area),[-np.inf,1000,2000,np.inf],labels=['<=1000','1001-2000','>2000'])
                for field in ('price_band','quality','living_area_band','neighborhood'):
                    for label,g in frame.groupby(field,observed=True):
                        groups.append(dict(split=split,dimension=field,group=str(label),n=len(g),small_sample=len(g)<20,**scores(g.actual.to_numpy(),g.predicted.to_numpy())))
    pd.DataFrame(baseline).to_csv(OUT/'baseline_benchmark.csv',index=False)
    pd.DataFrame(groups).to_csv(OUT/'subgroup_error_analysis.csv',index=False)
    pd.DataFrame(uncertainty).to_csv(OUT/'uncertainty_comparison.csv',index=False)
    # Actual deployed SHAP and unknown-category checks on fixed test properties.
    m=pd.read_csv(ROOT/'data/processed/random_42.csv',dtype={'order':str}).set_index('order'); sample=data.loc[m.partition=='test',FEATURES].iloc[:5].copy()
    variants=pd.concat([sample,sample.assign(neighborhood='__UNSEEN_AUDIT__')]); prices,bases,values,meta=explain_batch(variants)
    sensitivity={'ids':sample.index.tolist(),'original':prices[:5].tolist(),'unseen':prices[5:].tolist(),
                 'neighborhood_shap_original':values[:5,FEATURES.index('neighborhood')].tolist(),
                 'neighborhood_shap_unseen':values[5:,FEATURES.index('neighborhood')].tolist(),
                 'max_additivity_error':float(np.max(np.abs(bases+values.sum(axis=1)-prices))),
                 'background_ids_all_training':all(i in set(m.index[m.partition=='train']) for i in meta['background_ids'])}
    (OUT/'shap_sensitivity.json').write_text(json.dumps(sensitivity,indent=2),encoding='utf-8')
    print('Saved retrospective benchmark, subgroup, uncertainty and SHAP checks.',flush=True)
if __name__=='__main__': main()
