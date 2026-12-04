"""Cross-check saved fold aggregates and baseline percentages without fitting."""
import json
import re
from collections import defaultdict
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.preparation import ROOT, FEATURES, load_sales

def emit(label,value): print(label,json.dumps(value,sort_keys=True),flush=True)
def main():
    data=load_sales(); m=pd.read_csv(ROOT/'data/processed/random_42.csv',dtype={'order':str}).set_index('order'); tr=data.loc[m.partition=='train']; te=data.loc[m.partition=='test']; y=te.saleprice.to_numpy(float)
    p={'median':np.full(len(y),tr.saleprice.astype(float).median())}
    for fam in ('linear','forest','xgb'): p[fam]=joblib.load(ROOT/f'artifacts/phase3/random_42_{fam}.joblib').predict(te[FEATURES])
    metrics={k:dict(mae=mean_absolute_error(y,v),rmse=mean_squared_error(y,v)**.5,r2=r2_score(y,v)) for k,v in p.items()}
    comparisons={k:{key:100*(1-metrics['xgb'][key]/val[key]) for key in ('mae','rmse')} for k,val in metrics.items() if k!='xgb'}
    emit('FRESH_BASELINE_METRICS',metrics); emit('FRESH_XGB_PERCENT_REDUCTION',comparisons)
    feature=pd.read_csv(ROOT/'results/audit/feature_experiments.csv'); nested=pd.read_csv(ROOT/'results/audit/nested_validation.csv'); robust=pd.read_csv(ROOT/'results/audit/robustness_improvement.csv'); comparison=pd.read_csv(ROOT/'results/audit/before_after_comparison.csv'); errors=[]
    for row in comparison.itertuples():
        label=row.comparison
        if not label.startswith('continuation_'): continue
        if label.startswith('continuation_feature_') or label.startswith('continuation_nested_'):
            dataset=feature if label.startswith('continuation_feature_') else nested; protocol=row.protocol.split('_42')[0]; group=dataset[dataset.protocol==protocol].groupby('schema').mae.mean(); a,b=group['A'],group[label[-1]]
        else:
            level=int(label.removeprefix('continuation_augmentation_').removesuffix('pct')); group=robust[robust.mask_pct==level].groupby('variant').mae.mean(); a,b=group['original'],group['augmentation']
        if abs(a-row.original)>1e-8 or abs(b-row.new)>1e-8 or abs(100*(b-a)/a-row.percentage_difference)>1e-9: errors.append(label)
    emit('COMPARISON_SOURCE_MATCH',{'rows_checked':int(comparison.comparison.str.startswith('continuation_').sum()),'mismatches':errors})
    observed=defaultdict(list)
    for filename in ('continuation_training.log','candidate_training.log'):
        raw=(ROOT/'results/audit'/filename).read_bytes(); text=raw.decode('utf-16' if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig')
        for protocol,schema,outer,trial,inner,value in re.findall(r'NESTED xgb (random|neighborhood) schema=([ABC]) outer=([1-3])/3 trial=([1-2])/2 inner=([1-3])/3 MAE=([0-9.]+)',text):
            observed[(protocol,schema,int(outer)-1,int(trial)-1)].append((int(inner),float(value)))
    discrepancies=[]; incomplete=[]
    for row in nested.itertuples():
        averages=[]
        for trial in (0,1):
            vals=observed.get((row.protocol,row.schema,row.outer_fold,trial),[])
            if sorted(i for i,_ in vals)!=[1,2,3]: incomplete.append([row.protocol,row.schema,int(row.outer_fold),trial]); averages.append(float('nan'))
            else: averages.append(np.mean([v for _,v in vals]))
        if np.isfinite(averages).all() and (int(np.argmin(averages))!=row.selected_trial or abs(averages[row.selected_trial]-row.inner_mae)>.0051): discrepancies.append([row.protocol,row.schema,int(row.outer_fold),averages,float(row.inner_mae)])
    emit('INNER_FOLD_LOG_CROSSCHECK',{'outer_rows':len(nested),'expected_trial_groups':36,'observed_trial_groups':len(observed),'incomplete':incomplete,'selected_trial_mismatches':discrepancies,'tolerance_usd':.0051,'precision':'logs rounded to cents; no inner predictions or fitted fold artifacts verified'})
if __name__=='__main__': main()
