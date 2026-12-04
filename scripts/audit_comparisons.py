"""Append computed continuation comparisons without altering prior experiment evidence."""
import pandas as pd
from scripts.audit_continuation import OUT

def main():
    path=OUT/'before_after_comparison.csv'; previous=pd.read_csv(path); previous=previous[~previous.comparison.str.startswith('continuation_')]; rows=[]
    features=pd.read_csv(OUT/'feature_experiments.csv'); nested=pd.read_csv(OUT/'nested_validation.csv'); robust=pd.read_csv(OUT/'robustness_improvement.csv')
    def add(label,old,new,protocol,partition,n,limitation):
        rows.append(dict(comparison=label,metric='mean_fold_mae_usd',original=old,new=new,absolute_difference=new-old,percentage_difference=100*(new-old)/old,protocol=protocol,partition=partition,n=n,limitations=limitation))
    for protocol,n in [('random',1758),('neighborhood',1759)]:
        d=features[features.protocol==protocol].groupby('schema').mae.mean()
        for schema in ('B','C'):
            add(f'continuation_feature_{schema}',d['A'],d[schema],protocol+'_42 five-fold CV','training validation',n,'Non-nested schema comparison; no independent test')
        d=nested[nested.protocol==protocol].groupby('schema').mae.mean()
        for schema in ('B','C'):
            add(f'continuation_nested_{schema}',d['A'],d[schema],protocol+'_42 nested 3x3','training outer validation',n,'C selected for this extra check after initial feature results; historic reference tuning overlaps')
    for level in (0,10,20,30,40):
        d=robust[robust.mask_pct==level].groupby('variant').mae.mean()
        add(f'continuation_augmentation_{level}pct',d['original'],d['augmentation'],'random_42 five-fold CV','training validation',1758,'One mask seed per fold; clean MAE screen limits adoption')
    pd.concat([previous,pd.DataFrame(rows)],ignore_index=True).to_csv(path,index=False)
    print('Updated computed comparison table.',flush=True)
if __name__=='__main__': main()
