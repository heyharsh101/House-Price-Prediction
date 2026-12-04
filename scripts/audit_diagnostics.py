"""Retrospective error, interval and explanation verification; no fitting."""
import os
os.environ.setdefault('MPLCONFIGDIR',os.path.abspath('.venv/matplotlib-cache'))
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.preparation import ROOT, FEATURES, load_sales
from src.explanation import explain_batch
from scripts.audit_continuation import OUT, score

def main():
    data=load_sales(); ledger=pd.read_csv(ROOT/'results/metrics/phase4/test_predictions.csv',dtype={'order':str}); intervals=[]
    for key,g in ledger.groupby(['protocol','seed','model']):
        y=g.actual.to_numpy(); upper=g.upper.to_numpy(); old=g.lower.to_numpy(); new=np.maximum(old,0)
        intervals.append(dict(protocol=key[0],seed=key[1],model=key[2],n=len(g),negative_lower=int(np.sum(old<0)),old_coverage=float(np.mean((old<=y)&(y<=upper))),clipped_coverage=float(np.mean((new<=y)&(y<=upper))),old_mean_width=float(np.mean(upper-old)),clipped_mean_width=float(np.mean(upper-new))))
    pd.DataFrame(intervals).to_csv(OUT/'interval_clipping_all.csv',index=False)
    prior=pd.read_csv(OUT/'subgroup_error_analysis.csv'); prior=prior[prior.dimension!='age_at_sale_retrospective']; rows=[]
    for protocol in ('random','neighborhood'):
        m=pd.read_csv(ROOT/f'data/processed/{protocol}_42.csv',dtype={'order':str}).set_index('order'); tr=data.loc[m.partition=='train']; te=data.loc[m.partition=='test'].copy()
        p=ledger[(ledger.protocol==protocol)&(ledger.seed==42)&(ledger.model=='xgb')].set_index('order').loc[te.index]
        age=pd.to_numeric(te.yr_sold)-pd.to_numeric(te.year_built); train_age=pd.to_numeric(tr.yr_sold)-pd.to_numeric(tr.year_built); cuts=train_age.quantile([.33,.67]).to_numpy()
        te['age_band']=pd.cut(age,[-np.inf,*cuts,np.inf],labels=['younger','middle','older']); te['actual']=p.actual; te['predicted']=p.predicted
        for label,g in te.groupby('age_band',observed=True):
            rows.append(dict(split=f'{protocol}_42',dimension='age_at_sale_retrospective',group=str(label),small_sample=len(g)<20,median_ae=float(np.median(np.abs(g.predicted-g.actual))),**score(g.actual,g.predicted)))
    pd.concat([prior,pd.DataFrame(rows)],ignore_index=True).to_csv(OUT/'subgroup_error_analysis.csv',index=False)
    chronology=data.loc[['851','1703','2181','2182','2261'],['pid','year_built','year_remod_add','garage_yr_blt','yr_sold','mo_sold','saleprice']]
    chronology.to_csv(OUT/'chronology_flagged_records.csv')
    large=ledger[(ledger.order=='1638')&(ledger.model=='xgb')]; large.to_csv(OUT/'property_1638_predictions.csv',index=False)
    m=pd.read_csv(ROOT/'data/processed/random_42.csv',dtype={'order':str}).set_index('order'); sample=data.loc[m.partition=='test',FEATURES].sample(100,random_state=2024)
    variants={'clean':sample,'missing':sample.assign(gr_liv_area='',kitchen_qual=''),'unseen':sample.assign(neighborhood='__UNSEEN_AUDIT__')}; outputs={}
    for name,x in variants.items():
        p,base,values,meta=explain_batch(x); delta=np.abs(base+values.sum(axis=1)-p); tol=.05+2e-6*np.abs(p)
        assert np.all(delta<=tol) and set(meta['background_ids']).issubset(set(m.index[m.partition=='train']))
        outputs[name]=dict(n=len(x),max_additivity_error=float(delta.max()),max_tolerance_fraction=float((delta/tol).max()),positive_count=int((values>0).sum()),negative_count=int((values<0).sum()),background_training_only=True)
        print(f'SHAP {name} n={len(x)} max_error={delta.max():.4f}',flush=True)
    metadata=json.loads((ROOT/'results/experiments/phase5/metadata.json').read_text()); x=data.loc[metadata['evaluation_ids'],FEATURES]
    _,_,values,_=explain_batch(x); calculated=pd.Series(np.abs(values).mean(axis=0),index=FEATURES); saved=pd.read_csv(ROOT/'results/experiments/phase5/global_importance.csv').query("model=='xgb'").set_index('feature').mean_abs_shap
    outputs['global_importance']={'n':len(x),'max_absolute_difference':float((calculated-saved).abs().max())}; assert np.allclose(calculated.loc[saved.index],saved,atol=.01,rtol=1e-6)
    (OUT/'shap_broader_verification.json').write_text(json.dumps(outputs,indent=2),encoding='utf-8')
    lc=pd.read_csv(OUT/'learning_curves.csv').groupby('fraction')[['train_mae','validation_mae']].mean(); ax=lc.plot(marker='o',ylabel='Mean MAE (USD)',xlabel='Fraction of fold training data',title='Training-only learning curve'); ax.figure.tight_layout(); ax.figure.savefig(OUT/'learning_curve.png',dpi=140); plt.close(ax.figure)
    print('Diagnostics saved, including all interval counts, ages and chronology.',flush=True)
if __name__=='__main__': main()
