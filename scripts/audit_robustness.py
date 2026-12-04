"""Training-fold-only comparison of numeric missing indicators."""
import json
import time
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from scripts.audit_verify import OUT
from scripts.robustness import eligible_cells, masks
from scripts.train import estimator
from src.preparation import ROOT, FEATURES, load_sales, preprocessing
from sklearn.metrics import mean_absolute_error

def main():
    data=load_sales(); manifest=pd.read_csv(ROOT/'data/processed/random_42.csv',dtype={'order':str}).set_index('order')
    tr=manifest[manifest.partition=='train']; x=data.loc[tr.index,FEATURES]; y=data.loc[tr.index,'saleprice'].astype(float)
    params=json.loads((ROOT/'results/experiments/phase3/random_42/xgb/fit.json').read_text())['best']['params']; rows=[]
    for fold in range(5):
        valid=tr.validation_fold.astype(int)==fold; xv=x.loc[valid]; yv=y.loc[valid]; patterns=list(masks(eligible_cells(xv),913+fold))
        for variant in ('original','numeric_indicators'):
            prep=preprocessing()
            if variant=='numeric_indicators':
                prep.named_steps['columns'].transformers[0][1].named_steps['median'].set_params(add_indicator=True)
            pipe=Pipeline([('preprocessing',prep),('model',estimator('xgb',42,params))]); start=time.perf_counter(); pipe.fit(x.loc[~valid],y.loc[~valid])
            for level,mask in patterns:
                if level==5: continue
                p=pipe.predict(xv.mask(mask,'')); rows.append(dict(fold=fold,variant=variant,mask_pct=level,n=len(yv),mae=mean_absolute_error(yv,p),fit_seconds=time.perf_counter()-start))
            pd.DataFrame(rows).to_csv(OUT/'robustness_comparison.csv',index=False)
            print(f'COMPLETE random_42 seed=42 fold={fold+1}/5 variant={variant} elapsed={time.perf_counter()-start:.2f}s',flush=True)
if __name__=='__main__': main()
