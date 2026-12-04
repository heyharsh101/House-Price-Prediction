"""Repeated fitting on fixed primary partitions. Run python -m scripts.stability."""
import json
import os
import time
from itertools import combinations

from scripts.train import OUT as PHASE3, digest, save
from src.preparation import ROOT, FEATURES, SEEDS, load_sales
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/matplotlib-cache"))
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from src.explanation import fitted_engine, explain_fitted

OUT = ROOT/"results/experiments/phase6"
FIG = ROOT/"results/figures/phase6"
ART = ROOT/"artifacts/phase6"


def agreement(a, b):
    a, b = np.asarray(a), np.asarray(b)
    x, y = abs(a), abs(b)
    left = set(np.argsort(-x, kind="stable")[:5])
    right = set(np.argsort(-y, kind="stable")[:5])
    sa = np.where(x >= 100, np.sign(a), 0)
    sb = np.where(y >= 100, np.sign(b), 0)
    eligible = (sa != 0) | (sb != 0)
    return dict(jaccard=len(left & right)/len(left | right),
                spearman=float(spearmanr(x,y).statistic) if np.ptp(x) and np.ptp(y) else np.nan,
                sign_agreement=(sa[eligible]==sb[eligible]).mean() if eligible.any() else np.nan,
                sign_eligible=int(eligible.sum()), magnitude_change_usd=abs(x-y).mean())


def checkpoint(frozen, sample, data, seed, name, signature):
    path = ART/f"{name}.joblib"
    info = ART/f"{name}.json"
    if info.exists():
        state = json.loads(info.read_text())
        if state["signature"] != signature or state["sha256"] != digest(path):
            raise ValueError(f"Checkpoint mismatch for {name}")
        return joblib.load(path), state
    model = clone(frozen).set_params(model__random_state=seed)
    start = time.perf_counter()
    model.fit(data.loc[sample,FEATURES], data.loc[sample,"saleprice"].astype(float))
    seconds = time.perf_counter()-start
    tmp = path.with_suffix(".tmp")
    joblib.dump(model,tmp,compress=3)
    tmp.replace(path)
    state = dict(signature=signature,sha256=digest(path),fit_seconds=seconds)
    save(info,state)
    return model,state


def main():
    start = time.perf_counter()
    for path in (ART,OUT,FIG):
        path.mkdir(parents=True,exist_ok=True)
    data = load_sales()
    selected = json.loads((PHASE3/"selection.json").read_text())["winners"]
    comparisons, contributions, predictions = [], [], []
    metadata = {}
    for protocol in ("random","neighborhood"):
        split = f"{protocol}_42"
        path = ROOT/f"data/processed/{split}.csv"
        manifest = pd.read_csv(path,dtype={"order":str,"pid":str}).set_index("order")
        assert manifest.index.equals(data.index) and manifest.pid.equals(data.pid) and data.pid.is_unique
        assert manifest.neighborhood.equals(data.neighborhood)
        if protocol=="neighborhood":
            assert manifest.groupby("neighborhood").partition.nunique().max()==1
        winner = ROOT/selected[split]
        family = winner.stem.split("_")[-1]
        fit = json.loads((PHASE3/split/family/"fit.json").read_text())
        inputs = json.loads((PHASE3/split/family/"inputs.json").read_text())
        assert fit["sha256"]==digest(winner) and inputs["manifest"]==digest(path)
        frozen = joblib.load(winner)
        train = manifest.query("partition=='train'")
        cases = manifest.query("partition=='test'").sample(20,random_state=614).index.tolist()
        samples = {seed:train.sample(frac=.8,random_state=seed).index.tolist() for seed in SEEDS}
        common = sorted(set.intersection(*(set(s) for s in samples.values())))
        bg = pd.Series(common).sample(64,random_state=615).tolist()
        metadata[protocol] = dict(split=split,winner=str(winner.relative_to(ROOT)),locked=fit["best"]["params"],
                                  evaluation_ids=cases,intersection_size=len(common),repeats={})
        values = {}
        for seed, sample in samples.items():
            name = f"{split}_repeat_{seed}"
            signature = dict(seed=seed,train_ids=sample,parent=fit["sha256"],manifest=digest(path),
                             raw=inputs["raw"],preprocessing=digest(ROOT/"src/preparation.py"))
            pipe,state = checkpoint(frozen,sample,data,seed,name,signature)
            engine = fitted_engine(pipe,family,split,state["sha256"],data.loc[bg,FEATURES])
            pred,base,grouped,meta = explain_fitted(data.loc[cases,FEATURES],engine)
            values[seed] = grouped
            metadata[protocol]["repeats"][seed] = dict(checkpoint=name,fit_seconds=state["fit_seconds"],
                train_ids=sample,shap=meta,max_reconstruction_error=float(abs(pred-base-grouped.sum(axis=1)).max()))
            for i,order in enumerate(cases):
                predictions.append(dict(protocol=protocol,order=order,seed=seed,prediction=pred[i],base=base[i]))
                contributions.extend(dict(protocol=protocol,order=order,seed=seed,feature=f,shap_usd=v)
                                     for f,v in zip(FEATURES,grouped[i],strict=True))
            print(name,len(sample),"training sales",round(state["fit_seconds"],2),"seconds",flush=True)
        for i,order in enumerate(cases):
            for a,b in combinations(SEEDS,2):
                comparisons.append(dict(protocol=protocol,order=order,seed_a=a,seed_b=b,
                                        **agreement(values[a][i],values[b][i])))
        assert digest(winner)==fit["sha256"]
    pairs = pd.DataFrame(comparisons)
    pred = pd.DataFrame(predictions)
    contrib = pd.DataFrame(contributions)
    keys = ["protocol","order"]
    metrics = ["jaccard","spearman","sign_agreement","magnitude_change_usd"]
    properties = pairs.groupby(keys)[metrics].mean()
    prices = pred.groupby(keys).prediction
    properties["prediction_sd_usd"] = prices.std()
    properties["prediction_range_usd"] = prices.max()-prices.min()
    summary = properties.groupby(level="protocol").agg(["mean","std","min","max","count"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(OUT/"stability_summary.csv")
    pairs.to_csv(OUT/"explanation_stability.csv",index=False)
    properties.to_csv(OUT/"per_property.csv")
    pred.to_csv(OUT/"predictions.csv",index=False)
    contrib.to_csv(OUT/"contributions.csv",index=False)
    for protocol,g in properties.groupby(level="protocol"):
        view = g.droplevel("protocol")
        ax = view[["jaccard","spearman"]].plot.bar(figsize=(10,4),title=f"{protocol} · mean pairwise ranking agreement")
        ax.set_xlabel("Fixed test transaction")
        ax.set_ylabel("Agreement")
        plt.tight_layout()
        plt.savefig(FIG/f"{protocol}_ranking.png",dpi=140)
        plt.close()
    dispersion = contrib.assign(magnitude=contrib.shap_usd.abs()).groupby(keys+["feature"]).magnitude.std()
    dispersion.groupby(["protocol","feature"]).mean().unstack("protocol").sort_values("random").plot.barh(
        figsize=(8,7),xlabel="Mean within-property sample SD of SHAP magnitude (USD)")
    plt.tight_layout()
    plt.savefig(FIG/"contribution_variation.png",dpi=140)
    plt.close()
    save(OUT/"metadata.json",dict(protocols=metadata,elapsed_seconds=time.perf_counter()-start,
                                undefined_spearman=int(pairs.spearman.isna().sum())))
    print(properties.groupby(level="protocol").mean().to_string())


if __name__=="__main__":
    main()
