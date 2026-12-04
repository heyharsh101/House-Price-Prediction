"""Generate frozen-model global and local explanation outputs."""
import json
import os
from src.preparation import ROOT, FEATURES, load_sales, property_frame
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/".venv/matplotlib-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from src.explanation import explain_batch, explain_property

OUT = ROOT/"results/experiments/phase5"
FIG = ROOT/"results/figures/phase5"


def figure(name):
    plt.tight_layout()
    plt.savefig(FIG/f"{name}.png", dpi=140,bbox_inches="tight")
    plt.close("all")


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    FIG.mkdir(exist_ok=True,parents=True)
    data = load_sales()
    ledger = pd.read_csv(ROOT/"results/metrics/phase4/test_predictions.csv",dtype={"order":str})
    primary = ledger.query("protocol=='random' and seed==42 and model=='xgb'").set_index("order")
    held = ledger.query("protocol=='neighborhood' and seed==42 and model=='xgb'").set_index("order")
    ids = primary.sample(150, random_state=42).index
    x = data.loc[ids,FEATURES]
    metadata = dict(evaluation_ids=ids.tolist(), aggregation="Sum signed terms within each source field for each property, then average absolute grouped values across properties.", engines={})
    global_rows, local_rows = [], []
    for family in ("linear","forest","xgb"):
        pred, base, values, meta = explain_batch(x,family)
        meta = dict(meta, max_additivity_error_usd=float(np.max(abs(pred-base-values.sum(axis=1)))))
        metadata["engines"][family] = meta
        importance = pd.Series(abs(values).mean(axis=0),index=FEATURES).sort_values(ascending=False)
        global_rows.extend(dict(model=family,feature=f,mean_abs_shap=v) for f,v in importance.items())
        importance.sort_values().plot.barh(figsize=(7,7),xlabel="Mean absolute grouped SHAP (USD)",title=family)
        figure(f"{family}_importance")
        # A monochrome dot distribution supports nominal as well as numeric fields.
        rng = np.random.default_rng(42)
        for j,f in enumerate(importance.index[::-1]):
            plt.scatter(values[:,FEATURES.index(f)],j+rng.uniform(-.23,.23,len(x)),s=6,alpha=.5)
        plt.yticks(range(len(FEATURES)),importance.index[::-1])
        plt.axvline(0,color="grey",lw=.8)
        plt.xlabel("Signed grouped SHAP contribution (USD)")
        plt.title(f"{family} · 150 test properties")
        figure(f"{family}_summary")
        if family=="xgb":
            for f in ("overall_qual","gr_liv_area"):
                plt.scatter(property_frame(x)[f],values[:,FEATURES.index(f)],s=12,alpha=.6)
                plt.xlabel(f)
                plt.ylabel("Grouped SHAP contribution (USD)")
                figure(f"dependence_{f}")
    errors = primary.error.abs()
    cases = [("representative",primary,(primary.actual-primary.actual.median()).abs().idxmin()),
             ("low_error",primary,errors.idxmin()),("high_error",primary,errors.idxmax()),
             ("unseen",held,(held.actual-held.actual.median()).abs().idxmin())]
    for case, frame, order in cases:
        split = "neighborhood_42" if case=="unseen" else "random_42"
        record = data.loc[order,FEATURES].to_dict()
        local = explain_property(record,"xgb",split)
        np.testing.assert_allclose(local["predicted"],frame.at[order,"predicted"],atol=.01)
        metadata["engines"][split+"_xgb"] = local["metadata"]
        contributions = local["contributions"]
        for f,v in contributions.items():
            local_rows.append(dict(case=case,order=order,split=split,neighborhood=record["neighborhood"],
                                   actual=frame.at[order,"actual"],predicted=local["predicted"],
                                   base=local["base"],feature=f,raw_value=record[f],shap_usd=v))
        exp = shap.Explanation(values=np.array(list(contributions.values())),base_values=local["base"],
                               feature_names=list(contributions))
        shap.plots.waterfall(exp,max_display=12,show=False)
        plt.title(f"{case} · transaction {order}")
        figure("waterfall_"+case)
    pd.DataFrame(global_rows).to_csv(OUT/"global_importance.csv",index=False)
    pd.DataFrame(local_rows).to_csv(OUT/"local_explanations.csv",index=False)
    (OUT/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
