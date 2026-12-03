"""Evaluate frozen Phase 3 models. Run python -m scripts.evaluate."""
import json
import os

from scripts.train import OUT as TRAINING, digest, save
from src.preparation import FEATURES, ROOT, SEEDS, load_sales
from src.conformal import calibrate, intervals, verify_identity

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/matplotlib-cache"))
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

OUT = ROOT / "results/metrics/phase4"
FIG = ROOT / "results/figures/phase4"
CAL = ROOT / "artifacts/phase4"
KEY = ["protocol", "seed", "model"]


def audit_split(m, data, protocol):
    if not m.index.equals(data.index) or not m.index.is_unique or not m.pid.equals(data.pid):
        raise ValueError("Manifest transaction identity mismatch")
    if not m.neighborhood.equals(data.neighborhood) or set(m.partition) != {"train","calibration","test"}:
        raise ValueError("Invalid partitions or neighbourhoods")
    for key in ["pid"] + (["neighborhood"] if protocol == "neighborhood" else []):
        if m.groupby(key).partition.nunique().max() != 1:
            raise ValueError(f"Partition overlap in {key}")


def evaluate(data, manifest, path, protocol, seed, family):
    split = f"{protocol}_{seed}"
    folder = TRAINING / split / family
    fit = json.loads((folder/"fit.json").read_text())
    inputs = json.loads((folder/"inputs.json").read_text())
    source = ROOT / fit["artifact"]
    identity = dict(raw=digest(ROOT/"data/raw/AmesHousing.txt"), manifest=digest(path),
                    preparation=digest(ROOT/"src/preparation.py"), schema=digest(ROOT/"data/processed/feature_schema.json"))
    verify_identity(inputs, identity)
    verify_identity(fit, dict(sha256=digest(source), split=split, family=family))
    pipe = joblib.load(source)
    cal = data.loc[manifest.partition == "calibration"]
    test = data.loc[manifest.partition == "test"]
    k, q = calibrate(cal.saleprice.astype(float), pipe.predict(cal[FEATURES]))
    binding = dict(**identity, model_sha256=fit["sha256"], split=split, model=family)
    metadata = dict(**binding, artifact=fit["artifact"], alpha=.1, n_cal=len(cal), k=k,
                    q_usd=q if np.isfinite(q) else "Infinity", bounds="prediction +/- q, unclipped")
    cal_path = CAL / f"{split}_{family}.json"
    save(cal_path, metadata)
    stored = json.loads(cal_path.read_text())
    verify_identity(stored, binding)
    p = pipe.predict(test[FEATURES]).astype(float)
    lo, hi = intervals(p, float(stored["q_usd"]))
    y = test.saleprice.to_numpy(float)
    return pd.DataFrame(dict(protocol=protocol, seed=seed, model=family, order=test.index,
                             pid=test.pid.to_numpy(), neighborhood=test.neighborhood.to_numpy(),
                             actual=y, predicted=p, lower=lo, upper=hi, error=p-y,
                             covered=(lo<=y)&(y<=hi)))


def metrics(g):
    return dict(n=len(g), mae=g.error.abs().mean(), rmse=np.sqrt(np.mean(g.error**2)),
                r2=r2_score(g.actual,g.predicted) if g.actual.nunique()>1 else np.nan,
                bias=g.error.mean(), coverage=g.covered.mean(), mean_width=(g.upper-g.lower).mean(),
                negative_predictions=int((g.predicted<0).sum()), negative_lower=int((g.lower<0).sum()))


def summarize(frame, keys):
    return pd.DataFrame([dict(zip(keys, labels), **metrics(g)) for labels,g in frame.groupby(keys)])


def figures(scores, predictions):
    def finish(name):
        plt.tight_layout()
        plt.savefig(FIG / f"{name}.png", dpi=150)
        plt.close()
    for col,label in dict(mae="MAE (USD)",rmse="RMSE (USD)",r2="R²",coverage="Coverage fraction",
                          mean_width="Mean interval width (USD)").items():
        ax = scores.pivot(index=["protocol","seed"],columns="model",values=col).plot.bar(figsize=(9,5),rot=20)
        ax.set_ylabel(label)
        ax.set_xlabel("Protocol and split seed")
        if col == "coverage":
            ax.axhline(.9,color="black",ls="--",label="90% target")
            ax.legend()
        finish(col)
    for protocol, g in scores[scores.model=="xgb"].groupby("protocol"):
        plt.plot(g.seed.astype(str),g.mae,marker="o",label=protocol)
    plt.xlabel("Split seed")
    plt.ylabel("Frozen XGBoost test MAE (USD)")
    plt.legend()
    finish("protocol_comparison")
    g = predictions.query("protocol=='random' and seed==42 and model=='xgb'")
    plt.scatter(g.actual,g.predicted,s=12,alpha=.5)
    ends = [min(g.actual.min(),g.predicted.min()),max(g.actual.max(),g.predicted.max())]
    plt.plot(ends,ends,"k--")
    plt.xlabel("Actual sale price (USD)")
    plt.ylabel("Predicted sale price (USD)")
    plt.title("Deployment pipeline · random test, seed 42")
    finish("actual_predicted")
    plt.hist(-g.error,bins=40)
    plt.xlabel("Actual minus predicted sale price (USD)")
    plt.ylabel("Test sales")
    plt.title("Deployment pipeline · random test, seed 42")
    finish("residuals")
    ex = g.iloc[:20]
    plt.errorbar(range(20),ex.predicted,yerr=ex.upper-ex.predicted,fmt=".",label="Prediction and 90% interval")
    plt.scatter(range(20),ex.actual,marker="x",label="Observed price")
    plt.xticks(range(20),ex.order,rotation=60)
    plt.xlabel("Transaction order (first 20 primary random test sales)")
    plt.ylabel("Sale price (USD)")
    plt.legend()
    finish("interval_examples")


def main():
    for folder in (OUT, FIG, CAL):
        folder.mkdir(parents=True,exist_ok=True)
    data = load_sales()
    frames = []
    for protocol in ("random","neighborhood"):
        for seed in SEEDS:
            path = ROOT / f"data/processed/{protocol}_{seed}.csv"
            m = pd.read_csv(path,dtype={"pid":str,"order":str}).set_index("order")
            audit_split(m,data,protocol)
            for family in ("linear","forest","xgb"):
                frames.append(evaluate(data,m,path,protocol,seed,family))
    pred = pd.concat(frames,ignore_index=True)
    scores = summarize(pred,KEY)
    neighborhoods = summarize(pred,KEY+["neighborhood"])
    neighborhoods["small_sample"] = neighborhoods.n < 20
    pred.to_csv(OUT/"test_predictions.csv",index=False)
    scores.to_csv(OUT/"model_comparison.csv",index=False)
    scores[KEY+["n","coverage","mean_width","negative_lower"]].to_csv(OUT/"interval_metrics.csv",index=False)
    neighborhoods.to_csv(OUT/"neighborhood_metrics.csv",index=False)
    summary = scores.groupby(["protocol","model"])[["n","mae","rmse","r2","bias","coverage","mean_width"]].agg(["mean","std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.to_csv(OUT/"cross_split_summary.csv")
    figures(scores,pred)
    print(scores.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
