"""Evaluate frozen primary pipelines with controlled missing attributes."""
import argparse
import json
from pathlib import Path

from scripts.evaluate import CAL, OUT as FINAL, audit_split, metrics, digest, save
from scripts.stability import agreement
from scripts.train import OUT as TRAIN
from src.conformal import intervals, verify_identity
from src.explanation import load_engine, explain_fitted
from src.preparation import FEATURES, ROOT, SEEDS, load_sales

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = ROOT / "results/experiments/phase7"
FIG = ROOT / "results/figures/phase7"
LEVELS = (0, 5, 10, 20, 30, 40)
SHAP_LEVELS = (10, 30, 40)
PROTOCOLS = ("random", "neighborhood")
MODELS = ("linear", "forest", "xgb")
RESULTS = ROOT / "results"


def eligible_cells(x):
    eligible = x.notna() & ~x.isin(["", "NA", "Absent"])
    # Preserve explicit zero area/capacity when it encodes no basement or garage.
    eligible["total_bsmt_sf"] &= ~x.total_bsmt_sf.isin(["0", 0])
    for field in ("garage_area", "garage_cars"):
        eligible[field] &= ~x[field].isin(["0", 0])
    return eligible


def masks(eligible, seed):
    positions = np.flatnonzero(eligible.to_numpy().ravel())
    order = np.random.default_rng(seed).permutation(positions)
    for level in LEVELS:
        chosen = np.zeros(eligible.size, dtype=bool)
        chosen[order[:round(len(order) * level / 100)]] = True
        yield level, pd.DataFrame(chosen.reshape(eligible.shape), index=eligible.index,
                                  columns=eligible.columns)


def score(pipe, x, y, q):
    errors = []
    try:
        preds = np.asarray(pipe.predict(x), dtype=float)
    except (ValueError, TypeError, RuntimeError) as exc:
        # Isolate record-level failures while retaining their diagnostic messages.
        print(f"Batch prediction failed ({type(exc).__name__}: {exc}). Checking individual rows.", flush=True)
        preds = np.full(len(x), np.nan)
        for i, order in enumerate(x.index):
            try:
                preds[i] = pipe.predict(x.iloc[[i]])[0]
            except (ValueError, TypeError, RuntimeError) as row_error:
                errors.append(dict(order=order, error=str(row_error)))
    failed = {row["order"] for row in errors}
    valid = np.isfinite(preds)
    errors.extend(dict(order=order, error="Non-finite prediction") for order in x.index[~valid]
                  if order not in failed)
    p, actual = preds[valid], y[valid]
    lo, hi = intervals(p, q)
    frame = pd.DataFrame(dict(actual=actual, predicted=p, error=p-actual,
                              covered=(lo<=actual)&(actual<=hi), lower=lo, upper=hi))
    return dict(**metrics(frame), success=int(valid.sum()), failed=int((~valid).sum())), preds, errors


def run():
    data = load_sales()
    ledger = pd.read_csv(FINAL/"test_predictions.csv", dtype={"order":str})
    stability = json.loads((RESULTS/"experiments/phase6/metadata.json").read_text())
    schema = ROOT/"data/processed/feature_schema.json"
    common = dict(raw=digest(ROOT/"data/raw/AmesHousing.txt"), schema=digest(schema),
                  preparation=digest(ROOT/"src/preparation.py"))
    rows, sensitivity, mask_rows, failures = [], [], [], []
    settings = {}
    for protocol in PROTOCOLS:
        split = f"{protocol}_42"
        path = ROOT/f"data/processed/{split}.csv"
        m = pd.read_csv(path, dtype={"order":str,"pid":str}).set_index("order")
        audit_split(m, data, protocol)
        test = data.loc[m.partition=="test"]
        x, y = test[FEATURES], test.saleprice.to_numpy(float)
        cases = stability["protocols"][protocol]["evaluation_ids"]
        assert set(cases) <= set(test.index) and len(set(cases)) == 20
        eligible = eligible_cells(x)
        total = int(eligible.to_numpy().sum())
        old_missing = int((x.isna() | x.eq("")).to_numpy().sum())
        settings[protocol] = dict(n_test=len(x), eligible=total, natural_missing=old_missing,
                                  evaluation_ids=cases, engines={})
        models = {}
        for family in MODELS:
            folder = TRAIN/split/family
            binding = dict(**common, manifest=digest(path))
            verify_identity(json.loads((folder/"inputs.json").read_text()), binding)
            fit = json.loads((folder/"fit.json").read_text())
            cal = json.loads((CAL/f"{split}_{family}.json").read_text())
            verify_identity(cal, dict(**binding, split=split, model=family, model_sha256=fit["sha256"],
                                      n_cal=int((m.partition=="calibration").sum()), alpha=.1))
            engine = load_engine(family, split)
            assert engine[3]["model_sha256"] == fit["sha256"]
            assert set(engine[3]["background_ids"]) <= set(m.index[m.partition=="train"])
            baseline, prediction, errors = score(engine[0], x, y, float(cal["q_usd"]))
            original = ledger.query("protocol==@protocol and seed==42 and model==@family").set_index("order").loc[x.index]
            np.testing.assert_allclose(prediction, original.predicted, atol=1e-8)
            np.testing.assert_array_equal(y, original.actual)
            assert not errors and test.neighborhood.equals(original.neighborhood)
            base_shap = explain_fitted(x.loc[cases], engine)
            models[family] = engine, float(cal["q_usd"]), baseline, base_shap
            settings[protocol]["engines"][family] = dict(**engine[3], q_usd=cal["q_usd"])
        for seed in SEEDS:
            for level, mask in masks(eligible, seed):
                masked = x.mask(mask, "")
                rr, cc = np.nonzero(mask.to_numpy())
                mask_rows.extend(zip([protocol]*len(rr), [seed]*len(rr), [level]*len(rr),
                                     x.index[rr], np.asarray(FEATURES)[cc]))
                for family, (engine, q, baseline, base_shap) in models.items():
                    key = dict(protocol=protocol, model=family, seed=seed, level=level)
                    result, _, errors = score(engine[0], masked, y, q)
                    failures.extend(dict(**key, **error) for error in errors)
                    rows.append(dict(**key, **result, attempted=len(x), masked_cells=len(rr),
                                     achieved_pct=100*len(rr)/total,
                                     total_missing_pct=100*(len(rr)+old_missing)/x.size,
                                     delta_mae=result["mae"]-baseline["mae"]))
                    if level in SHAP_LEVELS:
                        pred, _, contrib, _ = explain_fitted(masked.loc[cases], engine)
                        for i, order in enumerate(cases):
                            comparison = agreement(base_shap[2][i], contrib[i])
                            sensitivity.append(dict(**key, order=order, neighborhood=test.at[order,"neighborhood"],
                                                    masked_attributes=int(mask.loc[order].sum()),
                                                    price_change_usd=pred[i]-base_shap[0][i], **comparison,
                                                    sign_change=1-comparison["sign_agreement"]))
            print(protocol, "mask seed", seed, "complete", flush=True)
    pd.DataFrame(rows).to_csv(OUT/"robustness.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(OUT/"shap_sensitivity.csv", index=False)
    pd.DataFrame(mask_rows, columns=["protocol","seed","level","order","feature"]).to_csv(OUT/"masks.csv", index=False)
    pd.DataFrame(failures, columns=["protocol","model","seed","level","order","error"]).to_csv(
        OUT/"prediction_failures.csv", index=False)
    save(OUT/"configuration.json", dict(mask_seeds=SEEDS, levels=LEVELS, shap_levels=SHAP_LEVELS,
         mechanism="Nested uniform sampling without replacement over eligible raw cells",
         primary_split_seed=42, shap_settings=settings))


def summarize():
    robust = pd.read_csv(OUT/"robustness.csv")
    shap = pd.read_csv(OUT/"shap_sensitivity.csv")
    keys = ["protocol","model","level"]
    fields = ["mae","rmse","r2","bias","coverage","mean_width","delta_mae","achieved_pct",
              "total_missing_pct","success","failed"]
    stats = robust.groupby(keys)[fields].agg(["mean","std"])
    stats.columns = ["_".join(c) for c in stats.columns]
    stats.reset_index().to_csv(OUT/"robustness_summary.csv", index=False)
    shap["absolute_price_change_usd"] = shap.price_change_usd.abs()
    cols = ["jaccard","spearman","magnitude_change_usd","sign_change","absolute_price_change_usd"]
    stats_shap = shap.groupby(keys+["seed"])[cols].mean().groupby(level=keys).agg(["mean","std"])
    stats_shap.columns = ["_".join(c) for c in stats_shap.columns]
    stats_shap.reset_index().to_csv(OUT/"shap_sensitivity_summary.csv", index=False)

    def plot(name, field, label, source, title):
        fig, axes = plt.subplots(1,2,figsize=(11,4),sharey=True)
        for ax, protocol in zip(axes, PROTOCOLS):
            for model, g in source.loc[protocol].groupby(level="model"):
                ax.errorbar(g.index.get_level_values("level"),g[field+"_mean"],
                            yerr=g[field+"_std"],marker="o",capsize=2,label=model)
            if field == "coverage":
                ax.axhline(.9, ls="--", c="gray", label="90% nominal")
            ax.set(title=protocol, xlabel="Target masked eligible cells (%)")
        axes[0].set_ylabel(label)
        axes[1].legend()
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(FIG/f"{name}.png",dpi=140)
        plt.close(fig)

    for field,label in dict(mae="MAE (USD)",rmse="RMSE (USD)",r2="R²",coverage="Empirical coverage",
                            delta_mae="Change in MAE (USD)").items():
        plot(field,field,label,stats,"Random n=586 · neighbourhood n=579 · mean ± seed SD (3 masks)")
    for field,label in dict(jaccard="Top-five Jaccard",spearman="Spearman rank correlation",
                            sign_change="Meaningful sign-change fraction",
                            magnitude_change_usd="Mean magnitude change (USD)",
                            absolute_price_change_usd="Mean absolute price shift (USD)").items():
        plot("shap_"+field,field,label,stats_shap,"20 fixed properties per protocol · mean ± seed SD (3 masks)")
    stable = pd.read_csv(RESULTS/"experiments/phase6/stability_summary.csv").set_index("protocol")
    masked = stats_shap.xs(("xgb",40),level=("model","level"))
    compare = pd.concat([stable.jaccard_mean.rename("Refit with same inputs"),
                         masked.jaccard_mean.rename("40% mask with fixed model")],axis=1)
    ax = compare.plot.bar(rot=0,ylabel="Mean top-five Jaccard",ylim=(0,1),
                          title="Same 20 test properties per protocol")
    ax.figure.tight_layout()
    ax.figure.savefig(FIG/"stability_comparison.png",dpi=140)
    plt.close(ax.figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries-only", action="store_true", help="Rebuild charts from completed experiment CSVs")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if not args.summaries_only:
        run()
    summarize()
