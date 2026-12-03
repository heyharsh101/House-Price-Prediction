"""Run from repository root with python -m scripts.prepare."""
import json
import os

from src.preparation import CAT, FEATURES, NUM, ROOT, SEEDS, load_sales, partition, preprocessing, property_frame

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/matplotlib-cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import GroupKFold, KFold

OUT = ROOT / "data/processed"
RESULT = ROOT / "results/experiments"
FIG = ROOT / "results/figures"


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def diagnostics(data):
    features = property_frame(data)
    year = data.yr_sold.astype(int)
    flags = {
        "construction_after_sale": features.year_built > year,
        "remodel_after_sale": features.year_remod_add > year,
        "remodel_before_construction": features.year_remod_add < features.year_built,
        "garage_year_after_sale": pd.to_numeric(data.garage_yr_blt, errors="coerce") > year,
        "large_living_area_over_4000_sqft": features.gr_liv_area > 4000,
        "negative_selected_measurement": (features[list(NUM)] < 0).any(axis=1),
        "invalid_quality_or_condition": ~(features.overall_qual.between(1, 10) &
                                          features.overall_cond.between(1, 10)),
    }
    audit = dict(shape=[len(data), len(data.columns)+1], repeated_pid=int(data.pid.duplicated().sum()),
                 duplicate_transactions=int(data.drop(columns="pid").duplicated().sum()),
                 exclusions=[], flagged_orders={k: data.index[v].tolist() for k,v in flags.items()})
    save_json(RESULT / "audit.json", audit)
    inventory = pd.DataFrame({"blank": data.eq("").sum(), "literal_NA": data.eq("NA").sum()})
    inventory["role"] = "omitted for compact pre-sale form"
    inventory.loc[FEATURES, "role"] = "property input"
    inventory.loc["pid","role"] = "parcel identifier"
    inventory.loc["saleprice","role"] = "target USD"
    inventory.loc[["sale_type","sale_condition","yr_sold","mo_sold"],"role"] = "transaction information"
    inventory.loc["order"] = [0, 0, "row identifier"]
    inventory.to_csv(RESULT / "field_audit.csv")


def eda(data):
    x = property_frame(data)
    y = data.saleprice.astype(int).rename("saleprice")
    frame = x.join(y)
    frame.describe(include="all").to_csv(RESULT / "training_summary.csv")
    frame.groupby("neighborhood").saleprice.describe().to_csv(RESULT / "neighborhood_summary.csv")
    missing = pd.DataFrame({"unknown": data.eq("").sum(), "absence_code": data.eq("NA").sum()})
    missing.to_csv(RESULT / "training_missing.csv")

    def save(name):
        plt.tight_layout()
        plt.savefig(FIG / (name + ".png"), dpi=125)
        plt.close()

    y.plot.hist(bins=40, xlabel="Sale price (USD)", title="Training sales")
    save("sale_prices")
    missing.loc[missing.sum(axis=1)>0].plot.barh(figsize=(8,8), xlabel="Training records")
    save("missingness")
    plt.figure(figsize=(11,9))
    sns.heatmap(frame.select_dtypes("number").corr(), cmap="vlag", center=0, vmin=-1, vmax=1)
    save("correlations")
    frame.plot.scatter(x="gr_liv_area", y="saleprice", alpha=.35, xlabel="Living area (sq ft)", ylabel="Sale price (USD)")
    save("living_area_price")
    sns.boxplot(data=frame, x="overall_qual", y="saleprice").set_ylabel("Sale price (USD)")
    save("quality_price")
    x.neighborhood.value_counts().sort_values().plot.barh(figsize=(7,8), xlabel="Training sales")
    save("neighborhood_counts")
    plt.figure(figsize=(8,9))
    sns.boxplot(data=frame, y="neighborhood", x="saleprice").set_xlabel("Sale price (USD)")
    save("neighborhood_prices")
    x[list(NUM)].hist(figsize=(13,10), bins=25)
    save("feature_distributions")

    schema = {}
    for name in FEATURES:
        spec = dict(type="numeric" if name in NUM else "categorical", unit=NUM.get(name, "category"),
                    missing="Unknown input; training median" if name in NUM else "Unknown category token")
        if name in NUM:
            spec["training_range"] = [x[name].min(), x[name].max()]
        else:
            spec["training_categories"] = sorted(x[name].dropna().unique())
        if name == "garage_type":
            spec["absence"] = "Raw NA or form value Absent means no garage"
        schema[name] = spec
    save_json(OUT / "feature_schema.json", schema)


def main():
    data = load_sales()
    diagnostics(data)
    counts = []
    for protocol in ("random", "neighborhood"):
        for seed in SEEDS:
            manifest = data[["pid","neighborhood"]].copy()
            manifest["partition"] = partition(data, protocol, seed)
            train = data.loc[manifest.partition == "train"]
            folds = GroupKFold(5) if protocol == "neighborhood" else KFold(5, shuffle=True, random_state=seed)
            groups = train.neighborhood if protocol == "neighborhood" else None
            if protocol == "random" and train.pid.duplicated().any():
                folds, groups = GroupKFold(5), train.pid
            manifest["validation_fold"] = pd.Series(pd.NA, index=data.index, dtype="Int64")
            for fold, (_, valid) in enumerate(folds.split(train, groups=groups)):
                manifest.loc[train.index[valid], "validation_fold"] = fold
            manifest.to_csv(OUT / f"{protocol}_{seed}.csv")
            for part, rows in manifest.groupby("partition"):
                counts.append([protocol, seed, part, len(rows), rows.neighborhood.nunique()])
            if seed == 42 and protocol == "random":
                primary = train
    summary = pd.DataFrame(counts, columns=["protocol","seed","partition","sales","neighborhoods"])
    summary.to_csv(RESULT / "split_counts.csv", index=False)
    eda(primary)
    for linear in (False, True):
        pipe = preprocessing(linear)
        transformed = pipe.fit_transform(primary[FEATURES])
        print("Scaled" if linear else "Unscaled", transformed.shape)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
