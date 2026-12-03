"""Fit and checkpoint the Phase 3 training-only comparisons."""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.preparation import FEATURES, ROOT, SEEDS, preprocessing, load_sales

OUT = ROOT / "results/experiments/phase3"
MODELS = ROOT / "artifacts/phase3"
RF = dict(n_estimators=[150, 225, 350, 500], max_depth=[8, 14, None],
          min_samples_split=[2, 5, 10], min_samples_leaf=[1, 2, 4], max_features=[.5, .75, 1.])
XGB = dict(n_estimators=[150, 300, 450, 600], max_depth=[2, 3, 4, 5, 6],
           learning_rate=[.025, .05, .08], subsample=[.75, .9, 1.], colsample_bytree=[.7, .9, 1.],
           min_child_weight=[1, 3, 6], reg_alpha=[0., .5, 2.], reg_lambda=[1., 4., 10.])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def configs(family, seed):
    if family in ("median", "linear"):
        return [{}]
    return list(ParameterSampler(RF if family == "forest" else XGB,
                                 n_iter=12 if seed == 42 else 3, random_state=237))


def estimator(family, seed, params):
    if family == "median":
        return DummyRegressor(strategy="median")
    if family == "linear":
        return LinearRegression(tol=1e-10)
    if family == "forest":
        return RandomForestRegressor(random_state=seed, n_jobs=2, **params)
    return XGBRegressor(random_state=seed, n_jobs=2, objective="reg:squarederror",
                        tree_method="hist", device="cpu", **params)


def metrics(y, pred):
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite predictions")
    return dict(mae=mean_absolute_error(y, pred), rmse=root_mean_squared_error(y, pred),
                r2=r2_score(y, pred), min_prediction=float(np.min(pred)))


def train_family(split, family, seed, x, y, folds, signature):
    folder = OUT / split / family
    folder.mkdir(parents=True, exist_ok=True)
    keyfile = folder / "inputs.json"
    if keyfile.exists() and json.loads(keyfile.read_text()) != signature:
        raise ValueError(f"Stale checkpoint inputs in {folder}")
    save(keyfile, signature)
    modelpath = MODELS / f"{split}_{family}.joblib"
    meta = folder / "fit.json"
    probe = x.iloc[:8]
    if meta.exists():
        result = json.loads(meta.read_text())
    else:
        start = time.perf_counter()
        cache = []
        for fold in range(5):
            valid = folds == fold
            prep = preprocessing(family == "linear")
            cache.append((prep.fit_transform(x.loc[~valid]), y.loc[~valid],
                          prep.transform(x.loc[valid]), y.loc[valid]))
        prep_seconds = time.perf_counter() - start
        candidates = []
        for i, params in enumerate(configs(family, seed)):
            file = folder / f"candidate_{i:02}.json"
            if file.exists():
                candidates.append(json.loads(file.read_text()))
                continue
            start = time.perf_counter()
            scores = []
            for a, b, c, d in cache:
                fitted = estimator(family, seed, params).fit(a, b)
                scores.append(metrics(d, fitted.predict(c)))
            record = dict(params=params, folds=scores, seconds=time.perf_counter()-start)
            for k in ("mae","rmse","r2"):
                values = [s[k] for s in scores]
                record[k] = float(np.mean(values))
                record[k+"_sd"] = float(np.std(values))
            save(file, record)
            candidates.append(record)
            print(split, family, i+1, round(record["mae"]), flush=True)
        best = min(candidates, key=lambda c: (c["mae"], c["rmse"]))
        start = time.perf_counter()
        model = estimator(family, seed, best["params"])
        pipe = Pipeline([("preprocessing", preprocessing(family == "linear")), ("model", model)])
        pipe.fit(x, y)
        refit = time.perf_counter()-start
        result = dict(split=split, family=family, best=best, train=metrics(y, pipe.predict(x)),
                      seconds=prep_seconds+sum(c["seconds"] for c in candidates)+refit,
                      refit_seconds=refit, parameters=model.get_params(), n_train=len(x),
                      probe_predictions=pipe.predict(probe).tolist())
        if family == "linear":
            result["rank"] = int(model.rank_)
            result["n_columns"] = len(model.coef_)
            result["max_abs_coefficient"] = float(abs(model.coef_).max())
        if family != "median":
            tmp = modelpath.with_suffix(".tmp")
            joblib.dump(pipe, tmp, compress=3)
            tmp.replace(modelpath)
            result["artifact"] = str(modelpath.relative_to(ROOT))
            result["sha256"] = digest(modelpath)
        # XGBoost includes NaN as its default missing-value sentinel.
        result["parameters"] = {k: ("NaN" if isinstance(v,float) and np.isnan(v) else v)
                                for k,v in result["parameters"].items()}
        save(meta, result)
    if family != "median":
        if digest(modelpath) != result["sha256"]:
            raise ValueError("Artifact checksum mismatch")
        loaded = joblib.load(modelpath)
        np.testing.assert_allclose(loaded.predict(probe), result["probe_predictions"])
        unknown = loaded.predict(probe.iloc[:1].assign(neighborhood="Unseen"))
        if not np.isfinite(unknown).all():
            raise ValueError("Invalid unseen neighbourhood prediction")
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    data = load_sales()
    processed = ROOT / "data/processed"
    base = dict(raw=digest(ROOT/"data/raw/AmesHousing.txt"), schema=digest(processed/"feature_schema.json"),
                preparation=digest(ROOT/"src/preparation.py"), trainer=digest(Path(__file__)),
                features=FEATURES, python=platform.python_version(),
                packages={p:version(p) for p in ("numpy","pandas","scipy","scikit-learn","xgboost","joblib")})
    rows, winners = [], {}
    for seed in SEEDS:
        for protocol in ("random","neighborhood"):
            split = f"{protocol}_{seed}"
            path = processed / f"{split}.csv"
            m = pd.read_csv(path, dtype={"order":str,"pid":str}).set_index("order")
            assert m.index.equals(data.index) and m.pid.equals(data.pid)
            assert m.neighborhood.equals(data.neighborhood) and m.pid.is_unique
            if protocol == "neighborhood":
                assert m.groupby("neighborhood").partition.nunique().max() == 1
            train = m[m.partition == "train"]
            folds = train.validation_fold.astype(int)
            assert set(folds) == set(range(5))
            if protocol == "neighborhood":
                assert folds.groupby(train.neighborhood).nunique().max() == 1
            x = data.loc[train.index, FEATURES]
            y = data.loc[train.index,"saleprice"].astype(float)
            contenders = []
            for family in ("median","linear","forest","xgb"):
                res = train_family(split, family, seed, x, y, folds, dict(base, manifest=digest(path)))
                best = res["best"]
                rows.append(dict(split=split, family=family, **{k:best[k] for k in
                                 ("mae","rmse","r2","mae_sd","rmse_sd","r2_sd")},
                                 seconds=res["seconds"], params=json.dumps(best["params"])))
                if family != "median":
                    contenders.append(res)
            winner = min(contenders, key=lambda r:(r["best"]["mae"],r["best"]["rmse"]))
            winners[split] = winner["artifact"]
            pd.DataFrame(rows).to_csv(OUT/"comparison.csv", index=False)
            save(OUT/"selection.json", dict(criterion="Lowest mean training-fold validation MAE",
                 winners=winners, deployment=winners["random_42"]))
            print("Winner",split,winner["family"],flush=True)


if __name__ == "__main__":
    main()
