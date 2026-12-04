"""Cached SHAP explanations of frozen HouseXAI pipelines in nominal USD."""
from functools import lru_cache
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import shap

from src.preparation import CAT, FEATURES, NUM, ROOT, load_sales


@lru_cache(maxsize=6)
def load_engine(family="xgb", split="random_42"):
    if family not in ("linear", "forest", "xgb") or split not in (
        "random_42", "random_52", "random_62", "neighborhood_42", "neighborhood_52", "neighborhood_62"
    ):
        raise ValueError("Unknown frozen pipeline")
    fit = json.loads((ROOT/f"results/experiments/phase3/{split}/{family}/fit.json").read_text())
    path = ROOT / fit["artifact"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != fit["sha256"]:
        raise ValueError("Frozen model checksum mismatch")
    pipe = joblib.load(path)
    manifest = pd.read_csv(ROOT/f"data/processed/{split}.csv", dtype={"order":str})
    ids = manifest.loc[manifest.partition=="train","order"].sample(64, random_state=42).tolist()
    return fitted_engine(pipe, family, split, fit["sha256"], load_sales().loc[ids, FEATURES])


def fitted_engine(pipe, family, split, model_hash, background):
    """Build the same SHAP engine for a fitted pipeline and explicit reference rows."""
    ids = background.index.tolist()
    prep, model = pipe.steps[0][1], pipe.steps[1][1]
    names = list(prep.get_feature_names_out())
    encoder = prep.named_steps["columns"].named_transformers_["cat"].named_steps["encode"]
    mapping = list(NUM)
    expected = ["num__" + name for name in NUM]
    for name, categories in zip(CAT, encoder.categories_, strict=True):
        mapping.extend([name] * len(categories))
        expected.extend(f"cat__{name}_{category}" for category in categories)
    if names != expected or len(names) != model.n_features_in_:
        raise ValueError("Transformed feature order differs from fitted model schema")
    bg = prep.transform(background)
    mode = "interventional"
    if family == "linear":
        explainer = shap.LinearExplainer(model, shap.maskers.Independent(bg))
    else:
        explainer = shap.TreeExplainer(model, bg, feature_perturbation=mode, model_output="raw")
    meta = dict(family=family, split=split, model_sha256=model_hash, shap_version=shap.__version__,
                explainer=type(explainer).__name__, mode=mode, background_ids=ids, units="USD",
                mapping=dict(zip(names,mapping)), absolute_tolerance=.05, relative_tolerance=2e-6 if family == "xgb" else 1e-6)
    return pipe, explainer, np.array(mapping), meta


def explain_batch(records, family="xgb", split="random_42"):
    return explain_fitted(records, load_engine(family, split))


def explain_fitted(records, engine):
    pipe, explainer, mapping, meta = engine
    z = pipe.named_steps["preprocessing"].transform(records)
    explanation = explainer(z)
    values = np.asarray(explanation.values, dtype=float)
    if values.shape != z.shape:
        raise ValueError("Unexpected SHAP dimensions")
    base = np.asarray(explanation.base_values).reshape(-1)
    predicted = pipe.predict(records).astype(float)
    grouped = np.column_stack([values[:,mapping==f].sum(axis=1) for f in FEATURES])
    for contributions in (values, grouped):
        np.testing.assert_allclose(base + contributions.sum(axis=1), predicted,
                                   atol=meta["absolute_tolerance"], rtol=meta["relative_tolerance"])
    return predicted, base, grouped, meta


def explain_property(property_values, family="xgb", split="random_42"):
    predicted, base, grouped, meta = explain_batch(property_values, family, split)
    if len(predicted) != 1:
        raise ValueError("Expected one property")
    contributions = dict(zip(FEATURES, grouped[0].tolist()))
    return dict(predicted=float(predicted[0]), base=float(base[0]), contributions=contributions,
                positive={f:v for f,v in contributions.items() if v>0},
                negative={f:v for f,v in contributions.items() if v<0}, metadata=meta)


