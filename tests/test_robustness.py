import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from scripts.robustness import OUT, FIG, RESULTS, LEVELS, SHAP_LEVELS, MODELS, SEEDS, eligible_cells, masks, score
from src.preparation import FEATURES, ROOT, load_sales


@pytest.mark.parametrize("protocol", ("random", "neighborhood"))
def test_saved_masks_and_frozen_baseline(protocol):
    data = load_sales()
    split = pd.read_csv(ROOT/f"data/processed/{protocol}_42.csv", dtype={"order":str})
    x = data.loc[split.loc[split.partition=="test","order"], FEATURES]
    eligible = eligible_cells(x)
    saved = pd.read_csv(OUT/"masks.csv", dtype={"order":str})
    score_rows = pd.read_csv(OUT/"robustness.csv")
    prior = pd.read_csv(RESULTS/"metrics/phase4/model_comparison.csv")
    for seed in SEEDS:
        previous = set()
        for level, mask in masks(eligible, seed):
            rr, cc = np.nonzero(mask.to_numpy())
            actual = set(zip(x.index[rr], np.asarray(FEATURES)[cc]))
            stored = saved.query("protocol==@protocol and seed==@seed and level==@level")
            assert actual == set(zip(stored.order,stored.feature))
            assert len(actual) == len(stored) == round(eligible.to_numpy().sum()*level/100)
            assert previous <= actual and not (mask & ~eligible).to_numpy().any()
            previous = actual
            masked = x.mask(mask,"")
            pd.testing.assert_frame_equal(masked.mask(mask,x), x)
            if level == 0:
                pd.testing.assert_frame_equal(masked,x)
            rows = score_rows.query("protocol==@protocol and seed==@seed and level==@level")
            assert set(rows.model) == set(MODELS) and len(rows) == 3
            assert rows.masked_cells.eq(len(actual)).all()
            assert (rows.success + rows.failed).eq(len(x)).all()
    for model in MODELS:
        group = score_rows.query("protocol==@protocol and model==@model")
        baseline = prior.query("protocol==@protocol and seed==42 and model==@model").iloc[0]
        for field in ("mae","rmse","r2","bias","coverage","mean_width"):
            np.testing.assert_allclose(group.loc[group.level==0, field],baseline[field])
        np.testing.assert_allclose(group.mean_width,baseline.mean_width)
        np.testing.assert_allclose(group.delta_mae,group.mae-baseline.mae,atol=1e-8)


def test_failed_prediction_count():
    class Partial:
        def predict(self, x):
            return [np.nan, 5.]
    result, _, errors = score(Partial(),pd.DataFrame({"a":[0,1]}),np.array([8.,5.]),2.)
    assert result["success"] == result["failed"] == 1 and len(errors) == 1
    assert result["coverage"] == 1 and result["mean_width"] == 4


def test_summary_and_sensitivity():
    raw = json.loads((RESULTS/"summary.json").read_text())
    assert len(raw["models"]) == 18 and list(raw["feature_schema"]) == FEATURES
    assert len(raw["data"]["robustness"]) == 36
    for path in raw["tables"].values():
        assert (ROOT/path).stat().st_size > 0
    shap = pd.read_csv(OUT/"shap_sensitivity.csv",dtype={"order":str})
    assert len(shap) == 2*3*3*3*20
    assert not shap.duplicated(["protocol","model","seed","level","order"]).any()
    assert set(shap.level) == set(SHAP_LEVELS)
    assert shap.jaccard.between(0,1).all()
    assert shap.spearman.dropna().between(-1,1).all()
    np.testing.assert_allclose(shap.sign_agreement+shap.sign_change,1)
    unchanged = shap[shap.masked_attributes==0]
    assert not unchanged.empty
    for field, target in {"jaccard":1,"spearman":1,"sign_change":0,"price_change_usd":0,
                          "magnitude_change_usd":0}.items():
        np.testing.assert_allclose(unchanged[field],target,atol=1e-8)
    assert len(raw["figures"]) == 11
    for path in FIG.glob("*.png"):
        with Image.open(path) as image:
            image.verify()
