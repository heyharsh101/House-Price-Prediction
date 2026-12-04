import json
import numpy as np
import pandas as pd
import pytest
from scripts.stability import OUT, FEATURES, SEEDS, agreement
from src.preparation import ROOT


def test_sign_threshold_and_ties():
    a = np.array([100.,200,300,400,500,50])
    b = np.array([-100.,99,300,400,500,50])
    score = agreement(a,b)
    assert score["jaccard"] == 1 and score["sign_agreement"] == .6
    assert score["magnitude_change_usd"] == pytest.approx(101/6)
    score = agreement(np.zeros(6),np.arange(6))
    assert score["jaccard"] == pytest.approx(4/6)
    assert np.isnan(score["sign_agreement"]) and np.isnan(score["spearman"])


@pytest.mark.parametrize("protocol",["random","neighborhood"])
def test_saved_stability(protocol):
    meta=json.loads((OUT/"metadata.json").read_text())["protocols"][protocol]
    manifest=pd.read_csv(ROOT/f"data/processed/{protocol}_42.csv",dtype={"order":str}).set_index("order")
    cases=meta["evaluation_ids"]
    assert len(set(cases)) == 20 and set(manifest.loc[cases,"partition"]) == {"test"}
    backgrounds=[]
    for seed in SEEDS:
        record=meta["repeats"][str(seed)]
        expected=manifest.query("partition=='train'").sample(frac=.8,random_state=seed).index.tolist()
        assert record["train_ids"] == expected
        bg=record["shap"]["background_ids"]
        assert len(set(bg)) == 64 and set(bg)<=set(expected)
        backgrounds.append(bg)
    assert backgrounds[0]==backgrounds[1]==backgrounds[2]
    def read(name):
        frame = pd.read_csv(OUT/name,dtype={"order":str})
        return frame.loc[frame.protocol == protocol]
    rows=read("contributions.csv").pivot(index=["order","seed"],columns="feature",values="shap_usd")[FEATURES]
    prices=read("predictions.csv").set_index(["order","seed"]).sort_index()
    np.testing.assert_allclose(prices.base+rows.sum(axis=1),prices.prediction,atol=.05,rtol=2e-6)
    pairs=read("explanation_stability.csv")
    assert len(pairs)==60 and len(rows)==60
    for pair in pairs.itertuples():
        a=rows.loc[(pair.order,pair.seed_a)]
        b=rows.loc[(pair.order,pair.seed_b)]
        first=set(a.abs().nlargest(5).index)
        second=set(b.abs().nlargest(5).index)
        assert pair.jaccard==pytest.approx(len(first&second)/len(first|second))
        assert pair.spearman==pytest.approx(a.abs().rank().corr(b.abs().rank()))
        eligible=(a.abs()>=100)|(b.abs()>=100)
        signed_a=np.sign(a.where(a.abs()>=100,0))
        signed_b=np.sign(b.where(b.abs()>=100,0))
        assert pair.sign_agreement==pytest.approx((signed_a[eligible]==signed_b[eligible]).mean())
        assert pair.magnitude_change_usd==pytest.approx((a.abs()-b.abs()).abs().mean())
    properties=read("per_property.csv").set_index("order").sort_index()
    np.testing.assert_allclose(properties.prediction_sd_usd,prices.prediction.groupby("order").std())

