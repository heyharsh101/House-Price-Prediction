import json
import numpy as np
import pandas as pd
import pytest

from src.conformal import calibrate, intervals, verify_identity
from src.preparation import ROOT, load_sales
from scripts.evaluate import OUT, CAL, audit_split, evaluate, metrics


def test_quantile():
    assert calibrate(np.arange(1, 11)[::-1], np.zeros(10)) == (10, 10)
    assert calibrate(np.arange(20), np.zeros(20)) == (19, 18)
    assert calibrate([3], [2]) == (2, np.inf)
    with pytest.raises(ValueError):
        calibrate([1, np.nan], [0, 0])


def test_metric_arithmetic_and_intervals():
    y = np.array([1,3,5])
    p = np.array([2,3,3])
    lo, hi = intervals(p, 1)
    assert np.all(lo <= hi)
    covered = (lo <= y) & (y <= hi)
    s = metrics(pd.DataFrame(dict(actual=y,predicted=p,error=p-y,lower=lo,upper=hi,covered=covered)))
    assert s["coverage"] == 2/3 and s["mae"] == 1 and s["mean_width"] == 2
    assert s["rmse"] == pytest.approx(np.sqrt(5/3))
    assert s["r2"] == pytest.approx(1-5/8)
    assert s["bias"] == pytest.approx(-1/3)


def test_incompatible_calibration():
    with pytest.raises(ValueError, match="fingerprint"):
        verify_identity({"model_sha256":"wrong"}, {"model_sha256":"expected"})


@pytest.fixture(scope="module")
def data():
    return load_sales()


@pytest.fixture(scope="module")
def predictions():
    return pd.read_csv(OUT/"test_predictions.csv",dtype={"pid":str,"order":str})


@pytest.mark.parametrize("protocol",["random","neighborhood"])
@pytest.mark.parametrize("seed",[42,52,62])
def test_reproduce_frozen_results(data, predictions, protocol, seed, tmp_path, monkeypatch):
    path = ROOT / f"data/processed/{protocol}_{seed}.csv"
    m = pd.read_csv(path,dtype={"order":str,"pid":str}).set_index("order")
    audit_split(m,data,protocol)
    cal = m[m.partition=="calibration"]
    test = m[m.partition=="test"]
    assert set(cal.pid).isdisjoint(test.pid)
    if protocol=="neighborhood":
        assert set(test.neighborhood).isdisjoint(m[m.partition!="test"].neighborhood)
    monkeypatch.setattr("scripts.evaluate.CAL",tmp_path)
    for family in ("linear","forest","xgb"):
        observed = predictions.query("protocol==@protocol and seed==@seed and model==@family")
        assert observed.order.tolist() == test.index.tolist()
        reproduced = evaluate(data,m,path,protocol,seed,family)
        pd.testing.assert_frame_equal(observed.reset_index(drop=True),reproduced,rtol=1e-11,atol=1e-8)
        name = f"{protocol}_{seed}_{family}.json"
        old, new = [json.loads((folder/name).read_text()) for folder in (CAL,tmp_path)]
        assert new.pop("q_usd") == pytest.approx(old.pop("q_usd"),abs=1e-8)
        assert old == new and old["n_cal"] == len(cal)
