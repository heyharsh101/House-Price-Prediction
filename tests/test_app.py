import math

import pytest
from streamlit.testing.v1 import AppTest

import app
from src.inference import predict, sample_property, validate


def test_frozen_inference():
    bundle = app.deployment()
    r = predict(sample_property(),bundle)
    assert r["model"] == "xgb"
    assert r["price"] == pytest.approx(148996.671875)
    assert r["lower"] < r["price"] < r["upper"]
    assert r["upper"] - r["price"] == pytest.approx(bundle[1]["q_usd"])
    assert r["base"] + sum(r["contributions"].values()) == pytest.approx(r["price"],abs=.5)
    partial = predict({"neighborhood":"Unknown District"},bundle)
    assert partial["unseen"] == ["neighborhood"]
    assert len(partial["missing"]) == 19 and math.isfinite(partial["price"])


@pytest.mark.parametrize("record", [
    {"lot_area":-5}, {"lot_area":float("inf")}, {"overall_qual":11},
    {"year_built":2000,"year_remod_add":1995}, {"garage_type":"Absent","garage_cars":2},
    {"1st_flr_sf":1500,"gr_liv_area":1000}, {"saleprice":200000}
])
def test_invalid(record):
    with pytest.raises(ValueError):
        validate(record)


def test_navigation_and_sample_prediction():
    page = AppTest.from_file(str(app.ROOT/"app.py"),default_timeout=40).run()
    assert not page.exception and page.title[0].value == "HouseXAI"
    for name in app.PAGES[2:]:
        page.sidebar.radio[0].set_value(name).run()
        assert not page.exception and not page.error and page.dataframe
    page.sidebar.radio[0].set_value("Predict House Price").run()
    next(b for b in page.button if b.label=="Load sample property").click().run()
    assert not page.metric and not page.error
    next(b for b in page.button if b.label=="Predict").click().run()
    assert not page.exception and not page.error
    assert page.metric[0].value == "$148,997"
    assert any("Local SHAP" in element.value for element in page.subheader)
    page.number_input(key="property_lot_area").set_value(-1)
    next(b for b in page.button if b.label=="Predict").click().run()
    assert page.error and not page.metric


def test_missing_artifact(tmp_path,monkeypatch):
    app.results.clear()
    monkeypatch.setattr(app,"ROOT",tmp_path)
    with pytest.raises(FileNotFoundError,match="scripts.consolidate"):
        app.results()
    app.results.clear()
def test_multiple_genuine_inference_scenarios():
    bundle = app.deployment()
    engine, calibration, _ = bundle
    typical = sample_property()
    scenarios = [typical, dict(typical, overall_qual=9, kitchen_qual="Ex"),
                 {k:v for k,v in typical.items() if k not in ("lot_area","kitchen_qual")},
                 dict(typical, neighborhood="Unseen audit district")]
    prices = []
    for i, values in enumerate(scenarios):
        result = predict(values, bundle)
        expected = float(engine[0].predict(values)[0])
        radius = float(calibration["q_usd"])
        assert result["price"] == pytest.approx(expected) and math.isfinite(expected)
        assert result["lower"] == pytest.approx(expected-radius)
        assert result["upper"] == pytest.approx(expected+radius)
        assert result["base"] + sum(result["contributions"].values()) == pytest.approx(expected,abs=.05,rel=2e-6)
        assert set(result["missing"]) == ({"lot_area","kitchen_qual"} if i==2 else set())
        assert result["unseen"] == (["neighborhood"] if i==3 else [])
        prices.append(expected)
    assert len(set(prices[:3])) == 3


def test_launcher_preflight(tmp_path):
    from scripts.check_app_artifacts import check

    assert check() == []
    assert "scripts.consolidate" in check(tmp_path)[0]
    folder = tmp_path/"results"
    folder.mkdir()
    (folder/"summary.json").write_text('{"selection":{"deployment":"absent.joblib"},"models":[{"artifact":"absent.joblib","split":"random_42","family":"xgb"}]}')
    assert any("absent.joblib" in issue and "scripts.train" in issue for issue in check(tmp_path))

