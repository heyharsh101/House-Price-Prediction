import numpy as np
import pandas as pd
import pytest

from src.explanation import explain_property, load_engine
from src.preparation import FEATURES, ROOT


@pytest.mark.parametrize("family",["linear","forest","xgb"])
def test_partial_property(family):
    record = {"neighborhood":"Previously unseen", "garage_type":"NA", "lot_area":None}
    result = explain_property(record,family)
    pipe, _, mapping, meta = load_engine(family)
    assert list(result["contributions"]) == FEATURES
    assert list(meta["mapping"]) == list(pipe.named_steps["preprocessing"].get_feature_names_out())
    assert set(mapping) == set(FEATURES)
    assert result["predicted"] == pytest.approx(pipe.predict(record)[0])
    assert result["base"] + sum(result["contributions"].values()) == pytest.approx(
        result["predicted"],abs=meta["absolute_tolerance"],rel=meta["relative_tolerance"])
    assert all(x>0 for x in result["positive"].values())
    assert all(x<0 for x in result["negative"].values())
    manifest = pd.read_csv(ROOT/"data/processed/random_42.csv",dtype={"order":str})
    assert set(meta["background_ids"]) <= set(manifest.query("partition=='train'").order)
    load_engine.cache_clear()
    repeated = explain_property(record,family)
    np.testing.assert_allclose(list(repeated["contributions"].values()),list(result["contributions"].values()))
    assert np.isfinite(explain_property({},family)["predicted"])

