"""Integration checks for completed local Phase 3 runs."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold, GroupKFold

from scripts.train import OUT, configs, digest
from src.preparation import FEATURES, ROOT, SEEDS, load_sales

pytestmark = pytest.mark.skipif(not (OUT / "selection.json").exists(),
                                reason="Run python -m scripts.train to produce fitted artifacts")


@pytest.fixture(scope="module")
def data():
    return load_sales()


@pytest.mark.parametrize("protocol", ["random", "neighborhood"])
@pytest.mark.parametrize("seed", SEEDS)
def test_frozen_selection_and_inference(data, protocol, seed):
    split = f"{protocol}_{seed}"
    manifest = pd.read_csv(ROOT / f"data/processed/{split}.csv", dtype={"order": str}).set_index("order")
    train = manifest[manifest.partition == "train"]
    x = data.loc[train.index, FEATURES]
    if protocol == "random":
        folds = KFold(5, shuffle=True, random_state=seed).split(x)
    else:
        folds = GroupKFold(5).split(x, groups=train.neighborhood)
    for fold, (_, val) in enumerate(folds):
        np.testing.assert_array_equal(np.flatnonzero(train.validation_fold == fold), val)

    scores = {}
    for family in ("linear","forest","xgb"):
        folder = OUT / split / family
        fit = json.loads((folder / "fit.json").read_text())
        candidates = [json.loads(p.read_text()) for p in sorted(folder.glob("candidate_*.json"))]
        assert [c["params"] for c in candidates] == configs(family, seed)
        assert fit["best"] == min(candidates, key=lambda c: (c["mae"], c["rmse"]))
        for candidate in candidates:
            assert len(candidate["folds"]) == 5
            for metric in ("mae", "rmse", "r2"):
                expected = np.mean([s[metric] for s in candidate["folds"]])
                assert np.isfinite(expected) and expected == pytest.approx(candidate[metric])
        path = ROOT / fit["artifact"]
        assert digest(path) == fit["sha256"]
        model = joblib.load(path)
        assert fit["n_train"] == len(x)
        np.testing.assert_allclose(model.predict(x.iloc[:8]), fit["probe_predictions"])
        assert np.isfinite(model.predict({"neighborhood":"Unseen"})).all()
        scores[fit["artifact"]] = (fit["best"]["mae"], fit["best"]["rmse"])
    selection = json.loads((OUT / "selection.json").read_text())
    assert selection["winners"][split] == min(scores, key=scores.get)
    assert selection["deployment"] == selection["winners"]["random_42"]
