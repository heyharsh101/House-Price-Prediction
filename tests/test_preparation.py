import numpy as np
import pandas as pd
import pytest

from src.preparation import CAT, FEATURES, NUM, ROOT, SEEDS, load_sales, partition, preprocessing, property_frame

@pytest.fixture(scope="module")
def sales():
    return load_sales()


def test_dataset_and_alignment(sales):
    assert sales.shape == (2930, 81)  # Order is the index
    assert sales.index.is_unique and sales.pid.is_unique
    assert not sales.drop(columns="pid").duplicated().any()
    assert sales.saleprice.astype(int).gt(0).all()
    x = property_frame(sales)
    assert x.index.equals(sales.saleprice.index)
    assert list(x) == FEATURES
    assert not set(x) & {"order","pid","saleprice","sale_type","sale_condition"}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("protocol", ["random", "neighborhood"])
def test_saved_partitions(sales, seed, protocol):
    saved = pd.read_csv(ROOT / f"data/processed/{protocol}_{seed}.csv",
                        dtype={"order": str, "pid": str}).set_index("order")
    expected = partition(sales, protocol, seed)
    assert expected.equals(saved.partition)
    assert saved.index.is_unique and saved.pid.equals(sales.pid)
    assert set(saved.partition) == {"train","calibration","test"}
    assert saved.groupby("pid").partition.nunique().max() == 1
    train = saved.partition == "train"
    assert saved.validation_fold.notna().equals(train)
    assert set(saved.loc[train, "validation_fold"]) == set(range(5))
    if protocol == "neighborhood":
        assert saved.groupby("neighborhood").partition.nunique().max() == 1
        assert saved[train].groupby("neighborhood").validation_fold.nunique().max() == 1


@pytest.mark.parametrize("linear", [False, True])
def test_transform(sales, linear):
    train = sales.loc[partition(sales, "random", 42) == "train", FEATURES]
    pipe = preprocessing(linear).fit(train)
    columns = pipe.named_steps["columns"]
    names = pipe.get_feature_names_out()
    assert len(names) == len(set(names))
    sample = {"neighborhood": "Unseen", "garage_type": "NA"}
    encoded = pipe.transform(sample)
    unknown = pipe.transform({})
    assert encoded.shape == unknown.shape == (1, len(names))
    assert np.isfinite(encoded).all() and np.isfinite(unknown).all()
    assert encoded[0, list(names).index("cat__garage_type_Absent")] == 1
    assert unknown[0, list(names).index("cat__garage_type_Absent")] == 0
    assert encoded[0, np.char.startswith(names.astype(str), "cat__neighborhood_")].sum() == 0
    numeric = columns.named_transformers_["num"]
    medians = property_frame(train)[list(NUM)].median()
    np.testing.assert_allclose(numeric.named_steps["median"].statistics_, medians)
    expected = numeric.named_steps["scale"].transform([medians])[0] if linear else medians
    np.testing.assert_allclose(unknown[0, :len(NUM)], expected)


