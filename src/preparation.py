"""HouseXAI property schema, deterministic partitions and preprocessing."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
NUM = {
    "overall_qual": "rating 1-10", "overall_cond": "rating 1-10",
    "gr_liv_area": "sq ft", "lot_area": "sq ft", "year_built": "year",
    "year_remod_add": "year", "total_bsmt_sf": "sq ft", "1st_flr_sf": "sq ft",
    "full_bath": "count", "half_bath": "count", "bedroom_abvgr": "count",
    "totrms_abvgrd": "count", "garage_cars": "car spaces", "garage_area": "sq ft",
}
CAT = ["neighborhood", "kitchen_qual", "house_style", "bldg_type", "exter_qual", "garage_type"]
FEATURES = [*NUM, *CAT]
SEEDS = (42, 52, 62)


def load_sales():
    raw = ROOT / "data/raw"
    provenance = json.loads((raw / "provenance.json").read_text())
    for name in ("AmesHousing.txt", "DataDocumentation.txt"):
        if hashlib.sha256((raw / name).read_bytes()).hexdigest() != provenance[name]["sha256"]:
            raise ValueError(f"Checksum mismatch for {name}")
    data = pd.read_csv(raw / "AmesHousing.txt", sep="\t", dtype=str, keep_default_na=False)
    data.columns = [re.sub(r"[^a-z0-9]+", "_", col.lower()) for col in data.columns]
    data = data.apply(lambda col: col.str.strip()).set_index("order")
    if not data.index.is_unique:
        raise ValueError("Duplicate transaction row identifier")
    return data


def property_frame(records):
    """Normalize a frame or a single property mapping, allowing omitted fields."""
    if isinstance(records, dict):
        records = [records]
    frame = pd.DataFrame(records).reindex(columns=FEATURES).copy()
    for name in NUM:
        frame[name] = pd.to_numeric(frame[name].replace("", np.nan), errors="raise").astype(float)
    for name in CAT:
        values = frame[name].astype("string").str.strip().replace("", pd.NA)
        if name == "garage_type":
            values = values.replace("NA", "Absent")
        frame[name] = values.astype(object).where(values.notna(), np.nan)
    return frame


def normalized_names(transformer, input_features):
    return np.asarray(FEATURES, dtype=object)


def preprocessing(linear=False):
    steps = [("median", SimpleImputer(strategy="median", keep_empty_features=True))]
    if linear:
        steps.append(("scale", StandardScaler()))
    category = Pipeline([
        ("unknown", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    columns = ColumnTransformer([("num", Pipeline(steps), list(NUM)), ("cat", category, CAT)])
    return Pipeline([("normalize", FunctionTransformer(property_frame, feature_names_out=normalized_names)), ("columns", columns)])


def partition(data, protocol, seed):
    groups = data["pid" if protocol == "random" else "neighborhood"]
    # Generate candidate splits from group IDs alone and balance observation counts.
    candidates = 1 if protocol == "random" else 128
    best_error = float("inf")
    for i in range(candidates):
        state = seed + 1000 * i
        remaining, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=state)
                               .split(groups, groups=groups))
        rest = groups.iloc[remaining]
        tr, ca = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=state + 1)
                      .split(rest, groups=rest))
        train, calibration = remaining[tr], remaining[ca]
        error = sum((len(idx) / len(groups) - goal) ** 2 for idx, goal in
                    zip((train, calibration, test), (.6, .2, .2)))
        if error < best_error:
            best_error = error
            best = pd.Series("train", index=data.index, name="partition")
            best.iloc[calibration] = "calibration"
            best.iloc[test] = "test"
    if best.groupby(data.pid).nunique().max() != 1:
        raise ValueError("Repeated parcel crosses partitions")
    return best

