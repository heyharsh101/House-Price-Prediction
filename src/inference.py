"""Validated inference with the frozen HouseXAI deployment model."""
import hashlib
import json
import math

from src.conformal import intervals, verify_identity
from src.explanation import load_engine, explain_fitted
from src.preparation import CAT, FEATURES, NUM, ROOT, load_sales


def read_json(path, command):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing {path.name}. Regenerate it with {command}.") from exc


def validate(values):
    if set(values) - set(FEATURES):
        raise ValueError("Unexpected property fields.")
    clean = {}
    for field in FEATURES:
        value = values.get(field)
        if value is None or value == "":
            continue
        if field in CAT:
            if not isinstance(value, str):
                raise ValueError(f"{field} must be text.")
            if value.strip():
                clean[field] = value.strip()
            continue
        try:
            number = float(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{field} must be numeric.") from exc
        if not math.isfinite(number) or not number.is_integer() or number < 0:
            raise ValueError(f"{field} must be a finite nonnegative whole number.")
        if field in ("overall_qual", "overall_cond") and not 1 <= number <= 10:
            raise ValueError(f"{field} must be between 1 and 10.")
        if field in ("year_built", "year_remod_add") and not 1700 <= number <= 2010:
            raise ValueError(f"{field} must be a year from 1700 to 2010 for this historical model.")
        if field in ("lot_area", "gr_liv_area", "1st_flr_sf") and number == 0:
            raise ValueError(f"{field} must be positive when supplied.")
        clean[field] = int(number)
    for smaller, larger in (("year_built","year_remod_add"),("1st_flr_sf","gr_liv_area"),
                            ("bedroom_abvgr","totrms_abvgrd")):
        if smaller in clean and larger in clean and clean[smaller] > clean[larger]:
            raise ValueError(f"{smaller} cannot exceed {larger}.")
    garage = clean.get("garage_type")
    area, cars = clean.get("garage_area"), clean.get("garage_cars")
    if (garage in ("Absent","NA") and ((area or 0)>0 or (cars or 0)>0)
        or garage not in (None,"Absent","NA") and (area == 0 or cars == 0)
        or area == 0 and (cars or 0)>0 or cars == 0 and (area or 0)>0):
        raise ValueError("Garage type, area and car capacity contradict each other.")
    return clean


def load_bundle(summary):
    artifact = summary["selection"]["deployment"]
    spec = next(m for m in summary["models"] if m["artifact"] == artifact)
    split, family = spec["split"], spec["family"]
    try:
        engine = load_engine(family, split)
    except FileNotFoundError as exc:
        raise FileNotFoundError("Deployment sources are missing. Restore the trusted Phase 1–3 artifacts or run "
                                "python -m scripts.acquire_ames, python -m scripts.prepare and python -m scripts.train.") from exc
    cal = read_json(ROOT/f"artifacts/phase4/{split}_{family}.json", "python -m scripts.evaluate")
    digest = lambda p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
    verify_identity(cal, dict(split=split, model=family, model_sha256=engine[3]["model_sha256"],
                              manifest=digest(f"data/processed/{split}.csv"),
                              schema=digest("data/processed/feature_schema.json"),
                              raw=digest("data/raw/AmesHousing.txt"),
                              preparation=digest("src/preparation.py"), alpha=.1))
    if cal != spec["calibration"]:
        raise ValueError("Calibration differs from the results index. Run python -m scripts.consolidate.")
    protocol, seed = split.rsplit("_",1)
    test = next(r for r in summary["data"]["final_test"]
                if (r["protocol"],r["seed"],r["model"]) == (protocol,int(seed),family))
    return engine, cal, test


def predict(values, bundle):
    clean = validate(values)
    engine, cal, test = bundle
    prices, bases, grouped, _ = explain_fitted(clean, engine)
    lower, upper = intervals(prices, float(cal["q_usd"]))
    encoder = engine[0].named_steps["preprocessing"].named_steps["columns"].named_transformers_["cat"].named_steps["encode"]
    unseen = [f for f, levels in zip(CAT,encoder.categories_,strict=True)
              if f in clean and ("Absent" if f=="garage_type" and clean[f]=="NA" else clean[f]) not in levels]
    return dict(price=float(prices[0]), lower=float(lower[0]), upper=float(upper[0]),
                target_coverage=1-cal["alpha"], empirical_coverage=test["coverage"], test_n=test["n"],
                model=cal["model"], missing=[f for f in FEATURES if f not in clean], unseen=unseen,
                base=float(bases[0]), contributions=dict(zip(FEATURES,grouped[0].tolist(),strict=True)))


def sample_property():
    row = load_sales().loc["226",FEATURES]
    return {f: (int(row[f]) if f in NUM else ("Absent" if f=="garage_type" and row[f]=="NA" else row[f]))
            for f in FEATURES if row[f] != ""}
