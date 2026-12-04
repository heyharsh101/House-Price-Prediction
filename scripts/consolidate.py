"""Build the Streamlit results index from verified experiment outputs."""
import json

from scripts.robustness import RESULTS, OUT, FIG, ROOT, TRAIN, FINAL, CAL, digest, save
from src.preparation import FEATURES, SEEDS, load_sales

import pandas as pd


def records(path):
    frame = pd.read_csv(path, dtype={"order":str,"pid":str})
    if frame.empty:
        raise ValueError(f"Unexpected empty results table: {path}")
    return json.loads(frame.to_json(orient="records", double_precision=15))


def main():
    schema = ROOT/"data/processed/feature_schema.json"
    provenance = json.loads((ROOT/"data/raw/provenance.json").read_text())
    assert list(json.loads(schema.read_text())) == FEATURES
    data = load_sales()
    trained = []
    for protocol in ("random","neighborhood"):
        for seed in SEEDS:
            split = f"{protocol}_{seed}"
            path = ROOT/f"data/processed/{split}.csv"
            for family in ("linear","forest","xgb"):
                folder = TRAIN/split/family
                fit = json.loads((folder/"fit.json").read_text())
                inputs = json.loads((folder/"inputs.json").read_text())
                cal = json.loads((CAL/f"{split}_{family}.json").read_text())
                assert fit["sha256"] == digest(ROOT/fit["artifact"]) == cal["model_sha256"]
                assert inputs["manifest"] == cal["manifest"] == digest(path)
                assert inputs["raw"] == cal["raw"] == provenance["AmesHousing.txt"]["sha256"]
                assert inputs["schema"] == cal["schema"] == digest(schema)
                assert inputs["features"] == FEATURES and inputs["preparation"] == digest(ROOT/"src/preparation.py")
                trained.append(dict(split=split, family=family, artifact=fit["artifact"],
                                    model_sha256=fit["sha256"], parameters=fit["parameters"],
                                    cv=fit["best"], train=fit["train"], training_seconds=fit["seconds"],
                                    refit_seconds=fit["refit_seconds"], calibration=cal, packages=inputs["packages"]))
    phase5 = RESULTS/"experiments/phase5"
    phase6 = RESULTS/"experiments/phase6"
    tables = dict(cross_validation=TRAIN/"comparison.csv", final_test=FINAL/"model_comparison.csv",
                  neighborhood=FINAL/"neighborhood_metrics.csv", intervals=FINAL/"interval_metrics.csv",
                  global_shap=phase5/"global_importance.csv", local_shap=phase5/"local_explanations.csv",
                  stability=phase6/"stability_summary.csv", robustness=OUT/"robustness_summary.csv",
                  shap_sensitivity=OUT/"shap_sensitivity_summary.csv")
    details = dict(mask_runs=OUT/"robustness.csv", mask_cells=OUT/"masks.csv",
                   prediction_failures=OUT/"prediction_failures.csv", sensitivity_cases=OUT/"shap_sensitivity.csv",
                   stability_cases=phase6/"per_property.csv", stability_pairs=phase6/"explanation_stability.csv")
    dataset = provenance["AmesHousing.txt"]
    assert (dataset["rows"],dataset["columns"]) == (len(data),len(data.columns)+1)
    save(RESULTS/"summary.json", dict(schema_version=1, dataset=dataset,
         feature_schema=json.loads(schema.read_text()), models=trained,
         selection=json.loads((TRAIN/"selection.json").read_text()),
         data={name:records(path) for name,path in tables.items()},
         tables={key:path.relative_to(ROOT).as_posix() for key,path in (tables|details).items()},
         figures=[path.relative_to(ROOT).as_posix() for path in sorted(FIG.glob("*.png"))],
         configuration=json.loads((OUT/"configuration.json").read_text()),
         prior_experiments={phase:(folder/"metadata.json").relative_to(ROOT).as_posix()
                            for phase,folder in (("shap",phase5),("stability",phase6))},
         limitations=[
             "Observed sales are historical Ames transactions in nominal USD from 2006 to 2010.",
             "Uniform artificial masking represents a controlled scenario. Real omissions may depend on the property and its value.",
             "Conformal intervals use fixed split-specific radii. Empirical coverage under missingness and geographic shift can differ from 90%.",
             "Mask seeds reuse the same test sales. Seed variation is descriptive.",
             "SHAP is conditional on the fitted model and chosen background. It does not establish causal effects.",
             "The two protocol test sets differ in composition. Cross-protocol differences are descriptive.",
             "A few construction and remodel dates have chronology inconsistencies flagged in Phase 2."
         ]))
    print(f"Validated {len(trained)} frozen models and consolidated {len(tables)} result tables.")


if __name__=="__main__":
    main()
