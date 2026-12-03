# Implementation plan

| Phase | Deliverable | Completion criteria |
| --- | --- | --- |
| 1 | Setup and provenance | Environment imports succeed, original data and dictionary are available, raw schema and checksum are verified, and technical docs exist. |
| 2 | Cleaning, splits and EDA | Documented schema and cleaning, persisted isolated split manifests, reproducible training-only EDA and split integrity checks. |
| 3 | Model baselines and tuning | All three models fitted under both protocols with training-only CV, locked configurations and serializable pipelines. |
| 4 | Intervals and SHAP | Independent calibration, finite-sample quantile verification, global and local SHAP with additivity checks, repeat-fit stability. |
| 5 | Final evaluation | Frozen test metrics for both protocols, subgroup metrics, interval coverage and width, and replicated missing-input scenarios. |
| 6 | App and reproducibility | Local Streamlit prediction, intervals and explanations work, including partial input, with smoke tests and reproducible run instructions. |
