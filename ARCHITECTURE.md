# Architecture

A local Python project runs in one virtual environment. scripts/ contains dataset acquisition and later training and experiment entry points. src/ will hold shared dataset validation, preprocessing, modeling, conformal intervals, SHAP and evaluation. config.py will centralize paths, seeds and worker limits once experiments need it. app.py will load a versioned fitted pipeline, interval radius and explanation metadata through Streamlit.

data/raw/ holds original source bytes and provenance. data/processed/ holds derived data and split manifests. artifacts/ holds trusted local model bundles only. results/metrics/, results/figures/ and results/experiments/ hold reproducible outputs. tests/ covers split isolation, inference and numerical behavior. Persist the raw checksum, model parameters, dependency versions, input schema and split identifiers alongside each run. Keep training and inference preprocessing in the same serializable pipeline.
