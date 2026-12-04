# HouseXAI · BT0144

Galgotias University B.Tech Computer Science capstone. The project evaluates house price accuracy, SHAP explanations, uncertainty and robustness on historical Ames sales. See [requirements](PRD.md), [research protocol](RESEARCH_PROTOCOL.md), [architecture](ARCHITECTURE.md), [implementation plan](IMPLEMENTATION_PLAN.md) and [phase status](PROJECT_STATUS.md).

The audit continuation and experimental model limitations are recorded in [audit summary](results/audit/AUDIT_SUMMARY.md). The original XGBoost pipeline remains the deployment model; expanded-feature experiments are separate and are not integrated into the app.

## Windows setup

From the project directory in PowerShell, use Python 3.13.2, the interpreter verified for this setup.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/acquire_ames.py
```

## Dataset

Dean De Cock (2011), *Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project*, Journal of Statistics Education. [Paper](https://doi.org/10.1080/10691898.2011.11889627)

The original files were acquired from the journal on 2026-12-03. The [raw TSV](https://jse.amstat.org/v19n3/decock/AmesHousing.txt) contains 2,930 Ames, Iowa, sales and 82 columns. SalePrice contains nominal USD. Neighborhood contains 28 groups. Yr Sold spans 2006–2010. Order and PID identify rows and parcels. Gr Liv Area and Lot Area are numeric measurements. MS SubClass, Neighborhood and House Style are categorical despite the numeric codes in MS SubClass. The original [data dictionary](https://jse.amstat.org/v19n3/decock/DataDocumentation.txt) accompanies the file.

The TSV contains 490 blank Lot Frontage cells. Literal NA values indicate structural absence where documented, such as no alley, pool, basement or garage. Keep the raw representation and apply column-specific rules during cleaning. The [provenance manifest](data/raw/provenance.json) holds both SHA-256 checksums and field-level counts.

The journal makes the dataset publicly available for teaching. A dataset-specific redistribution license was not confirmed. Cite the original publication. Results concern recorded historical sales in Ames and have limited applicability to present-day prices or other cities.

If automatic download fails, save both journal links under their original filenames in data/raw/ and rerun the acquisition script. An existing provenance manifest lets the script verify the files against the recorded hashes.

## Reproduce Phase 2

Run these commands from the repository root after Phase 1 setup.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare
.\.venv\Scripts\python.exe -m pytest -q
```

Join manifests to the raw table on Order read as a string. The validation_fold column is populated for training rows only. Use the estimator returned by src.preparation.preprocessing inside a model Pipeline before cross-validation. The fitted pipeline accepts a property mapping with normalized field names. The feature schema records primary training ranges and categories.

## Reproduce Phase 3

Run the following from the repository root after preparing the split manifests.

```powershell
.\.venv\Scripts\python.exe -u -m scripts.train
.\.venv\Scripts\python.exe -m pytest -q
```

The trainer resumes completed candidates and verifies saved fitted pipelines. Inputs and code fingerprints protect search checkpoints. Each split and family has a results/experiments/phase3 subdirectory containing candidate fold scores, timing, fitted model parameters and training metrics. comparison.csv summarizes the selected configurations. selection.json records six winners and points to the deployment pipeline under artifacts/phase3. Load trusted local pipelines with joblib from the project root so Python can import src.preparation. Supply normalized property keys and interpret predictions as historical USD.

## Phase 4 final evaluation

Run `.\.venv\Scripts\python.exe -m scripts.evaluate` after Phase 3. Eighteen per-model JSON calibration records in artifacts/phase4 identify the frozen model, dataset and split by SHA-256. Use the matching q_usd with src.conformal.intervals. Intervals are symmetric and unclipped. Each calibration uses only its own partition and its own frozen model.

The five CSVs in results/metrics/phase4 include individual sale predictions, model comparisons, interval metrics, neighbourhood summaries and unweighted cross-seed means and sample standard deviations. Error and bias use predicted minus actual USD. Coverage includes both endpoints. Small-sample flags mark groups with fewer than 20 test sales. Repeated partitions can overlap. Nine plots in results/figures/phase4 include primary test examples in original manifest order. Run `.\.venv\Scripts\python.exe -m pytest -q` for the full verification suite.

## Phase 5 explanations

Run `.\.venv\Scripts\python.exe -m scripts.explain` from the repository root. For a single prediction use `from src.explanation import explain_property` and call `explain_property({"gr_liv_area": 1600, "overall_qual": 7})`. The default is the frozen random seed 42 XGBoost deployment model. Construction of the fitted-model explainer and its background is cached within the Python process. Plotting is a separate offline command.

Each explanation is in nominal USD relative to its model's training-background expected prediction. LinearExplainer and interventional TreeExplainer use 64 reproducibly sampled training rows from the relevant manifest. The three primary models share 150 randomly sampled seed 42 random test sales. Transform raw properties with the saved preprocessor. Sum signed SHAP contributions across each property's one-hot columns first, then take the absolute value and average across properties for global importance. One-hot aggregation gives an attribution summary of the transformed model. Interventional perturbations can include combinations rarely observed for correlated features.

The local examples use the deployment model for the primary test observation nearest the median actual price, and the smallest and largest absolute errors. The fourth example uses the median-price test observation and frozen XGBoost model from the seed 42 neighbourhood holdout. Ties use manifest order. A field's signed contribution describes this model and reference distribution. A renovation's causal effect requires separate evidence.

Metadata records the split, background IDs, test sample IDs, original-to-transformed mapping, explainer settings and numerical tolerances. Both transformed and grouped sums must reproduce each pipeline prediction to $0.05 plus 1 ppm of its magnitude (2 ppm for the float32 XGBoost predictor). Inspect results/experiments/phase5 for tables and results/figures/phase5 for plots.

## Phase 6 repeated-fit stability

Run `.\.venv\Scripts\python.exe -u -m scripts.stability` and `.\.venv\Scripts\python.exe -m pytest -q` from the repository root. The two parent models come from the frozen Phase 3 selection. Each repeat has its own model checkpoint under artifacts/phase6. The experiment compares fixed inputs across independently refitted pipelines within each protocol. Training subsamples overlap, and sample selection and XGBoost randomness vary together.

See RESEARCH_PROTOCOL.md for tie, threshold and sampling rules. In results/experiments/phase6, explanation_stability.csv contains all three fit pairs per transaction, per_property.csv averages each property's pairs and includes the prediction SD and range, and stability_summary.csv summarizes properties. contributions.csv and predictions.csv retain signed USD attributions, base values and predictions for independent recalculation. metadata.json records IDs, hashes, feature mappings, SHAP settings and timings. The property-level SD in stability_summary.csv describes variation between the 20 property statistics. Agreement charts and the feature-level magnitude variation chart are under results/figures/phase6.

## Phase 7 robustness and app data

Run the following after Phases 4–6.

```powershell
.\.venv\Scripts\python.exe -m scripts.robustness
.\.venv\Scripts\python.exe -m scripts.consolidate
.\.venv\Scripts\python.exe -m pytest -q
```

Use results/summary.json as the machine-readable app index. Table paths are relative to the repository root. The robustness and sensitivity summaries report means and sample standard deviations across three masks. The experiment folder retains per-seed scores, mask cell IDs and per-property SHAP sensitivity. A header-only prediction failure CSV means zero failed predictions. The optional --summaries-only flag rebuilds charts and aggregate CSVs from the completed detail tables.

## Phase 8 local application

From the project root, launch HouseXAI with the existing environment.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open http://127.0.0.1:8501. Choose Predict House Price, load a sample property, then select Predict. Leave any field blank to mark it unknown. The sample copies only the 20 model input fields. The prediction uses the deployment pipeline chosen by cross-validation, its matching frozen conformal radius and signed SHAP contributions. Research pages display the saved Phase 4–7 evidence.

Run `.\.venv\Scripts\python.exe -m pytest -q` to verify inference and Streamlit navigation. If the results index is missing, run `.\.venv\Scripts\python.exe -m scripts.consolidate` after restoring the experiment artifacts. Stop your local server with Ctrl+C in its launch terminal.

## Feature schema and demo limits

The 20 deployment inputs are listed below. The saved data/processed/feature_schema.json contains the exact categories, units and observed training ranges.

| Group | Input fields |
| --- | --- |
| Location | neighborhood |
| Area in square feet | lot_area, gr_liv_area, 1st_flr_sf, total_bsmt_sf, garage_area |
| Construction | year_built, year_remod_add, house_style, bldg_type |
| Rooms and facilities | full_bath, half_bath, bedroom_abvgr, totrms_abvgrd, garage_cars, garage_type |
| Quality and condition | overall_qual, overall_cond, exter_qual, kitchen_qual |

The three fitted model families are Linear Regression, Random Forest and XGBoost. Five-fold validation selects the primary random-split XGBoost pipeline. The constrained searches, held-out evaluations and secondary seeds are covered by the reproduction commands above. The application reads frozen research results and uses historical nominal USD. Use trusted local joblib files. A fresh checkout needs locally restored or regenerated artifacts because generated files are excluded from version control. Check dataset redistribution rights before sharing raw files.

The 90% conformal target concerns marginal coverage under exchangeability. The app shows empirical coverage from the held-out test set. Fixed intervals keep the same width as inputs go missing, and coverage can change under missingness or geographic shift. SHAP values depend on the model and training background. Random masks represent a controlled scenario. Some historical source records have chronology anomalies documented in PROJECT_STATUS.md.

For routine Windows use, double-click run_app.bat or run it from a terminal. The launcher finds the project directory, checks the environment and required artifacts, and starts the app without training. Use an alternate free port when 8501 is busy.

```powershell
.\run_app.bat
.\run_app.bat 10336
```
