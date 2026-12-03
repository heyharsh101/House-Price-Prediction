# Project status

## Phase 1 · Setup and provenance

- Inspected a clean Git workspace on Windows NT 10.0.26300, with about 216 GB free. The Python launcher listed Python 3.13.2 as the sole interpreter.
- Created the project directories, .gitignore, README and the five planning, protocol and repository instruction documents.
- Created .venv with Python 3.13.2 and verified that its interpreter runs.
- Acquired the unchanged original Ames TSV and data dictionary from the Journal of Statistics Education. The acquisition script validated both and recorded hashes, dates, identifiers and missing-value counts.
- Validated 2,930 rows, 82 unique columns, 2,930 unique parcel IDs, 28 neighbourhoods, 2006–2010 sale years and a positive integer SalePrice for every row.
- Phase 1 complete. All 11 package imports passed and pip check found no broken requirements. A pandas read confirmed the raw shape. requirements.txt pins the installed environment.

## Commands executed

- Workspace, OS, storage and interpreter inspection with Get-ChildItem, git status, DriveInfo, OSVersion and py -0p.
- Environment creation with py -3.13 -m venv .venv and interpreter check with .venv\Scripts\python.exe --version.
- Downloaded AmesHousing.txt and DataDocumentation.txt with Invoke-WebRequest using journal URLs in data/raw/provenance.json.
- Ran .venv\Scripts\python.exe scripts/acquire_ames.py and inspected the dictionary for structural-absence codes.
- Completed pip install --timeout 90 --retries 5 for pandas, numpy, scipy, scikit-learn, xgboost, shap, matplotlib, seaborn, streamlit, joblib and pytest.

The restricted shell initially returned DNS errors for the dataset and package index. Approved network execution resolved the dataset downloads and reached the package index. The first network install timed out on PyArrow. The longer-timeout retry succeeded. A dataset-specific redistribution license remains unconfirmed.

## Pending

No Phase 1 setup blockers. Phases 2–6 remain pending, including EDA, training and the Streamlit application.


Verification commands used pip freeze, pip check, a Python import smoke test and pandas.read_csv.
 Matplotlib could not write its default font cache in the restricted shell. The import check passed again with MPLCONFIGDIR inside .venv.

## Phase 2 · Verified

The original TSV and dictionary matched their recorded hashes. The dictionary describes 23 nominal, 23 ordinal, 14 discrete and 20 continuous variables plus two identifiers. All 2,930 sales and 28 neighbourhoods were retained. No repeated PID or duplicate non-ID transaction occurred. The field audit lists every raw column and its role. Five sales exceed 4,000 sq ft of living area. Chronology flags include one construction year after sale, three remodel years after sale, one remodel before construction and two garage years after sale. Counts overlap. Original values remain available and unusual years are a limitation.

Domain-based selection produced 14 numeric and six categorical property inputs. See data/processed/feature_schema.json for names, units, training ranges, categories and missing semantics. Physical zero counts and areas remain zero. Garage type distinguishes absence from an unspecified input. IDs, sale circumstances, transaction dates and other form exclusions are recorded in results/experiments/field_audit.csv.

Six split manifests in data/processed include training validation-fold IDs. Seed 42 random train/calibration/test counts were 1758/586/586 with 28/26/26 neighbourhoods. Grouped counts were 1759/592/579 with 16/6/6 disjoint groups. results/experiments/split_counts.csv covers all seeds. Eight figures under results/figures and numerical summaries under results/experiments use only primary random training sales. Both preprocessing variants produced 1,758 by 70 matrices.

Executed .venv\Scripts\python.exe -m scripts.prepare and .venv\Scripts\python.exe -m pytest -q. Logs are in results/experiments/prepare.log and tests.log. Replaced a deprecated pandas uniqueness check and verified feature names at the pipeline entry point. The rerun passed all nine tests without warnings. Phase 2 has no outstanding execution blockers. Phases 3–6 remain pending.
