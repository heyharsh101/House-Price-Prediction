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

## Phase 3 · Training and frozen selection

Completed 18 fitted pipelines plus six training-median references. The 84 configurations across six splits generated 420 validation-fold evaluations. Each validation fold used preprocessing learned solely from its corresponding training fold. Calibration and test targets were excluded from training, tuning and selection. Recorded preprocessing, CV and final-fit times totalled 908.5 seconds including median references. No training failures or outstanding Phase 3 blockers.

XGBoost won on mean validation MAE in all six independent comparisons. The deployment pipeline is artifacts/phase3/random_42_xgb.joblib. Its mean CV MAE was $16,790, RMSE $29,680 and R² 0.837. The MAE standard deviation across folds was $1,629. The primary group-split XGBoost MAE was $14,879, compared with $19,818 and $19,524 on the two repeat group splits. These values characterize training-fold validation only.

The primary XGBoost search used 12 configurations per protocol. The two leading settings differed by $278 MAE on random validation and $6 on grouped validation with mixed fold-level differences. We closed the bounded search and retained the observed MAE winners. OLS used a truncated singular-value solve for redundant one-hot columns (rank 64 of 70 on random seed 42). A grouped primary validation fold produced a negative OLS price of approximately -$8,502. Scores use the original predictions.

Ran python -u -m scripts.train and python -m pytest -q in .venv. All 18 trusted pipelines passed checksum, reload, training-prediction parity and unseen-neighbourhood checks. All 15 tests passed. See results/experiments/phase3/comparison.csv for every selected setting, score, fold deviation and duration, selection.json for frozen choices, and per-family fit.json and candidate files for complete configurations and fold measurements. Training and test logs are in the same results directory. Phase 4 calibration and explanation work is pending.

## Phase 4 · Frozen final evaluation and split-conformal intervals

Executed python -m scripts.evaluate for all 18 frozen pipelines and verified their Phase 3 hashes, raw data, preprocessing, schema and manifests. Used only each model's calibration rows for its 90% finite-sample residual order statistic. Interval bounds are symmetric and unclipped. Grouped manifests passed transaction, parcel and complete neighbourhood isolation checks.

The deployment model used k=529 of 586 calibration sales and a radius of $35,031.92. On 586 random test sales, MAE was $15,111.78, RMSE $22,641.46, R² 0.912 and bias +$1,054.51. Intervals covered 530 sales (90.44%) at mean width $70,063.84. Across the three splits, XGBoost mean MAE was $15,609 random and $19,490 grouped. Mean coverage was 90.61% and 91.96%, respectively. Coverage varied by neighbourhood. Seed 42 grouped XGBoost covered 85.54% of 166 NridgHt sales and neither of two GrnHill sales. Groups under 20 sales are flagged. Repeated splits may overlap, and distribution shift limits coverage guarantees.

Saved five CSVs under results/metrics/phase4, nine verified PNGs under results/figures/phase4, and 18 model-specific calibration records under artifacts/phase4. The prediction ledger contains 10,599 model-sale evaluations. All point predictions were finite and nonnegative. Fifteen unclipped lower endpoints were negative. Full regression suite passed (24 tests, 37.05 seconds), including independent reruns of all 18 model/split evaluations. Execution and test logs are in results/experiments/phase4_evaluation.log and phase4_tests.log. No experiment failures, repairs or outstanding blockers. SHAP, missing-data experiments and the application remain for subsequent work.
