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

## Phase 5 · Frozen-model SHAP explanations

Executed python -m scripts.explain using the verified deployment and comparison pipelines. Used LinearExplainer and interventional TreeExplainer with 64 training observations per background and a common 150-property primary random test sample. Signed transformed-feature values were mapped back to 20 original fields and summed per property before computing mean absolute grouped importance. The leading features were living area ($24,416), neighbourhood ($14,153) and overall quality ($12,672) for OLS, overall quality ($19,542), living area ($13,750) and year built ($7,001) for Random Forest, and living area ($17,618), overall quality ($17,593) and basement area ($8,740) for XGBoost.

Saved the 60 global importance rows, four local explanations (80 signed contributions) and settings/IDs/mappings in results/experiments/phase5. Verified all 12 PNGs under results/figures/phase5. Cases cover typical price, minimum and maximum absolute error, and an unseen neighbourhood. The largest-error case underpredicted a StoneBr sale by $164,183. explanations are in historical USD and do not identify causal effects.

The first XGBoost additivity check failed on one of 150 sampled cases. Diagnostics compared path-dependent float32 and interventional float64 attributions to the float32 booster predictions. Maximum discrepancies were $0.427 and $0.436. Used the shared interventional training background for all primary models and a documented float32 comparison tolerance of $0.05 plus 2 ppm (other models 1 ppm plus $0.05). Reran the entire explanation script and tests. Maximum absolute grouped reconstruction errors were below $0.000001 for OLS, $0.00436 for Random Forest and $0.43632 for XGBoost. No contributions were adjusted. The full suite passed 27 tests in 33.06 seconds. No Phase 5 execution blockers. Repeated-fit stability, missing-input robustness experiments and Streamlit integration remain outstanding in the wider capstone.

## Phase 6 · Repeated-fit explanation stability

Completed six genuine XGBoost fits, three per seed-42 protocol, with subsample and model seeds 42, 52 and 62. The random repeats each used 1,406 training sales and the grouped repeats each used 1,407. In each protocol all fits explained the same 20 held-out sales against the same 64 training properties drawn from the intersection (899 random and 897 grouped). Both frozen parent hashes passed verification before and after execution. Separate checkpoints and signed grouped contributions support inspection of every fit. The full experiment took 22.65 seconds after imports, including 17.96 seconds of fitting.

Random protocol property-average Jaccard, Spearman and sign agreement were 0.664, 0.793 and 87.73%. Mean absolute magnitude change per attribute was $1,253 and average within-property prediction SD and range were $6,103 and $11,772. Grouped values were 0.783, 0.888, 94.22%, $964, $4,198 and $8,081 respectively. All 120 pairwise rank correlations were defined. In both protocols at least one fit pair shared only two of the top five fields. The maximum additivity discrepancy on the repeats was $0.323. Different case sets, overlapping training samples and three seeds limit generalization. Stability describes behavior across fits with fixed property inputs. Accuracy and input perturbations require separate evaluation.

Verified all summary means and sample SDs against the per-property CSV and inspected all three PNGs. A nested test helper initially failed to resolve its protocol filter in pandas.query. Replaced the filter with explicit column comparison. Focused suite passed (3 tests), followed by 30 passing regression tests in 24.61 seconds. Training and SHAP succeeded on the first run. Results, IDs and test log are in results/experiments/phase6; chart files are in results/figures/phase6. No remaining Phase 6 blocker. Missing-input robustness experiments and the local application remain pending.

### Phase 6 follow-up audit

Reloaded all six fitted checkpoints and checked their hashes, parent hashes, split fingerprints, seeds, worker limits and selected hyperparameters. Reproduced all 120 predictions and 2,400 grouped SHAP contributions within USD 0.00000001. Verified all per-protocol summary statistics against the per-property table and decoded all three figures. The full suite passed again with 30 tests in 44.95 seconds. The existing checkpoints and results met the repeated-fit stability checklist.

## Phase 7 · Missing inputs and research audit

Executed scripts.robustness and scripts.consolidate. Scored 108 conditions with six frozen primary pipelines and 62,910 successful model-row predictions. Zero predictions failed. Baseline metrics reproduced Phase 4. All endpoints used the original calibration radii. At 40% nominal masking, 39.60% of all random-test inputs and 39.55% of all neighbourhood-test inputs were missing. Recorded exact eligible-cell rates and mask coordinates. All six seed-mean MAE curves increased across the tested rates.

The random XGBoost MAE increased from $15,112 to $28,864 (seed SD $722) at 40% masking, and coverage decreased from 90.4% to 76.5%. Width stayed $70,064. Neighbourhood XGBoost MAE increased from $21,843 to $46,174 (SD $935), and coverage decreased from 93.1% to 73.2%. Width stayed $107,409. At 40% masking, mean XGBoost SHAP top-five Jaccard was 0.634 random and 0.618 grouped, with mean absolute prediction changes of $23,761 and $33,626 respectively. The subset study includes 1,080 property comparisons across three families, two protocols, three levels and three seeds.

### Methodology audit

- Reviewed the Phase 3 training path. The target and transaction identifiers stay outside the schema. Fold preprocessing fits only on the fold training rows, final preprocessing fits on the training partition, and the frozen selection minimizes CV MAE with RMSE as tie-breaker.
- Verified all 18 model and calibration bindings against manifests and dataset hashes. Regression tests reproduced partition isolation, calibration residual order statistics and all unmasked final test predictions. Grouped test neighbourhoods stay outside the training and calibration partitions.
- Checked transformed-feature mapping and SHAP additivity with fitted preprocessing. Phase 7 uses training-only backgrounds and compares each perturbed case to its own baseline with the same model. Phase 6 varies the fit while holding property inputs fixed.
- Verified masks use eligible cells only, preserve structural absence and natural blanks, and match across models. Group labels and targets come from untouched records. Recomputed summaries from the saved run tables and checked that all 11 figures decode.
- The earlier protocol text proposed other masking rates. Replaced that superseded design with the requested Phase 7 rates and documented the exact sampling, eligibility and sign rules. No execution failures or methodology defects required rerunning an earlier experiment. The known chronology anomalies from Phase 2 remain documented, as do the limits of historical prices, artificial masks and shifted coverage.

Saved the Streamlit index in results/summary.json, detailed CSVs and settings in results/experiments/phase7, and 11 figures in results/figures/phase7. The prediction failure CSV has headers only. The full regression suite passed 34 tests in 33.62 seconds. Logs are in results/experiments/phase7_run.log and results/experiments/phase7/tests.log. Phase 7 has no unresolved execution blocker. Streamlit frontend implementation remains pending.

## Phase 8 · Local Streamlit application

Implemented Home, Predict House Price, Model Performance, Explainable AI, and Research and Reliability in app.py. The application loads saved research tables and figures. The property form follows the saved 20-feature schema and supports blank inputs and unseen categories. The cached inference bundle uses the primary random-split XGBoost winner, checks the saved hashes, applies the frozen interval radius and computes signed local SHAP contributions.

Streamlit AppTest navigated all five pages, loaded the genuine sample, submitted a prediction and tested invalid-input feedback. Direct tests covered partial properties, unseen categories, missing results artifacts, interval ordering and SHAP additivity. All 44 tests passed in 39.54 seconds. See results/experiments/phase8_tests.log.

The initial loopback check on port 8501 timed out. A subsequent launch reported that port occupied. The fallback background launch on 8502 did not respond. A retained server on a free loopback port resolved the issue. http://127.0.0.1:4795 returned HTTP 200 for both the health endpoint and app HTML. Opened that app in the browser, loaded the sample property and clicked Predict. Observed an estimate of $148,997, interval bounds of $113,965 and $184,029, 90.44% empirical test coverage and the local SHAP section. No application test failures or unresolved Phase 8 blockers.

## Final technical audit · 2026-12-04

**Verdict: READY WITH WARNINGS.** All compulsory capstone functionality was implemented, executed and verified. The warnings concern historical applicability, source-data chronology, licensing and the interpretation of conformal and SHAP results.

| Requirement | Implemented | Executed | Verified | Evidence |
| --- | --- | --- | --- | --- |
| Original full Ames dataset | Yes | Yes | Yes | Journal TSV and dictionary hash checks, 2,930 sales by 82 columns |
| Data audit and preprocessing | Yes | Yes | Yes | Field audit, duplicate checks and fitted fold-local transformers |
| Exploratory analysis | Yes | Yes | Yes | Eight training-only figures and saved summaries |
| Linear Regression | Yes | Yes | Yes | Six fitted pipelines with five-fold CV and independent predictions |
| Random Forest | Yes | Yes | Yes | Six fitted pipelines and recorded candidate scores |
| XGBoost | Yes | Yes | Yes | Six fitted pipelines and recorded candidate scores |
| Hyperparameter optimization | Yes | Yes | Yes | Verified all candidate fold summaries and CV selection |
| Reproducible partitions | Yes | Yes | Yes | Manifest identity, deterministic fold regeneration, and isolation tests |
| Random validation | Yes | Yes | Yes | Three seeds, five CV folds per split |
| Neighbourhood holdout | Yes | Yes | Yes | Three seeds, no neighbourhood overlap across grouped partitions or CV folds |
| MAE, RMSE and R² | Yes | Yes | Yes | Independently recalculated for all 18 final result groups |
| Split-Conformal Prediction | Yes | Yes | Yes | Reproduced all 18 calibration radii with independent calibration residuals |
| Empirical interval coverage | Yes | Yes | Yes | Recalculated inclusively from held-out prediction rows |
| Interval width analysis | Yes | Yes | Yes | Verified reported widths and constant widths under masking |
| Neighbourhood metrics | Yes | Yes | Yes | Independently recalculated metrics for all 285 model/split/neighbourhood groups |
| Global SHAP | Yes | Yes | Yes | Primary three-family per-feature tables, training backgrounds and saved figures |
| Local SHAP | Yes | Yes | Yes | Feature mapping, partial inputs and additivity verified with actual pipeline estimates |
| Explanation stability | Yes | Yes | Yes | Six fitted checkpoints, 120 pairs and reproduced agreement metrics |
| Missing-data robustness | Yes | Yes | Yes | 108 conditions, 62,910 predictions, zero failures, reproducible mask ledger |
| SHAP sensitivity | Yes | Yes | Yes | 1,080 case comparisons and unchanged-input controls |
| Saved trained artifacts | Yes | Yes | Yes | 24 pipelines loaded or hash-checked with frozen artifacts and metadata |
| Complete Streamlit app | Yes | Yes | Yes | Five pages, browser prediction, Windows launcher stop and restart |

The audit reviewed the training code and reran the test suite covering split and parcel isolation, missing values, fold-only preprocessing, frozen model selection, calibration quantiles, SHAP additivity and mask eligibility. Order, PID, SalePrice, sale type and sale condition are excluded from predictors. Sample selection and test outcomes are excluded from fitting, tuning and calibration. Both protocols use independent calibration records. Saved manifests, seeds and candidate settings reproduce the available experimental configurations. Forty-three figures decoded successfully and nine app data tables matched their source CSVs. See results/experiments/final_audit_evidence.log.

**Deployment.** XGBoost on random seed 42, artifacts/phase3/random_42_xgb.joblib. Mean validation MAE $16,790.14, RMSE $29,680.45 and R² 0.8372. On 586 held-out sales, MAE $15,111.78, RMSE $22,641.46 and R² approximately 0.912. Nominal coverage 90%. Empirical coverage 530/586 (90.44%). Radius $35,031.92 and interval width $70,063.84. The primary neighbourhood XGBoost test MAE was $21,843 with 93.1% empirical coverage. Refit SHAP top-five agreement was 0.664 random and 0.783 grouped. At 40% eligible-cell masking, deployment MAE was $28,864 and coverage 76.5%.

**Application verification.** Independently verified four finite estimates with matching frozen intervals and SHAP additivity. Typical $148,996.67, higher-quality variant $229,596.61, missing-input variant $156,773.78 and unseen-neighbourhood variant $148,996.67. The missing-input case reported lot area and kitchen quality. The unseen case flagged neighbourhood. Negative lot area was rejected. The sample prediction was also executed in the browser after restarting the app. Health and HTML returned HTTP 200 both times. All 24 saved model hashes matched across restart.

**Repairs and tests.** Added the Windows launcher, artifact preflight and two regression tests. The first audit suite had 45 passes and one failure. The new test incorrectly required every scenario to produce a distinct price. The unseen category legitimately led to the same XGBoost leaf predictions as the sample. Updated the assertion to require distinct prices for the first three varying-property scenarios and retain independent frozen-model and warning checks for all four. The focused 12 tests then passed. Final suite: 46 executed, 46 passed, 0 failed in 37.25 seconds. No frozen model tuning or prior evidence regeneration was needed. The Windows CIM process query was unavailable. The resource measurement instead used Windows process counters directly.

**Resource check.** Default training uses at most two workers and runs model fits sequentially. The 24 serialized pipelines total 41.18 MiB, with the largest at 8.59 MiB. Import, bundle load and one prediction peaked at 223.4 MiB in a standalone inference Python process. Bundle load took 0.338 s and prediction plus SHAP with the loaded bundle took 0.074 s in that run. The app caches results, sample, fitted model and background explainer. Startup uses read-only inference and saved figures and contains no training calls. pip check reported no broken requirements. Existing evidence and pinned transitive dependencies were retained.

**Launch.** From the project directory run .\run_app.bat 10336 for the audited port, or .\run_app.bat for default port 8501. Equivalent explicit command follows.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 10336 --browser.gatherUsageStats false
```

The restarted local app was left running at http://127.0.0.1:10336/. Server and test evidence is under results/experiments/final_audit*.log. Model, calibration and stability files are under artifacts/phase3, artifacts/phase4 and artifacts/phase6. The app index is results/summary.json.

**Warnings.** Ames prices are historical nominal USD from 2006–2010. Original construction and remodel chronology anomalies remain flagged because the source does not establish the correct dates. These rows limit strictly point-in-time interpretation. Geographic shift and missing inputs can change coverage, and SHAP contributions depend on the fitted model and its reference background. Dataset redistribution rights remain unconfirmed.
# Audit checkpoint — 2026-12-04

The partial master audit is recorded in [results/audit/AUDIT_SUMMARY.md](results/audit/AUDIT_SUMMARY.md), with baseline hashes, reproducible verification scripts, training logs and machine-readable results in the same folder. All 18 saved pipelines reproduced their test predictions; the seed-42 XGBoost refit matched its saved model on 100 training records. A ten-configuration training-only search did not outperform the existing setting. The full suite passed 46 tests and the separately started Streamlit server returned HTTP 200 on port 8517. This checkpoint is **not** a completed master audit: consult the summary for outstanding experiments, incomplete verification and limitations before relying on it as a final assessment. No deployment model was changed.

## Audit continuation — 2026-12-04

The continuation adds fixed-schema and nested random/group experiments, augmentation, learning curves, expanded SHAP checks, all-split interval clipping analysis and chronology diagnostics. Results and selection limitations are in [audit summary](results/audit/AUDIT_SUMMARY.md) and [continuation protocol](results/audit/CONTINUATION_PROTOCOL.md). The experimental schema-C model is separate; the original deployment remains unchanged. The three independently reported states are: application operational with warnings (automated app checks and restart verified; browser check blocked), original capstone research objectives executed with documented temporal-data and generalization limitations, and supplementary optimization completed for the specified feature, nested and augmentation experiments with further candidate integration and independent validation outstanding. The application health endpoint was verified after restart at http://127.0.0.1:18517/. The final full suite passed 49 tests in 174.75 seconds; 52 baseline raw and artifact hashes matched.

## Independent evidence verification — 2026-12-04

Read-only model inference, calibration, fitted-structure, SHAP and saved-fold checks are recorded in [independent verification](results/audit/INDEPENDENT_VERIFICATION.md). Fresh predictions reproduced both reported seed-42 test results and coverage counts; all 259 entries in the original baseline manifest matched. The unchanged test suite passed 49 tests and the focused application suite passed 12 tests. No predictive model was retrained. Historical fold scores are verified as saved records and log arithmetic, not independently refitted results; the experimental pipeline's imported transformer is not bound to the original baseline manifest.

