# Research protocol

## Data and feature policy

Use the original 2,930 sales and preserve raw bytes. Drop Order and PID from predictors. Exclude Sale Type and Sale Condition because the intended input is a property before a completed sale. Define the valuation month and year as supplied context. Audit repeated PID values and split parcel repeats together where applicable. Log cleaning decisions, counts and raw SHA-256. Preserve valid sales, including extremes. Treat MS SubClass as categorical. Decode documented structural absence separately from unknown values before missingness experiments.

## Partitions and tuning

Freeze and save row identifiers for each protocol before outcome analysis. Seed 42 governs partitions. Random protocol uses approximately 60/20/20 train/calibration/test, grouping repeat parcels if present. Group protocol uses two sequential GroupShuffleSplit operations on Neighborhood for approximately 60/20/20 of groups, with disjoint neighbourhoods across all three partitions. Report actual counts and check parcel overlap. Use training data for exploratory outcome plots, feature decisions and training only. Use shuffled five-fold CV for independent random training rows, group CV when there are repeat parcels, and GroupKFold by neighbourhood for the grouped protocol. Assert disjointness and save the folds.

Fit all learned preprocessing inside each fold. Impute numeric fields with training medians and encode categorical fields with separate unknown and absence values where applicable. One-hot encode with unseen-category handling. Compare OLS, Random Forest and XGBoost against a training-median baseline. Tune each tree family using 12 sampled configurations for seed 42 and three predetermined configurations for each repeat. The fixed sampler seed is 237. Candidate spaces are defined in scripts/train.py. Repeats use independent training outcomes and the same predefined search space. Minimize unweighted mean validation-fold MAE, breaking ties by RMSE. Cache each fold-specific transformed matrix across candidates. Use a dense SVD least-squares solve with relative cutoff 1e-10 for the scaled linear baseline because full one-hot blocks are rank deficient. Use at most two CPU workers at one level. Select the app model by random-protocol CV MAE, then refit each selected setting on the corresponding training partition.

## Evaluation and intervals

Compute absolute residuals on the untouched calibration partition. For n observations use the kth smallest residual with k = ceil(0.9 × (n + 1)), or an infinite radius if k > n. Report final-test MAE, RMSE, R², inclusive empirical coverage and mean interval width in USD where applicable. Report counts, MAE, signed bias and interval coverage per neighbourhood. Flag small groups and omit R² whenever undefined. Test data may be used once the settings and analysis are frozen. The 90% marginal coverage result depends on exchangeability of calibration and future observations. Coverage in held-out neighbourhoods and masked inputs is empirical.

## Explanations and robustness

Use SHAP in the model output space of USD. Use a fixed background sample from training only, LinearExplainer for OLS and TreeExplainer for tree models. Sum signed one-hot contributions by source field before computing mean absolute global importance. Verify local additivity and save the background, feature mapping and explanation sample identifiers. Refit locked settings with seeded 80% training subsamples for seeds 43–47 and compare explanations on the same fixed test cases using pairwise rank correlation and top-five overlap. Report undefined correlations and resolve ties consistently.

Mask originally observed, non-absence input fields independently at 10%, 25% and 50% using seeds 101–105. Add a scenario masking all garage fields that were observed. Keep targets, splits, preprocessing and interval calibration fixed. Compare metrics against those on the same unmasked cases and save per-repeat results and summaries.

## Phase 2 fixed rules

Use seeds 42 (primary), 52 and 62 for both protocols. For the grouped protocol, generate 128 pairs of sequential group splits with states seed + 1000*i and seed + 1000*i + 1 for i from 0 to 127. Choose the first minimum squared deviation of row fractions from 60/20/20. Selection uses only neighbourhood sizes. Random splits use parcel groups and the first seed pair. Persist training-only five-fold assignments. Select the 20 form inputs by domain meaning before outcome exploration. They describe location, condition, building layout, size, age and garage facilities. Keep original construction and remodel years. Preserve all records, including flagged anomalies, for the primary evaluation. Treat training ranges as descriptive. Never constrain unseen neighbourhoods to the primary training vocabulary. Fit a fresh preprocessing pipeline inside each training fold.

