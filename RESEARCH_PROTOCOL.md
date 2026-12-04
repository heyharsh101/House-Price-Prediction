# Research protocol

## Data and feature policy

Use the original 2,930 sales and preserve raw bytes. Drop Order and PID from predictors. Exclude Sale Type and Sale Condition because the intended input is a property before a completed sale. Define the valuation month and year as supplied context. Audit repeated PID values and split parcel repeats together where applicable. Log cleaning decisions, counts and raw SHA-256. Preserve valid sales, including extremes. Treat MS SubClass as categorical. Decode documented structural absence separately from unknown values before missingness experiments.

## Partitions and tuning

Freeze and save row identifiers for each protocol before outcome analysis. Seed 42 governs partitions. Random protocol uses approximately 60/20/20 train/calibration/test, grouping repeat parcels if present. Group protocol uses two sequential GroupShuffleSplit operations on Neighborhood for approximately 60/20/20 of groups, with disjoint neighbourhoods across all three partitions. Report actual counts and check parcel overlap. Use training data for exploratory outcome plots, feature decisions and training only. Use shuffled five-fold CV for independent random training rows, group CV when there are repeat parcels, and GroupKFold by neighbourhood for the grouped protocol. Assert disjointness and save the folds.

Fit all learned preprocessing inside each fold. Impute numeric fields with training medians and encode categorical fields with separate unknown and absence values where applicable. One-hot encode with unseen-category handling. Compare OLS, Random Forest and XGBoost against a training-median baseline. Tune each tree family using 12 sampled configurations for seed 42 and three predetermined configurations for each repeat. The fixed sampler seed is 237. Candidate spaces are defined in scripts/train.py. Repeats use independent training outcomes and the same predefined search space. Minimize unweighted mean validation-fold MAE, breaking ties by RMSE. Cache each fold-specific transformed matrix across candidates. Use a dense SVD least-squares solve with relative cutoff 1e-10 for the scaled linear baseline because full one-hot blocks are rank deficient. Use at most two CPU workers at one level. Select the app model by random-protocol CV MAE, then refit each selected setting on the corresponding training partition.

## Evaluation and intervals

Compute absolute residuals on the untouched calibration partition. For n observations use the kth smallest residual with k = ceil(0.9 × (n + 1)), or an infinite radius if k > n. Report final-test MAE, RMSE, R², inclusive empirical coverage and mean interval width in USD where applicable. Report counts, MAE, signed bias and interval coverage per neighbourhood. Flag small groups and omit R² whenever undefined. Test data may be used once the settings and analysis are frozen. The 90% marginal coverage result depends on exchangeability of calibration and future observations. Coverage in held-out neighbourhoods and masked inputs is empirical.

## Explanations and robustness

Use SHAP in the model output space of USD. Use a fixed background sample from training only, LinearExplainer for OLS and TreeExplainer for tree models. Sum signed one-hot contributions by source field before computing mean absolute global importance. Verify local additivity and save the background, feature mapping and explanation sample identifiers. Refit locked settings with seeded 80% training subsamples for seeds 42, 52 and 62 and compare explanations on the same fixed test cases using pairwise rank correlation and top-five overlap. Report undefined correlations and resolve ties consistently.

Use the Phase 7 masking design below for the controlled missing-data experiment.

## Phase 2 fixed rules

Use seeds 42 (primary), 52 and 62 for both protocols. For the grouped protocol, generate 128 pairs of sequential group splits with states seed + 1000*i and seed + 1000*i + 1 for i from 0 to 127. Choose the first minimum squared deviation of row fractions from 60/20/20. Selection uses only neighbourhood sizes. Random splits use parcel groups and the first seed pair. Persist training-only five-fold assignments. Select the 20 form inputs by domain meaning before outcome exploration. They describe location, condition, building layout, size, age and garage facilities. Keep original construction and remodel years. Preserve all records, including flagged anomalies, for the primary evaluation. Treat training ranges as descriptive. Never constrain unseen neighbourhoods to the primary training vocabulary. Fit a fresh preprocessing pipeline inside each training fold.


## Phase 6 stability design

For each seed-42 protocol, clone its frozen winner and vary the estimator and 80% sampling seeds together (42, 52, 62). Sample 20 test rows uniformly without replacement using seed 614, ignoring prices. Sample 64 background rows from the sorted intersection of all three training subsamples using seed 615. Rank the absolute signed-grouped SHAP magnitudes. Break top-five ties by schema order and use average ranks for Spearman ties. Constant rank vectors yield undefined correlations. For sign agreement, include fields with at least one absolute attribution of USD 100 or more. Classify magnitudes below USD 100 as neutral; transitions to neutral count as disagreement. Report the denominator. Magnitude change is the average absolute difference of absolute contributions across all 20 fields. Compute property-level prediction sample SD and range across three fits, then summarize properties with equal weight. Fit-pair comparisons are dependent and descriptive.


## Phase 7 masking design

Use the random and complete-neighbourhood seed-42 test partitions. For each mask seed 42, 52 and 62, uniformly permute the eligible raw cells and mask nested prefixes at 0%, 5%, 10%, 20%, 30% and 40%, rounding each count to the nearest cell. Rates describe eligible cells across a partition. Also report the fraction of all input cells missing after masking. Preserve blanks, literal structural absence codes and zero basement area or garage capacity and area. Meaningful zero counts such as zero half baths remain eligible. Assign blank inputs before any model preprocessing. The current pipeline has no derived property-age or other cross-field features. Keep target, order, parcel and neighbourhood labels in the source records. Share each mask across all three models. Compare to the original 0% cases. Metrics use finite predictions, and failures are tabulated separately.

Use the fixed 20 Phase 6 cases in each protocol for SHAP comparisons at 10%, 30% and 40%, across all mask seeds and model families. Compare to each same-property unmasked explanation using one fitted model and its fixed training background. Reuse Phase 6 ranking, tie and $100 sign rules. Sign-change rate includes transitions into or out of neutral. Report within-seed property means and descriptive sample SD across seeds. Split-conformal widths stay fixed at twice the saved calibration radius. Shifted coverage is empirical.
