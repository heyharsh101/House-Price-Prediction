# Repository instructions

- Inspect existing code and read PRD.md and RESEARCH_PROTOCOL.md before work in each phase.
- Execute actual training and tests when the phase requires them. Never fabricate data, metrics, predictions, SHAP values, training logs or research results. Claim execution only with evidence. Diagnose blockers and record what remains.
- Keep final test data outside all fitting, preprocessing fitting, tuning and calibration. Never use final-test metrics to select settings. Exclude target-derived features. Fit preprocessing only on training data, including within every CV fold.
- Use fixed documented seeds and save important experimental results.
- Use Windows-compatible, CPU-friendly configurations. Default to at most two workers, avoid nested parallelism and keep models and search grids modest.
- Preserve raw dataset bytes. Avoid changing unrelated files. Update PROJECT_STATUS.md after each phase.

## Autonomous execution

Execute each script and verify its actual outputs. Run relevant tests after each task. On failure, inspect the traceback, identify the cause, make the smallest correct repair, rerun the operation and run regression tests. Attempt up to three evidence-based repair cycles. Continue safely from completed checkpoints and avoid repeating unchanged failures or expensive computations. Escalate genuine blockers involving permissions, missing data, manual intervention or important research decisions. Record failures, execution logs and important results. Preserve meaningful tests and actual ML functionality. Keep CPU and memory use reasonable. Limit parallel workers to two by default and avoid nested parallelism. Deliver technical project documentation only. Academic papers, reports and slide decks are outside scope.
