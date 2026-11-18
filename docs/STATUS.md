# Current handoff

Updated: 2026-11-18. Owner: Elton Baidoo. Scope: CSC 461 soccer outcome forecasting; collaborate on one milestone at a time.

## Completed and verified

- M0 data foundation: all 100 requested source CSVs, five leagues, 2005/06-2024/25.
- 36,271 clean archive records; 36,263 model-eligible records after eight documented exclusions.
- 130 pre-match numeric features (260 columns with missingness flags), ten-match histories, Elo, chronological splits, train-only preprocessing and separate odds.
- Main cohorts: 23,733 training; 5,377 validation; 7,153 test.
- Twelve tests passed with generated data present; six audit-notebook code cells executed successfully during preparation. Committed notebook outputs are cleared.
- France-held-out preprocessing checked: 18,794 train / 4,338 validation / 1,372 test; held-out team IDs map to unknown. This is data preparation, not a trained model result.
- Data quality report, dataset card, provenance/usage notes, milestone plan and rubric alignment prepared.

## Next task: M1 metrics and baselines

Proposed scope for the next collaborative session, not work already performed:

1. Add a shared evaluator for H/D/A probabilities: accuracy, macro F1, log loss, multiclass Brier (sum over classes) and RPS (H-D-A order).
2. Add home-win classification and smoothed training-class-frequency probability baselines; then logistic regression and a training-fitted three-class Elo mapping.
3. Evaluate on development/validation data first. Produce ID-keyed predictions and a separate common-odds-cohort comparison. Preserve the final test for the locked evaluation.
4. Hand-check metric examples and run relevant tests; document conventions and actual results.

Suggested ownership if the user requests parallel work: one worker owns metric functions/tests; another researches a concise background section with citations. The coordinator integrates baseline training. No contributors or agents are currently assigned or running.

## Not yet done

No predictive models trained, hyperparameters selected, calibrated forecasts evaluated, final-test performance published, external Kaggle validation run, report/presentation submitted, or friend invited. Do not represent the dataset counts as accuracy results.

## Constraints and open decisions

- Raw/processed data and odds stay local and ignored; a new clone downloads once using `scripts/download.py`.
- Provider definitions and missingness vary by era; exact historical publication timestamps are unavailable. Known resumed/ambiguous fixtures are excluded, but the historical exception review is not exhaustive.
- Repository is private; sharing requires collaborator access. The final rubric requests a public code link; visibility/access is an owner decision.
- Proposal states an individual project. Clarify any change to the academic authorship/scope before modifying that statement.
- Confirm course submission dates separately. Rubric lists presentation participation on Dec 1 and Dec 8; these are not inferred report deadlines.

## Decision log

- 2026-11-18: Keep historical odds separate, use prior-date features, and retain conservative modeling exclusions.
- 2026-11-18: Publish reproducible code and aggregate progress; preserve existing private visibility and exclude third-party row-level data.
- 2026-11-18: Use compact agent briefs, explicit ownership and one default agent to control context/token usage.
