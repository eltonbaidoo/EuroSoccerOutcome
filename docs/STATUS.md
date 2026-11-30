# Current handoff

Updated November 29, 2026. Authors: Elton Baidoo and Raymond Owusu-Ansah. Branch: `feat/project-update`.

## Completed core study

- Data: 100 league-season CSVs, 36,271 cleaned archive records and 36,263 model-eligible matches; prior-date features, train-only preprocessing, separate odds and masked sequences.
- Classical models: always-home, smoothed class frequencies, logistic regression and learned three-class Elo mapping.
- Neural experiments: ordinary and class-weighted MLP across seeds 42/123/2026; GRU across the same seeds; one no-shot MLP ablation. Ordinary loss selected using mean development log loss.
- Pre-test freeze: commit `62c4f99`; selection manifest stores input and checkpoint hashes. Calibration used only 2020/21. Final test evaluated once under the frozen protocol.
- Final test: 7,153 matches. Logistic accuracy 53.32%, log loss 0.9839. Three-seed raw MLP means: 52.81%, 0.9857; raw GRU: 52.94%, 0.9835. Calibrated mean losses: MLP 0.9845, GRU 0.9839. Representative paired neural-versus-logistic intervals include zero; no clear neural advantage established.
- Draw limitation: logistic correctly classifies 15/1,815 test draws; seed-42 MLP 0 and GRU 1. Calibrating probabilities preserves labels.
- Market benchmark: Bet365 pre-closing 0.9689 log loss on 7,152 complete rows; Pinnacle closing 0.9660 on 7,153 rows. Model comparisons use identical respective cohorts and disclose quote timing.
- Evidence: per-run configs/curves, calibration, common-odds comparisons, class/season/league metrics, date-block intervals and development permutation importance under `reports/final/`.
- Verification: 27 tests pass without skips in the data-backed local run, including independent saved-prediction metric checks.
- Delivery: nine-page final report and eleven-slide presentation with editable LaTeX under `output/`; rendered and inspected. Both authors included; no em dashes. Builders, aggregate evidence and figures are versioned. `docs/FINAL_RUN.md` explains reproduction and `docs/PRESENTATION_NOTES.md` supports delivery.

## Explicit scope reductions

XGBoost, team embeddings, expanding folds, excluded-league retraining, burn-in sensitivity and COVID-history rebuilding remain deferred. Season/league breakdowns are descriptive slices, not substitutes for those experiments. No external Kaggle/UCI dataset was merged. The core study is complete; the full original extension list is not.

## Submission and sharing

The user explicitly chose to keep GitHub private on November 29. Arrange assessor access separately because the rubric requests a public code link. No Gradescope submission, invitation, visibility change or classroom attendance is claimed. Course deadlines and any additional report-format instructions must be checked by the students.

Raw records, record-level predictions, odds and weights remain local. The audit notebook's execution outputs are preserved in the working tree; its source cells are unchanged and those outputs are excluded from commits. The November 18 progress report and `reports/baselines/` are historical snapshots, not the final results.

## Future work rules

Do not tune on the final-test outcomes now reported. New model selection needs a fresh evaluation period. For fixed-protocol reproduction use `docs/FINAL_RUN.md`; automatic overwrite guards protect completed runs. No new downloads or broad sweeps are needed to view or rebuild the completed paper.

Rubric-fixes integrated November 29: final report rebuilt to nine pages and presentation to eleven slides. Added references checked; slide eligible league counts corrected to E0 7,600, SP1 7,600, I1 7,594, F1 7,350 and D1 6,119. New-information benefits are framed as an untested hypothesis. Training and plotting behavior is unchanged (AST comparison excluding docstrings). Repository remains private by explicit user instruction; assessor access and Dec 1/Dec 8 attendance remain student responsibilities.
