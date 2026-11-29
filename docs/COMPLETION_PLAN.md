# Completion plan

Prepared November 29, 2026 for Elton Baidoo and Raymond Owusu-Ansah. This is the current execution plan; it supersedes the expired dates in the November 18 progress update. It does not claim the experiments below have been completed. The template's final-report deadline is November 29; remaining work must be described honestly if it cannot be finished before submission.

## Execution outcome, November 29

The core MLP/GRU study, calibration, frozen final evaluation, figures, final paper, presentation and reproducibility instructions are completed. All 27 local tests pass. See `STATUS.md` and `FINAL_REVIEW.md` for actual results and deferred extensions. The ordered plan below is retained as the pre-execution scope, not current outstanding work. Repository privacy is retained at the user's explicit request; submission and assessor access remain user actions.

## Starting point

Data preparation is complete: 100 league-season files, 36,263 eligible matches, prior-date features, training-only preprocessing, sequences and separate odds. Fixed logistic regression reaches 52.58% development accuracy versus 44.44% always-home accuracy, but identifies only 8/892 draws. Saved evidence is under `reports/baselines/`. The recorded 19-test pass is from November 18. PyTorch, XGBoost and matplotlib are not installed in the repository environment; cached input arrays and odds are available.

## Execution order and completion gates

| Step | Work | Completion evidence |
|---|---|---|
| 1. Verify inputs and environment | Install pinned modeling/plotting dependencies, check cached input hashes and row alignment, run existing tests, record environment. Reuse existing downloads. | Passing relevant tests with skips disclosed; environment snapshot; input hashes. |
| 2. Finish simple comparisons | Reuse existing fixed logistic setup; add learned three-class Elo-only mapping and normalized bookmaker probabilities. Keep always-home and training-frequency references. | Reproducible validation table and complete-odds cohort counts, with H/D/A class order checked. |
| 3. Train the primary neural model | PyTorch MLP, 260 inputs, hidden layers 128/64, ReLU, dropout 0.2, Adam 0.001, batch size 256, up to 100 epochs, patience 10. Restore the best development-loss checkpoint. Use seeds 42, 123 and 2026. Compare ordinary cross-entropy with inverse training-class-frequency weights. | Per-seed configs, learning curves, checkpoints, probabilities and validation metrics; explicit draw recall. Select the loss variant by mean development log loss, not draw recall alone. |
| 4. Complete the sequence comparison | Shared 32-unit GRU over each team's last ten matches, measurement masks and sequence lengths, then a 64-unit head. Use the same seeds, cohorts, epoch cap and early-stopping rule. Test padding and empty histories. | Three seeded runs, sequence-mask tests and fair validation comparison with the MLP. |
| 5. Freeze choices and calibrate | Freeze selected variants, seeds, preprocessing, cohort rules and model hashes in a selection manifest before final-test access. Fit one positive scalar temperature per trained neural model on 2020/21 only. | Frozen manifest; calibration-period before/after log loss; no tuning on final-test labels. Use a positive parameterization and identity fallback if optimization fails. |
| 6. Evaluate once | Run the predeclared models on the 7,153 final-test matches. Report individual-seed results and mean/dispersion, with seed 42 as the predeclared representative for figures. Keep calibrated and uncalibrated results. | Full-cohort and common-odds tables; per-class, league and season metrics; paired date-block bootstrap intervals for model log-loss differences. No model revision based on final-test scores. |
| 7. Explain and visualize | Produce confusion matrices, class-wise reliability and ROC curves, learning curves, seasonal comparisons and an architecture diagram. Run development-only permutation importance and a no-shot-feature MLP ablation. | Labeled figures with cohort sizes, honest failure analysis and importance caveats for correlated features. |
| 8. Write the final submission | Build LaTeX and PDF with motivation, verified related work, data, methods, measured results, discussion, limitations, conclusion, APA references and reproducibility link. Include Elton Baidoo and Raymond Owusu-Ansah; use no em dashes. | All quantitative statements trace to saved output; rendered PDF checked for clipping, references and rubric coverage. Do not assume the progress update's two-page limit applies to the final report. |
| 9. Package and share | Update README, status and rubric checklist. Add a concise presentation outline and Q&A notes. Commit code, configurations, aggregate results and figures; push to the existing branch. | Clean staged diff, successful push, runnable instructions and local PDF/LaTeX links. Keep records, odds files, weights and compiled coursework local under existing repository rules. |

## Fixed information contract

- Train: 2005/06 through 2017/18, 23,733 rows. Development selection: 2018/19 through 2019/20, 3,551 rows. Calibration: 2020/21, 1,826 rows. Final test: 2021/22 through 2024/25, 7,153 rows.
- Fit preprocessing, vocabularies and class weights using training data only. Existing full training preprocessing is unsuitable for earlier expanding folds; refit it for any added fold or excluded-league experiment.
- Each feature uses strictly prior calendar dates. Historical outcomes from earlier test dates may enter later covariates under the fixed rolling one-match-ahead protocol, but never update trained model parameters.
- Primary inputs exclude odds. Evaluate each complete bookmaker triplet independently; never impute odds or mix bookmakers. Score each model on the exact same complete-odds intersection. Keep closing and pre-closing columns separate and disclose that precise quote timestamps are unavailable.
- Primary selection metric: natural-log multiclass log loss. Also report accuracy, macro F1, per-class recall, Brier, RPS and guarded one-vs-rest AUROC. Do not assign arbitrary probabilities to the hard always-home baseline.
- Bootstrap by match date, using paired model predictions and 1,000 fixed-seed replicates. State that date blocking does not eliminate all serial dependence between team histories.

## Scope and fallback

The smallest defensible completed study is a trained MLP compared with logistic regression and simple baselines, with untouched final evaluation and an evidence-based final report. A neural model does not need to beat the baseline to answer the research question.

Prioritize steps 1-3 and 5-9 if the deadline prevents the GRU comparison. State explicitly that sequence value remains unanswered if step 4 is omitted. Do not spend the report-writing window on a broad architecture search.

The full original proposal additionally includes XGBoost, team embeddings, expanding folds, five held-out-league retrainings, burn-in sensitivity and COVID-history sensitivity. These are extensions after the primary comparison; record any omitted experiment as a scope reduction, not completed work. Per-league breakdowns are not substitutes for held-out-league retraining. Filtering COVID seasons is not a rebuilt-history experiment. External UCI/Kaggle data and transformers are outside the completion priority.

Dependency fallback: if PyTorch cannot be installed, use a scikit-learn MLP with an explicit epoch loop and the fixed chronological development cohort for checkpoint selection. Do not enable its internal random validation split. Document the architecture/optimizer change and omit unsupported dropout claims. GRU remains unfinished in that fallback.

If a run fails, preserve its configuration and failure log. Fix implementation errors and rerun affected checks. After final-test evaluation, disclose any correctness-driven rerun and avoid performance-driven tuning.

## Time and collaboration

Budget approximately 1-2 hours for setup/baselines, 2-4 hours for MLP experiments, 2-4 hours for GRU, 1-2 hours for calibration/evaluation, and 2-4 hours for figures/report review. These are planning estimates, not promised runtimes; the full extension list requires more time. Preserve at least two hours for writing and verification.

Elton and Raymond should confirm actual contributions before adding a contribution statement. No individual ownership or completed work is invented here. By default use one AI agent to limit tokens and compute. Do not submit coursework, invite collaborators or change repository visibility automatically. Before assessment, resolve code access because the rubric requests a public code link and the repository was last recorded as private.

## Definition of done

- At least one actual neural model and the declared baselines are evaluated under the frozen protocol.
- Results, uncertainty, poor draw performance and any negative findings are explained accurately.
- Meaningful preprocessing, partition, metric, checkpoint and sequence tests pass where applicable.
- Final LaTeX/PDF and presentation preparation material exist and have been reviewed.
- Reproduction instructions, aggregate evidence and code are pushed; exclusions and unfinished extensions are explicit.
- Gradescope submission and classroom attendance remain user actions, with no completion claimed without confirmation.
