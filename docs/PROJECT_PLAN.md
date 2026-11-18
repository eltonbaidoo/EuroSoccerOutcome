# Implementation plan aligned with the CSC 461 proposal

Prepared November 18, 2026. This is an individual forecasting project: predict home win, draw or away win with calibrated probabilities using information available before kickoff. The central comparison is whether neural networks improve on simpler historical-performance baselines. It is not a betting system.

## Completed foundation

All five requested top divisions and all 20 requested seasons were acquired: England E0, Germany D1, Italy I1, Spain SP1 and France F1, 2005/06-2024/25. The package contains immutable downloaded inputs, checksums, cleaning code, separate odds, chronological cohorts, rolling features, Elo, ten-match sequences, train-fitted preprocessing, an executed notebook and quality reports. The exact final counts are in `reports/DATA_QUALITY.md`.

The proposal is the source of the research questions, feature families, model comparisons, split periods and evaluation deliverables. Small implementation refinements protect validity: whole-date history cutoffs, explicit missingness, training-only team IDs, separate market cohorts, and exclusion of known resumed or ambiguous administrative fixtures.

## Research questions and acceptance criteria

1. **Past performance signal:** compare home-win, empirical class-frequency, Elo, logistic regression, XGBoost and MLP models on the same chronological test matches. Report uncertainty, including negative results.
2. **Sequence value:** compare the MLP summary representation with a shared GRU or LSTM encoder reading each team's previous ten matches. Match training/validation cohorts and computational budget. Improvement means lower held-out log loss with consistent results across seeds and seasons, not just higher accuracy.
3. **Market comparison:** compare forecasts against normalized bookmaker probabilities on the exact same matches with complete odds. The main model never sees odds. Treat odds-input models as a clearly separate ablation.

## Data and input structure

**Tabular input:** rolling means over the last 5 and 10 retained matches for goals for/against, points, shots for/against and shots on target for/against; matching home-only/away-only venue histories; observation counts; Elo; days since last retained league match; prior retained matches this season; and calendar days since July 1 of the season. These yield 130 numeric features plus 130 missingness indicators. Results from the current match are labels or future history only.

**Sequence input:** two arrays of ten earlier matches, oldest first. Channels are goals for, goals against, points, shots for/against, shots on target for/against, home/away indicator, opponent's pre-match Elo and days before the forecast match. Retain both padding and measurement masks. Left-aligned histories have trailing padding; use sequence lengths or an attention mask and handle zero-history teams explicitly. Team embeddings use IDs learned from the training cohort only; unseen teams map to index 0.

**Elo:** initial 1500, K=20, home offset 60, annual retention 0.75. These are fixed starting assumptions, not tuned findings. Elo updates use H=1, D=0.5, A=0 after all predictions for the date. A three-class Elo baseline must learn an outcome mapping on training data; a binary Elo expectation alone is not a draw probability.

**Data limitations:** top-flight domestic fixtures omit cups, European matches and lower-division play. Returning/promoted clubs may have long gaps. The first season is left-censored; report a sensitivity analysis excluding the 2005/06 burn-in season from fitting/scoring while retaining it as history. Shots have source-definition changes, particularly Serie A from 2018/19. The archived CSVs are retrospective snapshots, not timestamped versions of each pre-match information set. The known-exception register is not an exhaustive historical suspension audit.

## Evaluation design

| Partition | Seasons | Use |
|---|---|---|
| Training | 2005/06-2017/18 | Fit weights, vocabulary, imputation, scaling and class weights |
| Validation | 2018/19-2020/21 | Model selection and early stopping; reserve 2020/21 for calibration after choices are frozen |
| Final test | 2021/22-2024/25 | One final comparison, per-season results and uncertainty |

Use expanding development folds: train through 2012/13 and validate 2013/14, then expand the training cutoff one season at a time through the 2017/18 validation fold. Refit all learned preprocessing inside every fold with `prepare_experiment.py`. Never shuffle to create data partitions. Training minibatches may be shuffled after a chronological partition is fixed.

Fix architecture and optimization choices from development folds and the 2018/19-2019/20 validation portion. Fit a probability calibration method, such as temperature scaling, only on reserved 2020/21 predictions. Save uncalibrated and calibrated results. The COVID-exclusion variant needs a separately reserved non-COVID calibration slice from development data because both 2019/20 and 2020/21 are excluded; predeclare it before comparing outcomes.

Evaluate as rolling one-match-ahead forecasts: an earlier match in the validation/test period can enter a later match's historical covariates after it has been played, while model parameters stay fixed. This is not a forecast of an entire season made at its start.

**League generalization:** repeat five runs, excluding one league from all weight fitting, tuning, calibration and preprocessing; evaluate it only in the 2021/22-2024/25 test period. Its earlier observed results may supply rolling histories. Unknown team IDs must be used, so also report a model without embeddings. Do not train on other leagues' future seasons to predict an earlier held-out season. This is a cross-league test within the same data provider, not an independent-source external validation.

**COVID sensitivity:** report all seasons and a variant excluding 2019/20-2020/21 as training/validation/evaluation examples where relevant. For post-COVID test features, distinguish (a) keeping earlier observed COVID histories, which is a cohort sensitivity, from (b) rebuilding histories and Elo without those seasons, which is a feature-history sensitivity. Do not call simple row filtering a fully COVID-free experiment. Empty-stadium dates are not directly supplied, so this is a season proxy, not an attendance-based causal analysis.

## Concrete milestones

Estimates are working sessions for one student, not course deadlines; confirm the actual presentation/submission date separately. Total core work after the delivered data foundation is approximately 27-37 hours.

| Milestone | Work and deliverable | Done when | Estimate / dependency |
|---|---|---|---|
| M0: Data foundation | Download, cleaning, features, sequences, splits, licensing notes, audit notebook | All source files cached; temporal and preprocessing tests pass; exclusions documented | Completed |
| M1: Baselines and metrics | Home-win classifier, smoothed train class prior, multinomial logistic regression, learned three-class Elo mapping, normalized market benchmark; shared evaluator | Predictions have IDs and H/D/A probabilities summing to 1; log loss, Brier, RPS, F1 and accuracy agree on hand-checked examples; common-odds cohort comparison works | 4-5 h; M0 |
| M2: Tabular models | XGBoost and PyTorch MLP; train-only preprocessing; early stopping; seed/config logging | Small bounded search completed using only development data; learning curves saved; each model has three seeded runs | 5-7 h; M1 |
| M3: Embeddings and sequences | MLP with team embeddings and shared GRU encoder; separate home/away hidden representations concatenated with optional Elo/rest summaries | Padding and measurement masks tested; unseen teams handled; identical model cohort used; three seeded runs | 6-8 h; M2 |
| M4: Robustness and calibration | Calibration, five league holdouts, COVID and feature-group ablations, burn-in sensitivity | No held-out league enters fitting; cohort definitions and calibration periods saved; uncalibrated/calibrated tables produced | 6-8 h; M2-M3 |
| M5: Final report and presentation | Lock choices; score final test once; figures, examples, interpretation and architecture diagram | Reproducible comparison table plus uncertainty, calibration/confusion/ROC/learning/season plots, limitations, APA references and reflection placeholder | 6-9 h; M4 |

## Model starting points

- **Logistic regression:** multinomial softmax with L2 regularization; tune a small C grid on chronological folds. Compare unweighted and train-frequency class-weighted loss because weighting can reduce calibration quality.
- **XGBoost:** modest depth (3 or 5), conservative learning rate, early stopping, multiclass probabilities. Keep a bounded search, for example six configurations.
- **MLP:** 260 inputs, hidden widths 128 and 64, batch normalization, ReLU, dropout around 0.2 and a three-logit head. Cross-entropy, Adam, learning rate 0.001 and patience 10 are initial choices. Never apply softmax before PyTorch cross-entropy.
- **MLP with embeddings:** append two small team embeddings (start at dimension 8). Learn unknown ID 0 through training-time team-ID dropout or use a fixed fallback; do not leave an untrained random unknown vector at inference.
- **GRU:** one shared 32-unit encoder for both teams, masked ten-match inputs, team embeddings and a 64-unit classification head. Supply missing-measurement indicators alongside scaled values. LSTM is a controlled alternative; do not promise both if time is short.

Use seeds 42, 123 and 2026; save model weights, library versions, configurations, train/validation curves and per-match probability files. Sequence models must not accidentally flatten padded zeros as played matches.

## Metrics, figures and interpretation

Primary metric: multiclass log loss. Also report accuracy, macro F1, per-class precision/recall/F1, and one-vs-rest AUROC with an explicit missing-class guard.

For class order H, D, A and one-hot target y:

- Log loss: mean of `-log(p_true)`, with a documented numerical clipping epsilon.
- Multiclass Brier: mean of `sum_k (p_k - y_k)^2`; range 0-2, with no division by 3.
- RPS: mean of `0.5 * sum_{k=1}^{2} (sum_{j<=k} p_j - sum_{j<=k} y_j)^2`; order H-D-A.
- Hard always-home predictions are an accuracy baseline. They give infinite un-clipped log loss on non-home results; do not hide that with an arbitrary probability vector. Use the separate smoothed training-frequency baseline for useful probability scoring.

Produce a table on all eligible test rows, and a second table on a common complete-odds intersection. Keep pre-closing and closing market comparisons separate. For decimal odds o, normalize `p_k=(1/o_k)/sum_j(1/o_j)` within one complete bookmaker triplet. Do not mix best odds from different bookmakers or impute missing odds.

Required visuals: confusion matrix, one-vs-rest ROC curves, class-wise reliability curves, training/validation learning curves, metrics by season, architecture diagram and probability bars for selected held-out examples. Use blocked bootstrap intervals by match date or season for paired model differences; avoid treating matches as independent draws without discussion.

Interpret the strongest selected model with permutation importance on a development holdout or carefully scoped SHAP. Compare form-only, Elo-only, no-shot, embedding/no-embedding and with/without-odds variants. Predeclare variants; do not repeatedly revise models after inspecting final-test performance. Report draw performance and calibration explicitly.

## Stretch work and minimum viable submission

Stretch: small transformer, goal-difference regression, and Kaggle European Soccer Database evaluation. The Kaggle data were not downloaded in this delivery; verify its own terms and team mappings first. Matches overlapping Football-Data are not independent external test examples. Deduplicate shared fixtures and define a genuinely unseen league/source/time cohort before claiming external generalization.

If time is constrained, deliver logistic regression, Elo, bookmaker baseline, one MLP and one GRU, with chronological evaluation and a clear limitations section. Prioritize valid probability comparisons over extra architectures. Complete the proposal's post-discussion reflection with the student's actual experience; do not invent feedback or results.
