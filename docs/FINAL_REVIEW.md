# Final evidence and writing review

November 29, 2026. Completed artifacts: nine-page paper, eleven-slide presentation and editable LaTeX, with both authors and no em dashes. The scientific scope is a completed core study, not completion of every original extension.

## Outline and paragraph roles

1. Abstract and motivation: identify the forecasting problem and state the measured outcome.
2. Related work: statistical football forecasting and temperature scaling supply context, not reproduced superiority claims.
3. Data and protocol: define cohorts, provenance, information limits and architectures.
4. Results: development selection, frozen comparison, uncertainty, class failure, calibration and market evidence.
5. Discussion: answer the questions, respond to overfitting feedback and disclose scope reductions.
6. Conclusion and reproduction: summarize supported conclusions and link the versioned evidence.

## Claim-evidence map

- Claim: 36,263 eligible matches and strict date cutoffs. Evidence: `reports/summary.json`, preprocessing manifest and pipeline tests. Status: supported subject to retrospective-source limitations.
- Claim: 53.32% logistic test accuracy, neural means 52.81% and 52.94%. Evidence: `reports/final/final_metrics.json`, `seed_summary.json`, independent saved-prediction checks. Status: supported for the declared cohort.
- Claim: no clear neural improvement over logistic. Evidence: small measured loss differences and representative paired intervals in `paired_intervals.json`. Status: appropriately limited; not equivalence or a universal claim.
- Claim: market probabilities score better. Evidence: `market.json`, separately aligned complete-odds cohorts and quote-timing caveat. Status: supported within those cohorts.
- Claim: weak draw recall. Evidence: test confusion matrices and class reports. Status: supported; not hidden by accuracy.
- Claim: calibration has mixed temporal effects. Evidence: `calibration.json` and three-seed test summary. Status: supported; “calibrated” denotes a fitted procedure, not perfect reliability.
- Claim: no-shot ablation and permutation effects. Evidence: development-only run and `development_importance.json`. Status: exploratory and explicitly not causal.
- Claim: no test-driven tuning. Evidence: pre-test selection commit `62c4f99`, checkpoint/input hashes and `evaluation_receipt.json`. Status: recorded protocol and execution; final report does not invent additional unseen-data tests.

## Five-dimension self-review

1. Contribution: a reproducible empirical comparison and honest negative finding, not a novel neural architecture. No novelty claim added.
2. Writing clarity: stable H/D/A labels, counts, metrics and cohort definitions; means are distinguished from ensembles and uncertainty intervals.
3. Experimental strength: three neural seeds, simple baselines, market benchmark and a development ablation. One final holdout and limited tuning constrain generality.
4. Evaluation completeness: main comparison, calibration, draw failures, ROC/reliability, season/league slices and bootstrap. Unfinished proposal extensions are named, not disguised as completed tests.
5. Method soundness: preprocessing and histories obey the temporal contract; padding and calibration tests pass. Provider corrections and cross-date dependence remain limitations.

## Verification and boundaries

- 27 tests passed without skips in the local data-backed run, including independent sklearn comparison against saved final predictions.
- Report and slide PDFs compiled, rendered and visually inspected. No overfull-box or unresolved-reference warnings; final text checked for em dashes.
- Initial development launch stopped before fitting because a metadata guard expected `train` instead of the source's exact `train (season_start <= 2017)` description. The guard was corrected before the recorded experiment; no performance-driven retraining occurred.
- Sources were treated as reference material. No apparent prompt injection was observed in the rubric, template or related-work material inspected; this is a scoped observation, not a guarantee about every historical attachment.
- Raw/processed records, prediction files, weights and compiled coursework remain local. Notebook execution outputs are preserved locally and excluded from commits.
- Repository remains private at the user's explicit request. Assessor access and course submission are still user actions.

Rubric-fixes integrated November 29: final report rebuilt to nine pages and presentation to eleven slides. Added references checked; slide eligible league counts corrected to E0 7,600, SP1 7,600, I1 7,594, F1 7,350 and D1 6,119. New-information benefits are framed as an untested hypothesis. Training and plotting behavior is unchanged (AST comparison excluding docstrings). Repository remains private by explicit user instruction; assessor access and Dec 1/Dec 8 attendance remain student responsibilities.

## Submission review of the revised paper

1. **Contribution.** The research question now identifies the two fitted models and their inputs. Isolating the effect of match order would require a controlled ablation.
2. **Clarity.** The motivation explains why all three probabilities matter. The metric definition specifies the squared cumulative errors used for RPS.
3. **Experimental strength.** Table 5 now covers both raw and temperature-scaled seed-42 comparisons from `paired_intervals.json`. All four intervals span zero. Table 4 reports the separate variation across three training seeds.
4. **Evaluation completeness.** The discussion reports the number of correctly identified draws among 1,815. The true-draw row of each saved confusion matrix gives 15 for logistic regression, zero for the representative MLP, and one for the representative GRU.
5. **Method and scope.** Each claim concerns the fixed chronological test cohort. Per-date bootstrap uncertainty is conditional on the chosen fits. The manuscript uses previously saved results throughout.

The rebuilt nine-page report was checked for page layout, author names, and resolved table references.

## Full prose rewrite, November 30

The final report was rewritten for readers learning the project from the beginning. The original submission date remains on the title page. Required headings, tables, figures, references, author names, the confirmed overlap statement and the reflection are retained.

### Outline and paragraph roles

- Motivation introduces the practical uncertainty, defines the three outcomes, then states the research questions.
- Related work explains the statistical, machine-learning and calibration context.
- Data description explains coverage, cleaning, features and the purpose of the four time partitions.
- Methods motivates each baseline and neural representation, then defines selection, calibration, metrics and uncertainty.
- Experiments presents development decisions, final comparisons, draw failures, calibration, market comparisons and the ablation.
- Discussion and conclusion answer the research questions and identify limitations and next research questions.
- Overlap and reflection document the authors' confirmed course scope and reported classroom experience.

### Evidence and five-part self-review

- Contribution is a measured comparison of model families. The prose makes no new superiority claim.
- Clarity is improved through definitions of probability forecasts, recall, macro F1, calibration and bootstrap resampling. Paragraphs introduce a topic and then explain its role or evidence.
- Experimental strength is represented by the saved three-seed summaries and paired intervals. All headline values were checked against the existing evidence, and computed table generation is retained.
- Evaluation completeness includes the preserved probability, classification, market and per-season/league outputs. Deferred experiments remain explicit.
- Method soundness is explained through earlier-date histories, training-only preprocessing, development selection and calibration. Model comparisons acknowledge architecture and input differences.

Claims about accuracy and log loss are supported by `final_metrics.json` and `seed_summary.json`. Claims about uncertainty are supported by `paired_intervals.json`. Draw-count claims are supported by the saved confusion matrices. Classroom and overlap statements are supported by the authors' conversation statements.

The PDF compiled to ten pages without overfull boxes or unresolved references. All ten pages were rendered and inspected. Text extraction confirmed both authors, required sections and no em dashes. The updated page mapping is motivation/target 1, dataset 2, inputs 2-3, methods 3-4, metrics/results 3-8, overlap/reflection 10.
