# CSC/DSP 461 rubric alignment

Source: user-supplied `projectRubricdocx.pdf`, titled “Rubric for Final Project Presentation and Report - CSC/DSP 461 - Fall 2026,” reviewed November 18, 2026. The source PDF remains local and is not published here. This checklist summarizes assessment criteria; it does not authorize submission, change authorship or establish work as completed.

## November 29 final evidence

The core experimental study and final paper are now complete. `reports/final/` contains baseline and three-seed neural comparisons, probability metrics, calibration, common-odds results, uncertainty and figures. `scripts/build_final_report.py` builds the nine-page final paper and eleven-slide presentation. All 27 local tests passed. See `docs/FINAL_REVIEW.md` for claim-evidence checks and explicit deferred experiments. The two-page progress update was prepared earlier; its submission is unverified.

The user chose to keep GitHub private, so code-access compliance remains unresolved until the assessor can access it or the instructor accepts that arrangement. Submission, Q&A delivery and attendance are not completed by generating files.

## Original November 18 grading checklist (historical)

| Component | Points | What the rubric asks for | Current evidence / remaining work |
|---|---:|---|---|
| Report: motivation | 10 | Clear, substantial problem; inputs, outputs and ML task; social/scientific value | Proposal/plan define calibrated three-class soccer forecasting. Write the final motivation and clearly explain uncertainty and scientific value. |
| Report: introduction | 5 | Relevant background and citations to previous work | Still needed: concise literature review with verified sources and consistent APA references. Provider documentation alone is not the research background. |
| Report: methods and experiments | 20 | Appropriate models/metrics; graphs and summary statistics; clear, commented, correct code via GitHub or another public link in the report | Data pipeline, tests, schema and aggregate quality evidence are ready. Training, evaluation, model comparison plots and final code-access link remain. Private repository access is not automatically a public link. |
| Report: discussion | 10 | Explain how the model answers project questions; baseline comparisons identified as a bonus | Planned historical, classical and market baselines. Write findings from actual experiments, including failure cases and limitations. |
| Report: structure and organization | 5 | Concise, organized, error-free writing and clear graphics | Final report not written. Use the outline below and check graphics/captions. |
| Presentation: organization | 7 | Problem, data, modeling choice/justification, results, discussion and implications | Plan exists; slides and actual results still needed. |
| Presentation: Q&A | 3 | Demonstrate understanding | Prepare explanations of leakage, odds separation, draw prediction, calibration, chronological splits and limitations. |
| Presentation: quality | 5 | Professional slides with clear graphics, free of errors | Not yet created. |
| Presentation: participation | 5 | Present at others' presentations on Dec 1 and Dec 8 | Future student attendance; no completion claimed. These dates are participation requirements, not inferred submission deadlines. |
| Proposal | 15 | Submitted and included all sections | Proposal was supplied as a reference. Submission status has not been verified. |
| Progress report | 15 | Included all sections and substantial progress | Substantial data progress is documented here; the course-specific progress report has not been assembled/submitted. Obtain its required section instructions before claiming compliance. |
| Total | 100 | Report 50%; presentation 20%; proposal 15%; progress report 15% | This is a planning checklist, not a predicted grade. |

## Final report outline

1. Motivation and problem definition: H/D/A classification, pre-kickoff inputs, calibrated outputs, scientific value.
2. Background and related work: cited forecasting methods, ratings, probabilistic evaluation and calibration.
3. Data and methods: provenance, source usage, coverage/missingness, exclusions, temporal feature contract, splits, baselines and neural architectures.
4. Experiments and results: reproducible configs/seeds, selection/calibration periods, probability metrics, per-class/season results, common-odds comparisons and uncertainty.
5. Discussion: answer each research question; compare baselines; explain calibration, limitations, generalization and negative results.
6. Conclusion, references and reproducibility link: clear scope of conclusions, verified runnable code, and limitations of data sharing.

## Presentation outline

Problem and motivation → data and leakage safeguards → baseline/model choices → actual results and calibration → implications and limitations → Q&A. Add comparisons and figures only after experiments produce evidence. Prioritize methods/experiments for implementation time because that section has the largest report allocation.

See `PROJECT_PLAN.md` for M1-M5 implementation steps and `STATUS.md` for the next bounded task. Do not invent results, attendance, feedback or submission records to fill this checklist.
