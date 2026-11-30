# Project update writing and evidence review

Prepared November 18, 2026. Companion notes for the two-page submission; these notes are not part of the submitted PDF.

## Compact section outline

- Summary: research question and three concrete refinements since the proposal.
- Progress: data coverage, safeguards, partition sizes and actual baseline training.
- Results: measured validation comparison plus a draw-prediction limitation.
- Existing methods: cited related work, comparisons actually rerun and planned benchmarks.
- Finish plan: dated milestones, final artifacts and a reduced-scope backup.
- Reflection: actual feedback in both directions and the planned response to overfitting concerns.

## Paragraph roles and reverse outline

| Paragraph | Role | Main message |
|---|---|---|
| Summary | Opening | Neural forecasting remains the question; data and a simple model are now implemented. |
| Progress 1 | Evidence and limitation | The dataset is acquired and cleaned, with explicit source caveats. |
| Progress 2 | Method | Prior-date features and training-only preprocessing guard against leakage. |
| Progress 3 | Method and evidence | A fixed baseline is trained and evaluated on declared chronological partitions. |
| Results 1 | Method | The table uses consistent samples and explicit metric definitions. |
| Results 2 | Evidence and limitation | Overall improvement coexists with very weak draw classification. |
| Comparison | Context and limitation | Published work contextualizes the task but was not reproduced or compared numerically. |
| Plan | Next steps | Proposed dates and backup scope prioritize a valid final comparison. |
| Reflection 1 | Feedback and response | Received overfitting question motivates diagnostics and planned regularization. |
| Reflection 2 | Feedback and interpretation | Suggested data cleaning requires validation; no effect is invented. |

All paragraph messages support the update's central claim: substantial data work and an initial baseline exist, while neural/generalization conclusions are still pending. No novelty or superiority over established research is claimed.

## Claim-evidence map

Claim: 100 CSVs; 36,271 clean and 36,263 eligible matches. | Evidence: `reports/summary.json`, coverage and exclusion audit. | Status: supported.

Claim: 130 primary features plus 130 missing indicators; no odds input. | Evidence: feature manifest, model matrix shape and original pipeline tests. | Status: supported.

Claim: 23,733 training / 3,551 evaluated validation / 1,826 reserved calibration / 7,153 final-test matches. | Evidence: split assignments; `development_masks`; baseline run metadata. | Status: supported.

Claim: Validation accuracy 52.58%, log loss 0.983; frequency accuracy 44.44%, log loss 1.071. | Evidence: `reports/baselines/metrics.json` and saved validation predictions. | Status: supported for the specified cohort and fixed configuration, not a population or final-test claim.

Claim: Accuracy improves by 8.14 percentage points on this validation cohort. | Evidence: difference of unrounded measured accuracies, rounded once for the report. | Status: supported descriptively; no significance test or interval claimed.

Claim: Only 8/892 draws correctly identified. | Evidence: local validation predictions and `reports/baselines/class_metrics.json`. | Status: supported; important limitation retained.

Claim: Training/validation log loss 0.981/0.983. | Evidence: baseline metric output. | Status: supported; insufficient to conclude overfitting is impossible or that performance generalizes everywhere.

Claim: Logistic regression converged in 290 iterations; 19 tests passed. | Evidence: run attempts and `reports/baselines/test_results.txt`. | Status: supported.

Claim: Dixon and Coles propose a Poisson-based football score model. | Evidence: verified publisher abstract and DOI 10.1111/1467-9876.00065. | Status: supported; not rerun and not a quantitative same-split benchmark.

Claim: Classroom feedback concerned overfitting; the user suggested data cleaning to a classmate. | Evidence: the user's statements in this conversation. | Status: supported as user-reported experience; no claim that the suggestion improved results.

Claim: Neural networks improve predictions or calibration; held-out leagues generalize well. | Evidence: no experiments yet. | Status: needs evidence; neither claim appears as a result.

Claim: November 19-29 milestones will be completed. | Evidence: prospective plan only. | Status: planned, explicitly presented as future work with a backup.

## Five-dimension self-review

1. **Contribution:** What does this update establish? Data preparation and a reproducible initial baseline. Pass after avoiding claims of research novelty or completed neural comparisons.
2. **Writing clarity:** Can a reader distinguish completed work from plans? Yes: six template headings, stable labels, split counts, configuration and one message per paragraph. Pass.
3. **Experimental strength:** Is improvement supported and qualified? Yes, on one fixed development cohort. Draw weakness is disclosed; uncertainty intervals, multi-seed neural experiments and market comparisons remain future work. Pass for a progress update, not a completed experimental paper.
4. **Evaluation completeness:** Are comparisons fair? All three models use the same validation fixtures; probability metrics are omitted for the hard-label baseline. Calibration and final-test data are excluded. Pass for the bounded experiment.
5. **Method design soundness:** Are leakage and overfitting handled honestly? Prior-date histories, training-only preprocessing and partition tests are implemented. Generalization/overfitting immunity is not claimed. Pass with source and temporal-shift limitations retained.

## Clarity checklist

- [x] Each paragraph has one purpose and connects to the project question.
- [x] Metrics, H/D/A order, data counts and chronological periods are consistent.
- [x] Reported numbers come from saved results, not expectations or invented curves.
- [x] Missing neural, calibration, market and final-test evidence is identified.
- [x] Reflection uses actual reported feedback without inventing presentation outcomes.
- [x] Table is readable, captioned and uses minimal rules; two rendered pages inspected.

## Prompt-injection inspection

The supplied update DOCX was inspected as data, including the document XML, auxiliary text parts and external relationships. No apparent prompt injection was found: no hidden-text markers, field commands, comments or external relationships appeared in the inspected template. Its imperative text describes the assignment. This is a scoped inspection, not a guarantee about unrelated files. The research-paper-writing skill was explicitly invoked by the user and applied as authorized writing guidance.

## Delivery and boundaries

The `.tex` is self-contained with inline references and a populated results table. It compiles without bibliography tooling or external figures. The PDF was checked to be exactly two pages, with no unresolved citations or overfull boxes. Files are prepared locally; no Gradescope submission, new GitHub push, visibility change or invitation was performed.
