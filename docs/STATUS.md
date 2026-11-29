# Current handoff

Updated: 2026-11-29. Owner: Elton Baidoo. Branch: `feat/project-update`. The November 18 LaTeX update is prepared locally; no coursework submission is recorded. This checkpoint packages the baseline implementation, aggregate evidence and report builder for GitHub. Compiled coursework stays local.

## Completed and verified

- M0: all 100 source CSVs, five leagues, 2005/06-2024/25; 36,271 cleaned records and 36,263 model-eligible matches.
- 130 numeric pre-match features (260 inputs with missingness flags), Elo, ten-match sequences, training-only preprocessing and separate odds. Original data safeguards preserved.
- M1 subset: hard always-home, Laplace-smoothed training-frequency probabilities and L2 multinomial logistic regression; fixed C=1, lbfgs, seed 42, no class weighting or hyperparameter search.
- Fit 23,733 training matches; evaluated 3,551 development-validation matches from 2018/19-2019/20. Calibration 2020/21 (1,826 matches) and final test (7,153 matches) were not evaluated.
- Logistic validation: accuracy 52.58%, macro F1 0.393, log loss 0.983, Brier 0.584, RPS 0.200. Frequency baseline: 44.44%, 0.205, 1.071, 0.648, 0.230. Always-home classification accuracy 44.44%.
- Converged in 290 iterations. Training/validation log loss 0.981/0.983; this is not proof of universal generalization. Only 8/892 validation draws correctly classified.
- Nineteen tests passed (12 original and 7 metric/partition tests). Measured results and environment are under `reports/baselines/`.
- Two-page LaTeX/PDF update includes the user's actual classroom feedback: overfitting question received; data-cleaning suggestion given to a classmate. Writing review and evidence map are in `docs/PROJECT_UPDATE_REVIEW.md`.
- Original notebook edits preserved. No new data downloads, score-based model selection, final-test prediction, or repository visibility changes.

## November 29 checkpoint

The latest saved model evidence remains the November 18 baseline run. No completed MLP, GRU, calibration, market comparison or final-test results were found in this checkpoint. The November 19-29 schedule in the progress update was a plan, not evidence of completion. The template final-report deadline is today; the final experimental comparison and final write-up remain outstanding. Existing notebook changes contain execution outputs only, with unchanged source cells; they are preserved locally and excluded from this commit. The recorded 19-test pass is from November 18, not a new test run.

## Next task

Follow `docs/COMPLETION_PLAN.md` for the ordered completion gates, frozen evaluation contract, deadline fallback and final artifacts. The plan is prepared; its remaining experiments have not yet been run.

Implement MLP training using the same information contract, with dropout/regularization and early stopping on development validation loss. Compare class-wise results, especially draw recall, and weighted versus unweighted training without spending the reserved calibration/final-test periods. The Elo-only fitted baseline, market comparison, GRU and broader robustness analyses remain future work.

## Reproduction

From a Python 3.12 environment: install `requirements-modeling.txt`; run `python scripts/train_baselines.py`, `python scripts/build_project_update.py` (requires pdflatex), and `python -m unittest discover -s tests -v`. Detailed version pins and input hashes accompany the results. Compiled coursework, predictions and weights are ignored by Git.

## Constraints

- Retrospective source corrections and incomplete suspension auditing remain limitations; domestic top-flight rest omits other competitions.
- Repository remains private. Arrange assessor/friend access separately; do not change visibility automatically.
- The original proposal was individual; the user requested Raymond Owusu-Ansah as co-author of the update. The update now uses plural wording and contains no em dashes. No submissions or collaborator invitations are claimed.
- Template final write-up date: November 29. Presentation-date conflict between template and rubric still needs course confirmation.
- Prior M0 dashboard/summary files are historical data-readiness evidence, not current model-training status.
