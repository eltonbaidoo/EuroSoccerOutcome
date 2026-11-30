# Run and reproduce the completed study

The completed paper is `output/pdf/CSC461_Final_Report.pdf`; the eleven-slide presentation is `output/pdf/CSC461_Final_Presentation.pdf`. Their editable sources are in `output/latex/`. Compiled coursework stays local; the builder, aggregate evidence and figures are shared in GitHub. Elton Baidoo and Raymond Owusu-Ansah are credited. The repository remains private at the user's request.

## View the results without retraining

Read `reports/final/comparison.csv`, `reports/final/seed_summary.json`, and `reports/final/market.json`. The full paper figures are under `reports/final/figures/`. Neural summary rows are means across seeds, not ensemble predictions. The pre-test frozen manifest is `reports/final/selection.json`; `evaluation_receipt.json` records its hash and the completed final evaluation. The original November 18 progress report describes an earlier snapshot.

## Reproduce in a fresh checkout

Use Python 3.12 and a working LaTeX installation with pdflatex and Beamer. The measured environment is pinned in `reports/final/requirements-lock.txt`; the direct dependencies are in `requirements-modeling.txt`. The installed torch wheel was for macOS ARM64; resolve an appropriate wheel for another platform rather than copying a virtual environment.

```sh
git clone --branch feat/project-update https://github.com/eltonbaidoo/EuroSoccerOutcome.git
cd EuroSoccerOutcome
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-modeling.txt
python scripts/download.py
python scripts/pipeline.py
python scripts/build_reports.py
python -m unittest discover -s tests -v
```

Respect source usage terms. Existing local users should reuse cached data and skip downloads/rebuilding unless inputs change. Predictions, records and weights are deliberately not redistributed.

The published aggregates already include a frozen selection. For an independent reproduction, preserve that snapshot in the ignored experiment folder before generating a new run:

```sh
mkdir -p experiments/reproduction_reference
cp -R reports/final experiments/reproduction_reference/published_final
mv reports/final/selection.json experiments/reproduction_reference/published_selection.json
mv reports/final/final_metrics.json experiments/reproduction_reference/published_final_metrics.json
python scripts/final_experiment.py develop
python scripts/final_experiment.py evaluate
python -m unittest discover -s tests -v
python scripts/plot_final_results.py
python scripts/build_final_report.py
```

Use these steps in a fresh checkout, which has no local checkpoints. Do not move the guards in an existing completed run merely to tune on its test outcomes. This reproduction reruns a fixed published protocol; the historical test is no longer unseen evidence for choosing new models. Compare results with the preserved reference, allowing for platform differences. Future model improvements need a new untouched evaluation period.

## Rebuild documents in the current completed workspace

```sh
source .venv/bin/activate
python scripts/build_final_report.py
```

This reads aggregate evidence and existing figures; it does not train or rescore the test set. To regenerate figures, run `python scripts/plot_final_results.py`; that requires the private, locally saved test predictions. Opening the generated PDFs is the normal way to view the final deliverables. This project is a reproducible research pipeline, not a deployed forecasting website.

## Before submission

- Read the final paper and verify it represents your understanding and your collaboration.
- Arrange assessor access to the private repository. The rubric requests public code access; privacy was explicitly retained, so do not assume the private URL satisfies that requirement.
- The code and data summaries are pushed; raw records, predictions, weights and compiled PDFs stay local.
- Confirm any separate final-report formatting requirements not supplied in the rubric. The progress-update page limit is not a final-report limit.
- Upload the PDF through the course submission system yourself. No submission or attendance has been performed by these scripts.
