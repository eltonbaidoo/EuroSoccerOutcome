# EuroSoccerOutcome

A reproducible soccer forecasting study by Elton Baidoo and Raymond Owusu-Ansah, completed November 29, 2026. The core study includes a five-league data pipeline, classical baselines, three-seed MLP and GRU experiments, temperature scaling, and a frozen final-test comparison. Logistic regression achieves 53.32% final-test accuracy; MLP and GRU average 52.81% and 52.94%. The study does not establish a clear neural advantage. Odds remain separate from primary model inputs.

**Jupyter notebook:** Open `notebooks/00_complete_project.ipynb` for the whole workflow, saved results, figures and document building. Install `requirements-notebook.txt` and select the repository `.venv` kernel. Expensive reruns are disabled by default.

**Start here:** [run/view the completed study](docs/FINAL_RUN.md), [final comparison](reports/final/comparison.csv), [current status](docs/STATUS.md), and [presentation notes](docs/PRESENTATION_NOTES.md). Final paper and slides are generated locally with `python scripts/build_final_report.py`; code, aggregate evidence and figures are versioned. The repository remains private by request.

Start with [the project plan](docs/PROJECT_PLAN.md), [the dataset card](docs/DATASET_CARD.md), and [the quality report](reports/DATA_QUALITY.md). Open `reports/data_quality.html` in a browser for the visual summary. `notebooks/01_data_audit.ipynb` contains the audit and loading walkthrough. Its cells were executed successfully during preparation; outputs are cleared in Git to keep reviews small. Recreate them with `python scripts/run_notebook.py` after the data build.

## Collaborate

Read [AGENTS.md](AGENTS.md) for concise AI-agent rules, [the current handoff](docs/STATUS.md) for the next task, [CONTRIBUTING.md](CONTRIBUTING.md) for the branch/review workflow, and [the rubric checklist](docs/RUBRIC_ALIGNMENT.md) for grading requirements. Work one milestone at a time and agree on scope before launching expensive model searches.

## Set up from GitHub

Python 3.12 was used. Source datasets, model arrays, odds and model weights are intentionally excluded from Git. On a fresh clone:

```sh
git clone https://github.com/eltonbaidoo/EuroSoccerOutcome.git
cd EuroSoccerOutcome
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-modeling.txt
python scripts/download.py  # first setup only; respect the source usage policy
python scripts/pipeline.py
python scripts/build_reports.py
python scripts/run_notebook.py
python -m unittest discover -s tests -v
```

After the first download, raw files are cached locally. This working clone already has a private ignored cache copied from the completed data preparation; it is not included on GitHub. The pipeline verifies their SHA-256 hashes and performs **no network calls**. It requires all 100 requested CSVs and fails rather than silently accepting a partial download. A fresh first download is `python scripts/download.py`; it retrieves 20 seasonal ZIPs serially, waits at least two seconds between requests, caches everything, and stops on network errors instead of retrying aggressively. Follow the source's current usage policy, limit automated download sessions to at most twice weekly, and do not schedule repeated history downloads. Ordinary rebuilds need no downloads.

## Which files to use

| File | Purpose |
|---|---|
| `data/processed/model_inputs.npz` | Finite standardized tabular and sequence arrays; preprocessing fitted on training seasons only |
| `data/processed/features_prematch.csv` | 130 interpretable numeric features, before imputation/scaling; join only by `match_id` |
| `data/processed/model_matches.csv` | Model-cohort metadata and labels; **contains post-match columns, never pass the whole table to a model** |
| `data/processed/matches_clean.csv` | Full cleaned archive, including flagged excluded matches |
| `data/processed/sequences_raw.npz` | Raw ten-match histories, padding mask, prior match IDs and dates |
| `data/processed/feature_manifest.json` | Ordered input allowlist, class mapping, Elo settings, fitted scalers, train-only team vocabulary |
| `data/processed/feature_audit.csv` | Latest history date for each team's features |
| `data/processed/odds_separate.csv` | All source bookmaker/market fields, kept outside primary inputs |
| `data/processed/odds_benchmarks.csv` | Separately normalized Bet365 pre-closing and Pinnacle closing probabilities; missing stays missing |
| `data/processed/split_assignments.csv` | Model-cohort chronological partitions and COVID-season flag |
| `data/raw/download_manifest.json` | Download URLs, archive members, sizes, UTC timestamps and checksums |
| `reports/source_schema.csv` | Every source column's availability and role for every league-season |
| `reports/excluded_matches.csv` | Conservative exclusions and reasons |

Load without pickle:

```python
import numpy as np
z = np.load('data/processed/model_inputs.npz', allow_pickle=False)
train = z['split'] == 'train'
X_train, y_train = z['X'][train], z['y'][train]
# y: H=0, D=1, A=2. Team IDs: unknown=0; home then away.
# Sequences: N x 2 teams x 10 past matches x 10 channels.
# Use sequence_mask for padding and sequence_observed for missing measurements.
```

Every numeric feature is explicitly engineered. Odds, current-match goals, shots, final/half-time results, source row numbers, match IDs and split labels never enter `X`. Missingness flags double the matrix width to 260. Team IDs are separate for embedding models. Histories span seasons but only include earlier retained top-flight matches; rest means days since the last such match, not all-competition recovery time.

## New folds and league holdouts

Do **not** reuse the pre-fitted main arrays for cross-validation. Refit preprocessing and the vocabulary for each training cohort:

```sh
python scripts/prepare_experiment.py --holdout-league F1 --output experiments/holdout_F1
python scripts/prepare_experiment.py --train-end 2012 --validation-start 2013 --validation-end 2013 --test-start 2014 --test-end 2014 --output experiments/fold_2013
```

The second command creates an optional 2014 monitoring partition; tune only on its 2013 validation rows when using the expanding development folds. The final 2021/22-2024/25 test set remains untouched by model selection. Holdout mode trains/tunes on four leagues and tests only the held-out league in the final test period. Earlier target-league match history is allowed as information known at forecast time, but never fits model weights, scaler statistics or team embeddings.

See `docs/USAGE_AND_PROVENANCE.md` for source attribution and reuse limits. No open redistribution license was found on the reviewed pages. Keep downloaded records private to this academic project; public repositories can contain scripts and aggregate reports rather than republishing third-party records.

## Reproduce the November 18 project update

With cached model inputs and Python 3.12, install `requirements-modeling.txt`, then run:

```sh
python scripts/train_baselines.py
python scripts/build_project_update.py
python -m unittest discover -s tests -v
```

The baseline run fits 2005/06-2017/18 and evaluates only 2018/19-2019/20; 2020/21 calibration and the final test remain unevaluated. The report builder requires `pdflatex` and generates a self-contained `.tex` under `output/latex/` and a two-page PDF under `output/pdf/`. All outputs, predictions and weights remain local. `reports/baselines/metrics.json` records metrics/configuration/input hashes; `requirements-lock.txt` records the full training environment. See `docs/PROJECT_UPDATE_REVIEW.md` for the writing review and prompt-injection inspection findings. The existing data-readiness dashboard describes the earlier M0 snapshot; the new baseline report is the current training evidence.
