# Dataset and data-quality summary

Prepared November 18, 2026 from the actual downloaded files. No model-performance scores are claimed.

**36,271 cleaned archived matches; 36,263 eligible model matches; 100 of 100 requested league-season CSVs.** The source dates span 2005-07-29 through 2025-05-25. There are 205 league-qualified team identities. Eight conservative modeling exclusions remain in the clean archive.

## Coverage

| league | name | clean_archive_matches | model_matches |
| --- | --- | --- | --- |
| D1 | Bundesliga | 6120 | 6119 |
| E0 | Premier League | 7600 | 7600 |
| F1 | Ligue 1 | 7351 | 7350 |
| I1 | Serie A | 7600 | 7594 |
| SP1 | La Liga | 7600 | 7600 |

All five leagues have all 20 requested season files. The full clean archive matches a double round-robin row-count reference for 99 of 100 league-seasons. Ligue 1 2019/20 contains 279 records rather than the reference 380; those 101 absent fixtures are not imputed. Ligue 1 2023/24 and 2024/25 each have 18 teams and 306 records. A count agreement is a useful sanity check, not proof that every fixture field is correct.

## Proposal-aligned chronological model partitions

| split | matches | first_match | last_match |
| --- | --- | --- | --- |
| train | 23733 | 2005-07-29 | 2018-05-20 |
| validation | 5377 | 2018-08-10 | 2021-05-23 |
| test | 7153 | 2021-08-06 | 2025-05-25 |

The proposal assigns 2005/06-2017/18 to training, 2018/19-2020/21 to validation and 2021/22-2024/25 to final testing. Both boundaries are strictly ordered by observed date. The raw archive partition counts differ slightly because flagged fixtures are retained there. `model_split_summary.csv` uses the modeling cohort; `split_summary.csv` describes the full clean archive.

## Outcome distribution in the modeling cohort

| outcome | matches | percentage |
| --- | --- | --- |
| H | 16399 | 45.22 |
| D | 9291 | 25.62 |
| A | 10573 | 29.16 |

These are descriptive class frequencies, not fitted or test-prediction results. Use class weights fitted only on the relevant training cohort, and compare weighted versus unweighted calibration.

## Cleaning and schema findings

- Eight fully blank source rows removed; all are identified in `cleaning_log.csv`.
- One inconsistent shot pair: Newcastle-West Ham on 2021-08-15, source E0 2021/22 row 10. Away shots on target exceeded away shots; both fields become missing rather than guessing a correction.
- No missing/invalid required final scores, outcome-score conflicts, invalid dates or duplicate match IDs were found in this snapshot.
- 165 distinct named source columns across all CSVs; individual files contain 61-120 columns. All observed columns are classified; none are unrecognized.
- 141 bookmaker/market columns are stored separately. Raw source metadata and outcomes cannot enter predictors through automatic numeric-column selection.
- Team names receive Unicode and whitespace normalization only. Cross-source fuzzy matching remains future work.

## Missing raw measurements (% of clean archive rows)

| league | HS | AS | HST | AST | HC | AC | HF | AF | kickoff_time_source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D1 | 0.02 | 0.02 | 5.02 | 5.02 | 0.02 | 0.02 | 0.02 | 0.02 | 70.0 |
| E0 | 0.0 | 0.01 | 0.0 | 0.01 | 0.0 | 0.0 | 0.0 | 0.0 | 70.0 |
| F1 | 0.03 | 0.03 | 0.03 | 0.03 | 5.18 | 5.18 | 10.38 | 10.38 | 72.37 |
| I1 | 0.2 | 0.2 | 0.2 | 0.2 | 0.14 | 0.14 | 0.14 | 0.14 | 70.0 |
| SP1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 70.0 |

Missingness varies by league and era; see `coverage_by_league_season.csv` for the full 100-cell breakdown and `source_schema.csv` for column-level coverage. Missing optional values remain missing before training-only imputation. Serie A shots also have a documented definition discontinuity from 2018/19; a populated cell is not evidence of comparability.

## Conservative modeling exclusions

| date | league | home_team | away_team | exclusion_reason |
| --- | --- | --- | --- | --- |
| 2009-01-14 | I1 | Roma | Sampdoria | resumed_after_original_kickoff |
| 2012-02-08 | I1 | Catania | Roma | resumed_after_original_kickoff |
| 2012-09-23 | I1 | Cagliari | Roma | missing_halftime_score_possible_administrative_result |
| 2016-08-28 | I1 | Sassuolo | Pescara | missing_halftime_score_possible_administrative_result |
| 2017-04-16 | F1 | Bastia | Lyon | missing_halftime_score_possible_administrative_result |
| 2024-04-25 | I1 | Udinese | Roma | resumed_after_original_kickoff |
| 2024-12-14 | D1 | Union Berlin | Bochum | missing_halftime_score_possible_administrative_result |
| 2025-02-06 | I1 | Fiorentina | Inter | resumed_after_original_kickoff |

Four manually reviewed resumed fixtures cannot safely be treated as ordinary kickoffs at the source completion date. Four other fixtures lack half-time scores and are excluded by a general ambiguity rule. All eight are omitted from both targets and histories, and retained in `matches_clean.csv` for review. Evidence for the manual exclusions is in `config/match_exclusions.csv` and `docs/USAGE_AND_PROVENANCE.md`. This targeted review does not establish that every historical suspension or administrative decision has been identified.

## Feature and sequence readiness

- 130 numeric pre-match features; 260 model-matrix columns including missingness indicators.
- Sequence shape: 36,263 x 2 teams x 10 past matches x 10 channels, with separate padding and measurement masks.
- 156 fixtures have at least one team with no retained history; 1,541 have a team with fewer than ten retained prior matches. These are kept with explicit masks/counts, not silently dropped.
- Every history date must precede the target date. All same-day results are withheld until that day's features have been emitted.
- Elo and rolling statistics use prior retained fixtures only. Medians, means, standard deviations and team IDs fit training rows only. Fold/league holdout preparation refits them.
- The `feature_manifest.json` records exact feature order, class order H/D/A, Elo settings and fitted parameters. Audit CSVs and sequence history IDs support row-level traceability.

## Separate odds availability in the modeling cohort

| split | matches | bet365_pre | pinnacle_close |
| --- | --- | --- | --- |
| train | 23733 | 23727 | 10950 |
| validation | 5377 | 5373 | 5376 |
| test | 7153 | 7152 | 7153 |

Pre-closing Bet365 and closing Pinnacle triplets are normalized separately. Prices must be finite and greater than 1, with all three outcomes available. Missing odds remain missing. Evaluate models and the chosen market baseline on the same complete-triplet intersection, and also report the model-only full-cohort results. Do not fill historical missing market prices from another bookmaker without a separately declared experiment.

## Verification and limitations

`test_results.txt` records actual test execution. Tests cover current/future-result perturbations, appended future matches, same-day withholding, shuffled input order, known rolling values, train-only preprocessing, market probability normalization, every exported historical date, row/label alignment and chronological partitions. They test the implemented date contract, not the real-time publication history of every source statistic.

The archive is retrospective. Top-flight domestic results omit cup/European/lower-division schedules, so rest is a proxy. No timestamped historical snapshots of each field were supplied. COVID flags are season proxies. Some source odds are near kickoff while model features stop before the date. The supplied exception register is targeted, not exhaustive. No fitted neural model, cross-league performance claim or Kaggle external evaluation is included.

## Source and usage

Football-Data permits personal academic research with light downloading in its current [usage policy](https://football-data.co.uk/contact.php). A standard open redistribution license was not located on the reviewed pages. Source data are cached for private academic use; publish scripts and aggregate results rather than assuming unrestricted row-level redistribution. See [the source notes](https://football-data.co.uk/notes.txt), [historical downloads](https://football-data.co.uk/downloadm.php), and [Serie A caveat](https://football-data.co.uk/italym.php). Detailed APA-style references and snapshot paths are in `docs/USAGE_AND_PROVENANCE.md`.
