# Dataset card and feature contract

## Scope and provenance

This dataset is a local academic research derivative of Football-Data.co.uk, built November 18, 2026 for the supplied CSC 461 proposal. It covers 2005/06 through 2024/25 for E0 (English Premier League), D1 (German Bundesliga), I1 (Italian Serie A), SP1 (Spanish La Liga) and F1 (French Ligue 1). Each row is a domestic top-flight fixture. Source season archives also contain other divisions; the pipeline extracts only these five.

The `download_manifest.json` records each extracted CSV's source URL, parent ZIP URL, member name, byte count, recorded UTC timestamp and SHA-256 checksum. A record timestamp is the local provenance timestamp, not the publication time of every value. Source bytes are preserved. HTML/text snapshots of source notes, the data page, contact/usage policy and Italian data caveat are generated locally under `docs/source_snapshots/` by the downloader and excluded from Git. The supplied proposal and rubric remain local reference documents; neither is redistributed here. Synced project sources were not edited.

There is no claim that this is a newly licensed open dataset. See `USAGE_AND_PROVENANCE.md` before sharing or reusing records.

## Layers and schemas

| Layer | Meaning and permitted use |
|---|---|
| Raw CSV/ZIP | Unmodified source snapshots; contain outcomes, statistics and odds together |
| `matches_clean.csv` | Cleaned retrospective archive; full-time outcome labels, post-match statistics, metadata and model eligibility |
| `model_matches.csv` | Eligible match records in the same row order as model arrays; labels/metadata only when fitting |
| `features_prematch.csv` | Explicit allowlist of 130 engineered inputs plus match ID; no current match outcome or odds |
| `sequences_raw.npz` | Numeric prior-match history plus padding mask, historical IDs and dates; NaN means unavailable measurement |
| `model_inputs.npz` | Imputed/scaled arrays using training seasons only, labels, IDs, split, team IDs, sequence masks |
| `odds_separate.csv` | 141 distinct bookmaker/market fields unioned across sources, plus join metadata |
| `odds_benchmarks.csv` | Complete valid triplets normalized into H/D/A probabilities; comparison-only, not a primary feature source |

Source column definitions follow Football-Data's `notes.txt`. `FTHG`/`FTAG` are final home/away goals; `FTR` is H/D/A; `HTHG`/`HTAG`/`HTR` are half-time outcomes. `HS`/`AS` are shots, `HST`/`AST` shots on target, `HC`/`AC` corners, `HF`/`AF` fouls, `HY`/`AY` yellow cards and `HR`/`AR` red cards. These are post-match measurements. Only lagged measurements may contribute to the predictors. `Time` is retained as source text without a timezone claim.

The union is heterogeneous rather than one stable schema. `reports/source_schema.csv` records each column's role, observed count, missing count, encoding, league and season. Unknown columns default to excluded, so future schema additions cannot silently become inputs. `team_name_map.csv` records every source-to-normalized spelling. Only Unicode NFC and whitespace normalization are applied; team identity is the league-qualified source name. No speculative fuzzy merges or external-source identity mapping were performed.

## Cleaning rules

1. Verify source checksums. Decode UTF-8 with BOM support, falling back to Windows-1252. Reject duplicate named headers and non-empty overflow cells; tolerate empty trailing cells and log/remove fully blank rows. Preserve source file and row number.
2. Parse day-first dates explicitly using two- or four-digit years. Validate division, teams, season window and nonnegative integer final scores. Require FTR to agree with the final-score comparison. Invalid required values are quarantined rather than invented; none were found in this snapshot.
3. Coerce optional statistics numerically. Invalid nonnegative-count values become missing with an audit event. If shots on target exceed shots, set that side's shots and shots-on-target fields missing and log it; do not guess the correct value. Flag half-time goals exceeding full-time goals for review.
4. Derive a stable match ID from league, source date and normalized home/away team names. Reject conflicting duplicated match IDs; remove exact duplicates only with logging. This snapshot has no duplicates.
5. Keep optional missing statistics as missing. Never backfill from future fixtures or set raw missing observations to zero. Fit medians, means and standard deviations on training rows alone; all-missing training columns use zero with explicit missing indicators.
6. Keep decimal odds outside primary inputs. Non-numeric market values become missing. Benchmark triplets require all three prices finite and greater than 1. Handicap lines may legitimately be zero or negative and are not treated as decimal prices.
7. Keep all records in the clean archive, but exclude four documented resumed fixtures and any record missing a half-time score from model targets and historical states. This conservative rule removes eight rows. The manually sourced list is in `config/match_exclusions.csv`, and matched rows/reasons are in `reports/excluded_matches.csv`.

## Temporal and modeling contract

For each forecast on date d, every contributing fixture has date strictly less than d. Emit all features for a calendar date before applying any results from that date to form or Elo. This is conservative when exact kickoff times are missing or ambiguous. It also makes row ordering within a date irrelevant.

Statistics for an eligible match become historical covariates on later dates. A test-period result may therefore enter a later test match's features under the declared rolling one-match-ahead evaluation. It never changes fitted preprocessing or model weights. Current-match results are never part of that match's predictors.

Histories carry across seasons and are keyed by league and source team name. They exclude cups, international play, lower divisions and flagged exceptions. `rest_days` is days since the most recent retained league fixture, not actual all-competition rest. Observation counts are provided for each rolling statistic; a partially observed window averages only its observed values. First-time teams have no historical means, NaN rest and Elo 1500. Elo decays toward 1500 by 0.75 per elapsed season when the team first appears in a new season. The first 2005/06 fixtures have no earlier history because acquisition starts there.

Season stage uses the calendar distance from July 1 and the number of prior retained team fixtures. It does not use the final number of matches, the final league table, or a retrospective season finish date. League and team metadata are not included in the default numeric vector; team IDs are supplied separately for the embedding comparisons.

The tabular matrix has shape N x 260: 130 standardized features followed by 130 corresponding missingness flags. Sequence values have shape N x 2 x 10 x 10, side order home then away, oldest valid match first and trailing padding. `sequence_mask` marks real historical matches; `sequence_observed` marks available channel measurements. Sequence scaling uses valid history steps belonging to training targets only. Repeated appearances of a past match in multiple training windows count as separate training timesteps. Padded scaled values are zero and must always be masked. Team ID 0 means unknown; the vocabulary is fitted only on the training cohort.

For every new cross-validation fold or league holdout, use `prepare_experiment.py` to refit preprocessing and vocabulary. Do not use full-dataset medians, retrospective league aggregates, or the already fitted main split arrays for a different fold.

## Known limitations and intended use

Use the dataset for coursework and reproducible historical forecasting experiments. The source lacks player availability, transfers, lineup timing, injuries, all-competition fatigue and historical value-publication timestamps. Features obey the observed-date contract, but this cannot establish exact real-time availability of every subsequently corrected source statistic. Known resumed/administrative cases are excluded; the exception review is not an exhaustive audit of every historical fixture.

Serie A shot definitions change from 2018/19 according to the provider; missingness also varies by league/era. Report a no-shots model and league/era results. COVID flags represent whole 2019/20 and 2020/21 seasons, not exact empty-stadium dates. Ligue 1 2019/20 has 279 source matches, while its final two requested seasons contain 306 each. Do not fill in games that were not played or force every season to 380 rows.

Bet365 pre-closing prices and Pinnacle closing prices have different forecast horizons. Historical odds lack row-level collection timestamps; do not describe them as uniformly available at a fixed hour before kickoff. Keep price families separate and compare identical complete-odds match cohorts. Closing odds provide a later-information market benchmark, not a fair same-time causal comparison.
