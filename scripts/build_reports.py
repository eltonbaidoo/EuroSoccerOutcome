"""Generate the data-quality Markdown, portable HTML dashboard and audit notebook."""
from pathlib import Path
import json
import html
import hashlib
import platform
import numpy as np
import pandas as pd
from pipeline import ROOT, LEAGUES


def table_md(df):
    rows=[list(map(str,df.columns))]+[[str(v) for v in row] for row in df.itertuples(index=False,name=None)]
    return '\n'.join(['| '+' | '.join(rows[0])+' |','| '+' | '.join(['---']*len(rows[0]))+' |']+['| '+' | '.join(row)+' |' for row in rows[1:]])


def main():
    root=ROOT;rep=root/'reports';out=root/'data/processed'
    summary=json.loads((rep/'summary.json').read_text())
    d=pd.read_csv(out/'matches_clean.csv',low_memory=False)
    model=pd.read_csv(out/'model_matches.csv',low_memory=False)
    cov=pd.read_csv(rep/'coverage_by_league_season.csv')
    odds=pd.read_csv(out/'odds_benchmarks.csv').merge(model[['match_id','split']],on='match_id',validate='one_to_one')
    seq=np.load(out/'sequences_raw.npz')
    league=model.groupby('league').agg(model_matches=('match_id','size'))
    league['clean_archive_matches']=d.groupby('league').size()
    league['name']=[LEAGUES[x] for x in league.index]
    league=league.reset_index()[['league','name','clean_archive_matches','model_matches']]
    splits=model.groupby('split').agg(matches=('match_id','size'),first_match=('date','min'),last_match=('date','max')).reindex(['train','validation','test']).reset_index()
    splits.to_csv(rep/'model_split_summary.csv',index=False)
    classes=model.FTR.value_counts().reindex(['H','D','A']).rename('matches').rename_axis('outcome').reset_index()
    classes['percentage']=(classes.matches/len(model)*100).round(2)
    stats=[]
    for league_id,g in d.groupby('league'):
        stats.append({'league':league_id,**{c:round(float(g[c].isna().mean()*100),2) for c in ['HS','AS','HST','AST','HC','AC','HF','AF','kickoff_time_source']}})
    missing=pd.DataFrame(stats)
    missing.to_csv(rep/'missingness_by_league.csv',index=False)
    market=odds.groupby('split').agg(matches=('match_id','size'),bet365_pre=('b365_pre_available','sum'),pinnacle_close=('pinnacle_close_available','sum')).reindex(['train','validation','test']).reset_index()
    market.to_csv(rep/'model_odds_coverage.csv',index=False)
    exclusions=pd.read_csv(rep/'excluded_matches.csv')
    exc=exclusions[['date','league','home_team','away_team','exclusion_reason']]
    initial=int((~seq['mask'].any(axis=2)).any(axis=1).sum())
    short=int((seq['mask'].sum(axis=2)<10).any(axis=1).sum())
    summary['model_class_counts']=model.FTR.value_counts().to_dict()
    summary['fixtures_with_a_zero_history_team']=initial
    summary['fixtures_with_a_team_under_ten_history_matches']=short
    (rep/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    md=f'''# Dataset and data-quality summary

Prepared November 18, 2026 from the actual downloaded files. No model-performance scores are claimed.

**{summary['match_count']:,} cleaned archived matches; {len(model):,} eligible model matches; 100 of 100 requested league-season CSVs.** The source dates span {summary['date_min']} through {summary['date_max']}. There are {summary['unique_team_keys']} league-qualified team identities. Eight conservative modeling exclusions remain in the clean archive.

## Coverage

{table_md(league)}

All five leagues have all 20 requested season files. The full clean archive matches a double round-robin row-count reference for 99 of 100 league-seasons. Ligue 1 2019/20 contains 279 records rather than the reference 380; those 101 absent fixtures are not imputed. Ligue 1 2023/24 and 2024/25 each have 18 teams and 306 records. A count agreement is a useful sanity check, not proof that every fixture field is correct.

## Proposal-aligned chronological model partitions

{table_md(splits)}

The proposal assigns 2005/06-2017/18 to training, 2018/19-2020/21 to validation and 2021/22-2024/25 to final testing. Both boundaries are strictly ordered by observed date. The raw archive partition counts differ slightly because flagged fixtures are retained there. `model_split_summary.csv` uses the modeling cohort; `split_summary.csv` describes the full clean archive.

## Outcome distribution in the modeling cohort

{table_md(classes)}

These are descriptive class frequencies, not fitted or test-prediction results. Use class weights fitted only on the relevant training cohort, and compare weighted versus unweighted calibration.

## Cleaning and schema findings

- Eight fully blank source rows removed; all are identified in `cleaning_log.csv`.
- One inconsistent shot pair: Newcastle-West Ham on 2021-08-15, source E0 2021/22 row 10. Away shots on target exceeded away shots; both fields become missing rather than guessing a correction.
- No missing/invalid required final scores, outcome-score conflicts, invalid dates or duplicate match IDs were found in this snapshot.
- {summary['raw_source_column_count']} distinct named source columns across all CSVs; individual files contain {summary['raw_columns_per_file_min']}-{summary['raw_columns_per_file_max']} columns. All observed columns are classified; none are unrecognized.
- {summary['odds_column_count']} bookmaker/market columns are stored separately. Raw source metadata and outcomes cannot enter predictors through automatic numeric-column selection.
- Team names receive Unicode and whitespace normalization only. Cross-source fuzzy matching remains future work.

## Missing raw measurements (% of clean archive rows)

{table_md(missing)}

Missingness varies by league and era; see `coverage_by_league_season.csv` for the full 100-cell breakdown and `source_schema.csv` for column-level coverage. Missing optional values remain missing before training-only imputation. Serie A shots also have a documented definition discontinuity from 2018/19; a populated cell is not evidence of comparability.

## Conservative modeling exclusions

{table_md(exc)}

Four manually reviewed resumed fixtures cannot safely be treated as ordinary kickoffs at the source completion date. Four other fixtures lack half-time scores and are excluded by a general ambiguity rule. All eight are omitted from both targets and histories, and retained in `matches_clean.csv` for review. Evidence for the manual exclusions is in `config/match_exclusions.csv` and `docs/USAGE_AND_PROVENANCE.md`. This targeted review does not establish that every historical suspension or administrative decision has been identified.

## Feature and sequence readiness

- 130 numeric pre-match features; 260 model-matrix columns including missingness indicators.
- Sequence shape: {len(model):,} x 2 teams x 10 past matches x 10 channels, with separate padding and measurement masks.
- {initial:,} fixtures have at least one team with no retained history; {short:,} have a team with fewer than ten retained prior matches. These are kept with explicit masks/counts, not silently dropped.
- Every history date must precede the target date. All same-day results are withheld until that day's features have been emitted.
- Elo and rolling statistics use prior retained fixtures only. Medians, means, standard deviations and team IDs fit training rows only. Fold/league holdout preparation refits them.
- The `feature_manifest.json` records exact feature order, class order H/D/A, Elo settings and fitted parameters. Audit CSVs and sequence history IDs support row-level traceability.

## Separate odds availability in the modeling cohort

{table_md(market)}

Pre-closing Bet365 and closing Pinnacle triplets are normalized separately. Prices must be finite and greater than 1, with all three outcomes available. Missing odds remain missing. Evaluate models and the chosen market baseline on the same complete-triplet intersection, and also report the model-only full-cohort results. Do not fill historical missing market prices from another bookmaker without a separately declared experiment.

## Verification and limitations

`test_results.txt` records actual test execution. Tests cover current/future-result perturbations, appended future matches, same-day withholding, shuffled input order, known rolling values, train-only preprocessing, market probability normalization, every exported historical date, row/label alignment and chronological partitions. They test the implemented date contract, not the real-time publication history of every source statistic.

The archive is retrospective. Top-flight domestic results omit cup/European/lower-division schedules, so rest is a proxy. No timestamped historical snapshots of each field were supplied. COVID flags are season proxies. Some source odds are near kickoff while model features stop before the date. The supplied exception register is targeted, not exhaustive. No fitted neural model, cross-league performance claim or Kaggle external evaluation is included.

## Source and usage

Football-Data permits personal academic research with light downloading in its current [usage policy](https://football-data.co.uk/contact.php). A standard open redistribution license was not located on the reviewed pages. Source data are cached for private academic use; publish scripts and aggregate results rather than assuming unrestricted row-level redistribution. See [the source notes](https://football-data.co.uk/notes.txt), [historical downloads](https://football-data.co.uk/downloadm.php), and [Serie A caveat](https://football-data.co.uk/italym.php). Detailed APA-style references and snapshot paths are in `docs/USAGE_AND_PROVENANCE.md`.
'''
    # Check the repaired fixture instead of relying on a manually typed narrative.
    repaired=d[(d.league=='E0')&(d.date=='2021-08-15')&(d.home_team=='Newcastle')&(d.away_team=='West Ham')]
    assert len(repaired)==1 and repaired.iloc[0].home_team=='Newcastle' and repaired.iloc[0].away_team=='West Ham' and pd.isna(repaired.iloc[0].AS) and pd.isna(repaired.iloc[0].AST)
    (rep/'DATA_QUALITY.md').write_text(md)
    cells=[]
    for i,l in enumerate(['E0','D1','I1','SP1','F1']):
        cells.append(f'<text x="8" y="{58+i*49}" font-size="13">{html.escape(l)}</text>')
        for j,y in enumerate(range(2005,2025)):
            n=int(cov[(cov.league==l)&(cov.season_start==y)].matches.iloc[0])
            shade='#167c80' if n==380 else '#77bec0' if n==306 else '#d99a37'
            cells.append(f'<rect x="{48+j*43}" y="{38+i*49}" width="39" height="36" rx="4" fill="{shade}"/><text x="{67.5+j*43}" y="{61+i*49}" text-anchor="middle" fill="white" font-size="11">{n}</text>')
    for j,y in enumerate(range(2005,2025)):
        cells.append(f'<text x="{67.5+j*43}" y="22" text-anchor="middle" font-size="10">{str(y)[-2:]}/{str(y+1)[-2:]}</text>')
    svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 294" role="img" aria-label="Number of archived matches by league and season" style="font-family:system-ui,sans-serif">'+''.join(cells)+'</svg>'
    (rep/'coverage.svg').write_text(svg)
    def section(title,body):return '<section><h2>'+title+'</h2>'+body+'</section>'
    body=section('All 20 seasons, all five leagues',svg+'<p>Counts describe the full clean archive. Dark teal: 380; light teal: 306; amber: 279. No absent fixtures were fabricated.</p>'+league.to_html(index=False,border=0))
    body+=section('Chronological model cohorts',splits.to_html(index=False,border=0))
    body+=section('Outcomes and source gaps',classes.to_html(index=False,border=0)+'<h3>Missing raw statistics (%)</h3>'+missing.to_html(index=False,border=0))
    body+=section('Eight documented exclusions',exc.to_html(index=False,border=0)+'<p>Excluded from both targets and histories, retained in the full clean archive. Known resumed matches and ambiguous half-time records receive conservative treatment.</p>')
    body+=section('What protects against leakage','<ul><li>All features use strictly earlier dates; same-day results cannot affect one another.</li><li>130 engineered inputs plus missingness flags; odds are separate.</li><li>Training-only imputation, scaling and team vocabulary; refit for every fold.</li><li>Ten-match sequences carry padding masks, measurement masks and historical IDs.</li></ul><p>The tests verify this date-based contract. Retrospective corrections and undocumented suspended fixtures remain source limitations.</p>')
    body+=section('Odds are comparison data',market.to_html(index=False,border=0)+'<p>Normalize complete triplets separately. Compare every model on the same available-odds cohort. Closing prices have a later information horizon.</p>')
    body+=section('Continue the project','<p>Next: baselines and metrics → XGBoost/MLP → team embeddings and GRU → calibration and robustness → final report. Models have not yet been trained.</p><p><a href="../docs/PROJECT_PLAN.md">Implementation plan</a> · <a href="DATA_QUALITY.md">Detailed quality report</a> · <a href="../docs/DATASET_CARD.md">Dataset card</a> · <a href="../docs/USAGE_AND_PROVENANCE.md">Usage and sources</a></p><p>Football-Data academic-use terms apply. No standard open redistribution license was found. This is a local coursework package.</p>')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CSC 461 · Soccer data audit</title><style>
body{margin:0;background:#f4f5f1;color:#173335;font:16px/1.6 system-ui,sans-serif}main{max-width:1120px;margin:auto;padding:42px 24px}header{border-bottom:3px solid #167c80;padding-bottom:28px}small{letter-spacing:.15em;text-transform:uppercase;color:#397174}h1{font-size:42px;line-height:1.15;letter-spacing:-.03em;margin:14px 0}h2{font-size:24px;margin:0 0 18px}h3{font-size:18px}p{max-width:90ch}section{background:white;border:1px solid #d7e1dc;border-radius:12px;margin:24px 0;padding:26px;overflow:auto}.cards{display:flex;gap:14px;flex-wrap:wrap;margin-top:25px}.card{background:#173f42;color:white;border-radius:8px;padding:18px 24px;min-width:170px}.card b{display:block;font-size:30px}.card span{color:#c6e2dd;font-size:14px}table{border-collapse:collapse;width:100%;font-size:14px}th{text-align:left;background:#eaf2ee}th,td{padding:10px;border-bottom:1px solid #dce5e0}a{color:#09666d}svg{min-width:780px;width:100%}footer{font-size:13px;color:#526d6c}@media(max-width:600px){h1{font-size:32px}section{padding:18px}.card{flex:1}}
</style><main><header><small>CSC 461 / data readiness / November 18, 2026</small><h1>Soccer match forecasting<br>starts with the past.</h1><p>A reproducible foundation for calibrated home-win, draw and away-win predictions. Five European leagues, twenty seasons, explicitly separated market odds.</p><div class="cards">'''
    for number,label in [(f'{len(d):,}','archived matches'),(f'{len(model):,}','model-ready matches'),('100 / 100','source files retrieved'),('130','pre-match features')]:
        page+=f'<div class="card"><b>{number}</b><span>{label}</span></div>'
    page+='</div></header>'+body+'<footer>Generated from local CSVs by scripts/build_reports.py. Scores reported here are data counts, not predictive performance.</footer></main></html>'
    (rep/'data_quality.html').write_text(page)
    env={'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'platform':platform.platform()}
    (rep/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
    # Plain Python cells keep the notebook runnable without notebook-only magics.
    nb=[]
    def mdcell(text):nb.append({'cell_type':'markdown','id':f'cell{len(nb):03d}','metadata':{},'source':text.splitlines(True)})
    def code(text):nb.append({'cell_type':'code','id':f'cell{len(nb):03d}','metadata':{},'execution_count':None,'outputs':[],'source':text.splitlines(True)})
    mdcell('# CSC 461: soccer dataset audit\n\nThis notebook inspects the delivered data and loads the proposal-aligned arrays. The deterministic build is in `scripts/pipeline.py`; no model training or test-set model selection is performed here. Run the offline build first when starting from only the cached source CSVs.\n')
    code("from pathlib import Path\nimport json\nimport numpy as np\nimport pandas as pd\nROOT = Path.cwd()\nif not (ROOT / 'data/processed').exists():\n    ROOT = ROOT.parent\nassert (ROOT / 'data/processed').exists(), 'Open this notebook from the project or notebooks directory.'\nsummary = json.loads((ROOT / 'reports/summary.json').read_text())\nprint(json.dumps(summary, indent=2))\n")
    mdcell('## Coverage and chronological cohorts\nCounts come from the current snapshot. Different league sizes and the shortened French 2019/20 season are preserved.\n')
    code("matches = pd.read_csv(ROOT / 'data/processed/model_matches.csv', parse_dates=['date'], low_memory=False)\nfeatures = pd.read_csv(ROOT / 'data/processed/features_prematch.csv')\nprint(pd.crosstab(matches.league, matches.season_start).to_string())\nprint(matches.groupby('split').agg(matches=('match_id','size'), first=('date','min'), last=('date','max')).to_string())\n")
    mdcell('## Missingness and exclusions\nThe raw archive remains available for audit. Never use all its numeric columns as predictors: most describe what happened during the match.\n')
    code("print(pd.read_csv(ROOT / 'reports/missingness_by_league.csv').to_string(index=False))\nexcluded = pd.read_csv(ROOT / 'reports/excluded_matches.csv')\nprint(excluded[['date','league','home_team','away_team','exclusion_reason']].to_string(index=False))\nprint(pd.read_csv(ROOT / 'reports/cleaning_log.csv').to_string(index=False))\n")
    mdcell('## Load the safe primary inputs\nH=0, D=1, A=2. Team IDs are separate; unknown=0. Masks distinguish real zero measurements, unavailable measurements and padding.\n')
    code("z = np.load(ROOT / 'data/processed/model_inputs.npz', allow_pickle=False)\nmanifest = json.loads((ROOT / 'data/processed/feature_manifest.json').read_text())\nfor name in z.files:\n    print(name, z[name].shape, z[name].dtype)\ntrain = z['split'] == 'train'\nX_train, y_train = z['X'][train], z['y'][train]\nassert np.isfinite(z['X']).all()\nassert (matches.match_id.to_numpy() == z['match_id']).all()\nassert (features.match_id == matches.match_id).all()\nprint('Training arrays:', X_train.shape, y_train.shape)\nprint('Class counts (training only):', np.bincount(y_train, minlength=3))\n")
    mdcell('## Verify historical dates\nAll same-date results are withheld. This tests the date contract, not whether the provider ever retrospectively corrected a statistic.\n')
    code("audit = pd.read_csv(ROOT / 'data/processed/feature_audit.csv', parse_dates=['date','home_latest_history_date','away_latest_history_date'])\nfor side in ['home', 'away']:\n    previous = audit[side + '_latest_history_date']\n    assert ((previous < audit.date) | previous.isna()).all()\nprint('All exported latest-history dates strictly precede their target fixtures.')\nprint(features[['match_id','home_elo','away_elo','home_rest_days','home_all_points_mean5']].head(8).to_string(index=False))\n")
    mdcell('## Market data stays separate\nThis shows coverage only. Future evaluation must restrict all compared predictions to the same eligible complete-odds match IDs. Do not join these fields into the primary feature matrix.\n')
    code("odds = pd.read_csv(ROOT / 'data/processed/odds_benchmarks.csv').merge(matches[['match_id','split']], on='match_id', validate='one_to_one')\nprint(odds.groupby('split')[['b365_pre_available','pinnacle_close_available']].sum().to_string())\nvalid = odds.b365_pre_available\np = odds.loc[valid, ['b365_pre_p_H','b365_pre_p_D','b365_pre_p_A']].to_numpy()\nassert np.allclose(p.sum(axis=1), 1)\nprint('Valid Bet365 triplets normalize to probability 1.')\n")
    mdcell('## Next implementation steps\n1. Build a shared metric evaluator and historical/market baselines.\n2. Fit logistic regression, XGBoost and MLP using the chronological folds.\n3. Add team embeddings and a masked GRU.\n4. Calibrate on a reserved validation slice; run league/COVID/feature ablations.\n5. Lock choices, then score the final test once and write the report.\n\nUse `scripts/prepare_experiment.py` for new folds/league holdouts. The supplied scalers fit the main training split only. See `docs/PROJECT_PLAN.md` for acceptance criteria and time estimates.\n')
    notebook={'cells':nb,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':platform.python_version()}},'nbformat':4,'nbformat_minor':5}
    (root/'notebooks/01_data_audit.ipynb').write_text(json.dumps(notebook,indent=2)+'\n')
    print('Wrote quality reports, SVG, environment record and notebook.')

if __name__=='__main__': main()
