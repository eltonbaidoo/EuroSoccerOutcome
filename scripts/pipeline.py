"""Offline, deterministic cleaning and strictly past-date feature construction."""
from __future__ import annotations
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import unicodedata
import warnings
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LEAGUES = {'E0': 'Premier League', 'D1': 'Bundesliga', 'I1': 'Serie A', 'SP1': 'La Liga', 'F1': 'Ligue 1'}
META = {'Div', 'Date', 'Time', 'HomeTeam', 'AwayTeam', 'Referee'}
POST = set('FTHG FTAG FTR HTHG HTAG HTR Attendance HS AS HST AST HHW AHW HC AC HF AF HFKC AFKC HO AO HY AY HR AR HBP ABP HxG AxG'.split())
CORE = ['Div', 'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']
STAT = ['goals_for', 'goals_against', 'points', 'shots_for', 'shots_against', 'sot_for', 'sot_against']
SEQ = STAT + ['was_home', 'opponent_elo', 'days_before_fixture']
CLASS = {'H': 0, 'D': 1, 'A': 2}


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def clean_name(s):
    return ' '.join(unicodedata.normalize('NFC', str(s)).strip().split())


def parse_date(value):
    for fmt in ('%d/%m/%Y', '%d/%m/%y'):
        try:
            return pd.Timestamp(datetime.strptime(value, fmt))
        except ValueError:
            pass
    return pd.NaT


def role(column):
    if column in META:
        return 'metadata_not_primary_numeric_input'
    if column in POST:
        return 'target_or_postmatch_never_direct_input'
    # Only recognised bookmaker/market prefixes are admitted to odds, never features.
    if re.match(r'^(B365|BW|GB|IW|LB|SB|WH|SJ|VC|BS|SO|SY|BM|PP|PS|PC|PH|PD|PA|Bb|Max|Avg|AH|BF|1XB|BV|CL|SK|BY|HSTH)', column) or column.startswith('P>') or column.startswith('P<'):
        return 'odds_or_market_metadata_separate'
    return 'unclassified_excluded'


def read_source(path):
    data = path.read_bytes()
    try:
        text = data.decode('utf-8-sig'); encoding = 'utf-8-sig'
    except UnicodeDecodeError:
        text = data.decode('cp1252'); encoding = 'cp1252'
    rows = csv.reader(io.StringIO(text))
    header = [x.strip() for x in next(rows)]
    if len([x for x in header if x]) != len(set(x for x in header if x)):
        raise ValueError(f'Duplicate named columns in {path}')
    records, issues = [], []
    for number, values in enumerate(rows, 2):
        if not any(x.strip() for x in values):
            issues.append({'source_row': number, 'reason': 'blank_row_removed'}); continue
        if len(values) > len(header) and any(x.strip() for x in values[len(header):]):
            raise ValueError(f'Nonempty overflow cells: {path}:{number}')
        values = values[:len(header)] + [''] * max(0, len(header) - len(values))
        rec = {k: v.strip() for k, v in zip(header, values) if k}
        rec['source_row'] = number
        records.append(rec)
    df = pd.DataFrame(records).replace('', np.nan)
    return df, issues, encoding


def clean(root=ROOT):
    manifest = json.loads((root / 'data/raw/download_manifest.json').read_text())
    source_files = sorted((root / 'data/raw/csv').glob('*/*.csv'))
    if len(source_files) != 100:
        raise ValueError(f'Expected 100 source CSVs, found {len(source_files)}')
    frames, schema, issues, names = [], [], [], []
    for path in source_files:
        relative = str(path.relative_to(root))
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != manifest[relative]['sha256']:
            raise ValueError(f'Source checksum mismatch: {relative}')
        league, year = path.stem, 2000 + int(path.parent.name[:2])
        d, local_issues, encoding = read_source(path)
        for item in local_issues:
            issues.append({'source_file': relative, **item})
        if not set(CORE) <= set(d):
            raise ValueError(f'Missing required columns: {relative}')
        for col in d.columns.drop('source_row'):
            schema.append({'league': league, 'season_start': year, 'column': col, 'role': role(col),
                           'rows': len(d), 'present_values': int(d[col].notna().sum()), 'missing_values': int(d[col].isna().sum()),
                           'encoding': encoding, 'source_file': relative})
        d['source_file'], d['league'], d['season_start'] = relative, league, year
        d['season'] = f'{year}/{str(year+1)[-2:]}'
        d['date'] = d.Date.fillna('').map(parse_date)
        reasons = [[] for _ in range(len(d))]
        def reject(mask, reason):
            for idx in np.flatnonzero(np.asarray(mask)):
                reasons[idx].append(reason)
        reject(d.Div != league, 'division_mismatch')
        reject(d.date.isna(), 'invalid_date')
        reject(~d.date.between(pd.Timestamp(year, 7, 1), pd.Timestamp(year+1, 8, 31)), 'date_outside_season_window')
        for col in ['HomeTeam', 'AwayTeam']:
            reject(d[col].isna(), 'missing_team')
            original = d[col].copy()
            d[col] = d[col].fillna('').map(clean_name)
            names.extend({'league': league, 'original': a, 'canonical': b} for a, b in zip(original, d[col]) if pd.notna(a))
        reject(d.HomeTeam == d.AwayTeam, 'same_team_on_both_sides')
        for col in sorted(POST - {'FTR', 'HTR'}):
            if col not in d: continue
            raw = d[col].copy()
            num = pd.to_numeric(raw, errors='coerce')
            invalid = raw.notna() & (num.isna() | (num < 0) | ~np.isfinite(num))
            if col not in {'HxG', 'AxG'}:
                invalid |= num.notna() & (num % 1 != 0)
            for idx in d.index[invalid]:
                issues.append({'source_file': relative, 'source_row': int(d.loc[idx, 'source_row']), 'reason': f'invalid_{col}_set_missing'})
            d[col] = num.mask(invalid)
        reject(d.FTHG.isna() | d.FTAG.isna(), 'missing_or_invalid_final_score')
        expected = np.where(d.FTHG > d.FTAG, 'H', np.where(d.FTHG < d.FTAG, 'A', 'D'))
        reject(~d.FTR.isin(CLASS), 'missing_or_invalid_result')
        reject(d.FTR != expected, 'score_result_conflict')
        for a,b in [('HST','HS'),('AST','AS')]:
            if a in d and b in d:
                bad = d[a] > d[b]
                for idx in d.index[bad]:
                    issues.append({'source_file': relative, 'source_row': int(d.loc[idx,'source_row']), 'reason': f'{a}_exceeds_{b}_both_set_missing'})
                d.loc[bad,[a,b]] = np.nan
        for h, f in [('HTHG', 'FTHG'), ('HTAG', 'FTAG')]:
            if h in d:
                for idx in d.index[d[h] > d[f]]:
                    issues.append({'source_file': relative, 'source_row': int(d.loc[idx,'source_row']), 'reason': 'halftime_exceeds_fulltime_review_only'})
        keep = [not r for r in reasons]
        for idx, why in enumerate(reasons):
            if why:
                issues.append({'source_file': relative, 'source_row': int(d.loc[idx,'source_row']), 'reason': 'QUARANTINE:' + '|'.join(why)})
        d = d.loc[keep].copy()
        d['home_team'], d['away_team'] = d.HomeTeam, d.AwayTeam
        d['home_team_key'] = league + ':' + d.HomeTeam
        d['away_team_key'] = league + ':' + d.AwayTeam
        d['match_id'] = [hashlib.sha256(f'{league}|{date:%Y-%m-%d}|{h}|{a}'.encode()).hexdigest()[:20] for date,h,a in zip(d.date,d.HomeTeam,d.AwayTeam)]
        frames.append(d)
    all_data = pd.concat(frames, ignore_index=True)
    duplicated = all_data.match_id.duplicated(keep=False)
    for mid, group in all_data.loc[duplicated].groupby('match_id'):
        comparison = group.drop(columns=['source_row','source_file'])
        if len(comparison.drop_duplicates()) != 1:
            raise ValueError(f'Conflicting duplicate match: {mid}')
    for _, row in all_data.loc[all_data.match_id.duplicated()].iterrows():
        issues.append({'source_file': row.source_file, 'source_row': int(row.source_row), 'reason': 'exact_duplicate_removed'})
    all_data = all_data.drop_duplicates('match_id').sort_values(['date','league','home_team','away_team']).reset_index(drop=True)
    all_data['split'] = np.select([all_data.season_start <= 2017, all_data.season_start <= 2020], ['train','validation'], default='test')
    all_data['covid_season'] = all_data.season_start.isin([2019,2020]).astype(int)
    all_data['target'] = all_data.FTR.map(CLASS).astype(int)
    all_data['kickoff_time_source'] = all_data.get('Time', pd.Series(index=all_data.index,dtype=str))
    # Never infer timezone or invent kickoff times. Date batches exclude all same-day results.
    metadata = ['match_id','league','season_start','season','date','kickoff_time_source','home_team','away_team','home_team_key','away_team_key','split','covid_season','source_file','source_row']
    cleaned = all_data[metadata + ['target'] + sorted(POST & set(all_data))].copy()
    odds_cols = [c for c in all_data if role(c) == 'odds_or_market_metadata_separate']
    odds = all_data[['match_id','league','season_start','date'] + odds_cols].copy()
    # Missing values remain missing. Handicap lines may be zero or negative; only
    # benchmark price triplets are subjected to the >1 decimal-odds check.
    for c in odds_cols:
        raw = odds[c]
        num = pd.to_numeric(raw, errors='coerce')
        for idx in odds.index[raw.notna() & (num.isna() | ~np.isfinite(num))]:
            issues.append({'source_file': all_data.loc[idx,'source_file'], 'source_row': int(all_data.loc[idx,'source_row']), 'reason': f'invalid_odds_{c}_set_missing'})
        odds[c] = num.where(np.isfinite(num))
    out, rep = root/'data/processed', root/'reports'
    out.mkdir(parents=True,exist_ok=True); rep.mkdir(parents=True,exist_ok=True)
    cleaned.to_csv(out/'matches_clean.csv',index=False,date_format='%Y-%m-%d')
    odds.to_csv(out/'odds_separate.csv',index=False,date_format='%Y-%m-%d')
    pd.DataFrame(schema).to_csv(rep/'source_schema.csv',index=False)
    pd.DataFrame(issues,columns=['source_file','source_row','reason']).to_csv(rep/'cleaning_log.csv',index=False)
    pd.DataFrame(names).drop_duplicates().sort_values(['league','canonical','original']).to_csv(out/'team_name_map.csv',index=False)
    return cleaned, odds, pd.DataFrame(schema), issues


def build_features(matches):
    """Pure function. A day's features are all emitted before any day's results update state."""
    d = matches.sort_values(['date','league','home_team','away_team']).reset_index(drop=True)
    n = len(d)
    seq = np.full((n,2,10,len(SEQ)), np.nan, dtype=np.float32)
    mask = np.zeros((n,2,10),dtype=bool)
    history_ids = np.full((n,2,10),'',dtype='<U20')
    history_dates = np.full((n,2,10),'',dtype='<U10')
    history, ratings, rating_season = defaultdict(list), {}, {}
    season_count = Counter()
    features, audit = [], []
    for date, day in d.groupby('date',sort=True):
        # Season regression uses only each team's own past rating; no final-season statistics.
        for r in day.itertuples():
            for key in [r.home_team_key,r.away_team_key]:
                if key not in ratings:
                    ratings[key] = 1500.0
                elif rating_season[key] != r.season_start:
                    years = max(1,r.season_start-rating_season[key])
                    ratings[key] = 1500.0 + (ratings[key]-1500.0)*(0.75**years)
                rating_season[key] = r.season_start
        pending = []
        for idx, r in zip(day.index,day.itertuples()):
            f = {'match_id':r.match_id, 'season_day':(date-pd.Timestamp(r.season_start,7,1)).days}
            a = {'match_id':r.match_id,'date':date.strftime('%Y-%m-%d')}
            for side,key in enumerate([r.home_team_key,r.away_team_key]):
                prefix = ['home','away'][side]
                past = history[key]
                if past and not past[-1]['date'] < date:
                    raise AssertionError('Non-past history used')
                f[f'{prefix}_elo'] = ratings[key]
                f[f'{prefix}_history_count'] = len(past)
                f[f'{prefix}_season_games_played'] = season_count[(key,r.season_start)]
                f[f'{prefix}_rest_days'] = (date-past[-1]['date']).days if past else np.nan
                a[f'{prefix}_latest_history_date'] = past[-1]['date'].strftime('%Y-%m-%d') if past else ''
                for venue,history_subset in [('all',past),('venue',[x for x in past if x['was_home'] == int(side==0)])]:
                    for window in [5,10]:
                        recent = history_subset[-window:]
                        f[f'{prefix}_{venue}_n{window}'] = len(recent)
                        for stat in STAT:
                            vals = [x[stat] for x in recent if pd.notna(x[stat])]
                            f[f'{prefix}_{venue}_{stat}_mean{window}'] = float(sum(vals)/len(vals)) if vals else np.nan
                            f[f'{prefix}_{venue}_{stat}_observed{window}'] = len(vals)
                recent = past[-10:]
                for j, item in enumerate(recent):
                    # Left aligned, oldest to newest; trailing slots are padding.
                    vals = {**item,'days_before_fixture':(date-item['date']).days}
                    seq[idx,side,j,:] = [vals[k] for k in SEQ]
                    mask[idx,side,j] = True
                    history_ids[idx,side,j] = item['match_id']
                    history_dates[idx,side,j] = item['date'].strftime('%Y-%m-%d')
            f['elo_difference'] = f['home_elo']-f['away_elo']
            features.append(f); audit.append(a)
            he, ae = ratings[r.home_team_key], ratings[r.away_team_key]
            expected = 1/(1+10**((ae-he-60.0)/400.0))
            actual = {'H':1.0,'D':0.5,'A':0.0}[r.FTR]
            delta = 20.0*(actual-expected)
            for side,key,opp,change in [(0,r.home_team_key,ae,delta),(1,r.away_team_key,he,-delta)]:
                home = side==0
                item = {'date':date,'match_id':r.match_id,'was_home':int(home),'opponent_elo':opp,
                        'goals_for':r.FTHG if home else r.FTAG,'goals_against':r.FTAG if home else r.FTHG,
                        'points':3 if (r.FTR=='H' and home) or (r.FTR=='A' and not home) else 1 if r.FTR=='D' else 0,
                        'shots_for':getattr(r,'HS' if home else 'AS',np.nan),
                        'shots_against':getattr(r,'AS' if home else 'HS',np.nan),
                        'sot_for':getattr(r,'HST' if home else 'AST',np.nan),
                        'sot_against':getattr(r,'AST' if home else 'HST',np.nan)}
                pending.append((key,r.season_start,change,item))
        for key,year,delta,item in pending:
            ratings[key] += delta
            history[key].append(item)
            season_count[(key,year)] += 1
    return pd.DataFrame(features), {'values':seq,'mask':mask,'history_match_id':history_ids,'history_date':history_dates}, pd.DataFrame(audit), d


def fit_numeric(values, train_mask):
    """Fit medians, means and population std on the training partition alone."""
    v = np.asarray(values,dtype=float)
    train = v[np.asarray(train_mask)]
    if not len(train): raise ValueError('Empty training partition')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        med = np.nanmedian(train,axis=0)
    med = np.where(np.isfinite(med),med,0)
    filled = np.where(np.isfinite(v),v,med)
    mu, sd = filled[np.asarray(train_mask)].mean(axis=0), filled[np.asarray(train_mask)].std(axis=0)
    sd = np.where(sd>0,sd,1)
    return ((filled-mu)/sd).astype(np.float32), {'median':med.tolist(),'mean':mu.tolist(),'std':sd.tolist()}


def modeling_cohort(root, d):
    """Keep audit records but omit known resumed/ambiguous fixtures from all history."""
    d = d.copy()
    d['exclusion_reason'] = ''
    ambiguous = d[['HTHG','HTAG']].isna().any(axis=1)
    d.loc[ambiguous,'exclusion_reason'] = 'missing_halftime_score_possible_administrative_result'
    exceptions = pd.read_csv(root/'config/match_exclusions.csv')
    for r in exceptions.itertuples():
        mask = (d.league.eq(r.league) & d.season_start.eq(r.season_start) &
                d.home_team.eq(r.home_team) & d.away_team.eq(r.away_team))
        if int(mask.sum()) != 1:
            raise ValueError(f'Exclusion must match exactly one fixture: {r}')
        d.loc[mask,'exclusion_reason'] = r.reason
    d['model_eligible'] = d.exclusion_reason.eq('')
    d.to_csv(root/'data/processed/matches_clean.csv',index=False,date_format='%Y-%m-%d')
    d.loc[~d.model_eligible].to_csv(root/'reports/excluded_matches.csv',index=False,date_format='%Y-%m-%d')
    cohort = d.loc[d.model_eligible].copy().reset_index(drop=True)
    cohort.to_csv(root/'data/processed/model_matches.csv',index=False,date_format='%Y-%m-%d')
    return cohort


def export_model_inputs(root, d, features, sequences, audit):
    out = root/'data/processed'
    features.to_csv(out/'features_prematch.csv',index=False,float_format='%.8g')
    audit.to_csv(out/'feature_audit.csv',index=False)
    columns = features.columns.drop('match_id').tolist()
    train = d.split.eq('train').to_numpy()
    x, scaler = fit_numeric(features[columns].to_numpy(),train)
    missing = features[columns].isna().to_numpy(dtype=np.float32)
    x = np.concatenate([x,missing],axis=1)
    flat = sequences['values'].reshape(-1,len(SEQ))
    valid = sequences['mask'].reshape(-1)
    train_steps = np.broadcast_to(train[:,None,None],sequences['mask'].shape).reshape(-1) & valid
    sx, seq_scaler = fit_numeric(flat,train_steps)
    sx[~valid] = 0
    sx = sx.reshape(sequences['values'].shape)
    observed = np.isfinite(sequences['values']) & sequences['mask'][...,None]
    team_keys = sorted(set(d.loc[train,'home_team_key']) | set(d.loc[train,'away_team_key']))
    vocab = {key:i+1 for i,key in enumerate(team_keys)}
    team_ids = np.array([[vocab.get(h,0),vocab.get(a,0)] for h,a in zip(d.home_team_key,d.away_team_key)],dtype=np.int32)
    np.savez_compressed(out/'model_inputs.npz', X=x,y=d.target.to_numpy(dtype=np.int64),
        match_id=d.match_id.to_numpy(dtype=str),split=d.split.to_numpy(dtype=str),team_ids=team_ids,
        sequence_values=sx,sequence_mask=sequences['mask'],sequence_observed=observed)
    np.savez_compressed(out/'sequences_raw.npz',**sequences,match_id=d.match_id.to_numpy(dtype=str))
    write_json(out/'feature_manifest.json',{'primary_numeric_features':columns,
        'model_matrix_columns':columns+[c+'__missing' for c in columns],
        'sequence_features':SEQ,'target_mapping':CLASS,'side_order':['home','away'],
        'sequence_order':'oldest to newest, left aligned; trailing padding excluded by mask',
        'cutoff':'all source match dates strictly less than target match date',
        'no_odds':True,'elo':{'initial':1500,'k':20,'home_advantage':60,'annual_retention':0.75},
        'preprocessing_fit_partition':'train (season_start <= 2017)',
        'team_vocabulary':vocab,'unknown_team_id':0,'numeric_scaler':scaler,'sequence_scaler':seq_scaler})
    d[['match_id','league','season_start','date','split','covid_season','target']].to_csv(out/'split_assignments.csv',index=False,date_format='%Y-%m-%d')
    return len(columns),x.shape[1]


def market_probabilities(odds):
    out = odds[['match_id','league','season_start','date']].copy()
    # Fixed bookmaker across years avoids switching between market-average definitions.
    # Separate early/closing benchmark cohorts; do not backfill one with the other.
    for name,cols in [('b365_pre',['B365H','B365D','B365A']),('pinnacle_close',['PSCH','PSCD','PSCA'])]:
        a = odds.reindex(columns=cols).to_numpy(dtype=float)
        valid = np.isfinite(a).all(axis=1) & (a>1).all(axis=1)
        p = np.full_like(a,np.nan)
        inv = 1/a[valid]
        p[valid] = inv/inv.sum(axis=1,keepdims=True)
        out[name+'_available'] = valid
        for j,c in enumerate(['H','D','A']): out[name+'_p_'+c] = p[:,j]
    return out


def report(root,d,odds,schema,issues,feature_count,matrix_count):
    rep = root/'reports'
    rows=[]
    for (league,year),g in d.groupby(['league','season_start']):
        teams = len(set(g.home_team)|set(g.away_team))
        row={'league':league,'season_start':int(year),'season':g.season.iloc[0],'matches':len(g),'teams':teams,
             'round_robin_reference':teams*(teams-1),'delta_vs_round_robin':len(g)-teams*(teams-1),
             'first_date':str(g.date.min().date()),'last_date':str(g.date.max().date()),
             'home_win':int(g.FTR.eq('H').sum()),'draw':int(g.FTR.eq('D').sum()),'away_win':int(g.FTR.eq('A').sum())}
        for c in ['HS','AS','HST','AST','HC','AC','HF','AF','HY','AY','HR','AR','kickoff_time_source']:
            row[c+'_missing_pct']=round(float(g[c].isna().mean()*100),3) if c in g else 100.0
        rows.append(row)
    coverage = pd.DataFrame(rows)
    coverage.to_csv(rep/'coverage_by_league_season.csv',index=False)
    missing = d.isna().sum().rename('missing_count').to_frame()
    missing['missing_percent'] = (missing.missing_count/len(d)*100).round(4)
    missing.to_csv(rep/'cleaned_missingness.csv',index_label='column')
    by_split=d.groupby('split').agg(matches=('match_id','size'),first_date=('date','min'),last_date=('date','max'))
    by_split.to_csv(rep/'split_summary.csv',date_format='%Y-%m-%d')
    benchmark = market_probabilities(odds)
    benchmark.to_csv(root/'data/processed/odds_benchmarks.csv',index=False,date_format='%Y-%m-%d')
    cov=benchmark.groupby(['league','season_start'])[['b365_pre_available','pinnacle_close_available']].agg(['sum','count'])
    cov.columns=['_'.join(c) for c in cov.columns]
    cov.to_csv(rep/'odds_coverage.csv')
    summary={'source_csv_count':100,'match_count':len(d),'league_counts':d.league.value_counts().sort_index().to_dict(),
        'split_counts':d.split.value_counts().to_dict(),'class_counts':d.FTR.value_counts().to_dict(),
        'date_min':str(d.date.min().date()),'date_max':str(d.date.max().date()),
        'unique_team_keys':len(set(d.home_team_key)|set(d.away_team_key)),
        'raw_source_column_count':int(schema.column.nunique()),'raw_columns_per_file_min':int(schema.groupby('source_file').size().min()),
        'raw_columns_per_file_max':int(schema.groupby('source_file').size().max()),
        'odds_column_count':len(odds.columns)-4,'primary_feature_count':feature_count,'matrix_column_count_including_missing_flags':matrix_count,
        'cleaning_events':dict(Counter(x['reason'] for x in issues)),
        'unclassified_columns':sorted(schema.loc[schema.role.eq('unclassified_excluded'),'column'].unique().tolist()),
        'b365_pre_coverage':int(benchmark.b365_pre_available.sum()),'pinnacle_close_coverage':int(benchmark.pinnacle_close_available.sum()),
        'non_round_robin_counts':coverage.loc[coverage.delta_vs_round_robin.ne(0),['league','season','matches','round_robin_reference','delta_vs_round_robin']].to_dict('records')}
    write_json(rep/'summary.json',summary)
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=ROOT);args=p.parse_args()
    d,odds,schema,issues=clean(args.root)
    all_matches=d.copy()
    d=modeling_cohort(args.root,d)
    f,seq,audit,d=build_features(d)
    fc,mc=export_model_inputs(args.root,d,f,seq,audit)
    summary=report(args.root,all_matches,odds,schema,issues,fc,mc)
    summary['model_match_count']=len(d)
    summary['model_split_counts']=d.split.value_counts().to_dict()
    summary['excluded_match_count']=len(all_matches)-len(d)
    write_json(args.root/'reports/summary.json',summary)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
