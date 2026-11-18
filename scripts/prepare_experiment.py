"""Refit preprocessing for a chronological fold or an unseen-league experiment."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pipeline import ROOT, fit_numeric, write_json


def prepare(root, output, train_end=2017, validation_start=2018, validation_end=2020, test_start=2021, test_end=2024, holdout=None):
    if not train_end < validation_start <= validation_end < test_start <= test_end:
        raise ValueError('Split periods must be disjoint and chronological')
    d=pd.read_csv(root/'data/processed/model_matches.csv',low_memory=False)
    f=pd.read_csv(root/'data/processed/features_prematch.csv')
    seq=np.load(root/'data/processed/sequences_raw.npz')
    assert (d.match_id==f.match_id).all()
    np.testing.assert_array_equal(d.match_id.to_numpy(dtype=str),seq['match_id'])
    split=np.full(len(d),'unused',dtype='<U10')
    source=np.ones(len(d),dtype=bool) if holdout is None else d.league.ne(holdout).to_numpy()
    split[(d.season_start<=train_end)&source]='train'
    split[d.season_start.between(validation_start,validation_end)&source]='validation'
    target=np.ones(len(d),dtype=bool) if holdout is None else d.league.eq(holdout).to_numpy()
    split[d.season_start.between(test_start,test_end)&target]='test'
    train=split=='train'
    columns=f.columns.drop('match_id').tolist()
    x,params=fit_numeric(f[columns],train)
    x=np.concatenate([x,f[columns].isna().to_numpy(dtype=np.float32)],axis=1)
    valid=seq['mask'].reshape(-1)
    train_steps=np.broadcast_to(train[:,None,None],seq['mask'].shape).reshape(-1)&valid
    sx,sp=fit_numeric(seq['values'].reshape(-1,seq['values'].shape[-1]),train_steps)
    sx[~valid]=0
    sx=sx.reshape(seq['values'].shape)
    observed=np.isfinite(seq['values'])&seq['mask'][...,None]
    keys=sorted(set(d.loc[train,'home_team_key'])|set(d.loc[train,'away_team_key']))
    vocab={k:i+1 for i,k in enumerate(keys)}
    tids=np.array([[vocab.get(h,0),vocab.get(a,0)] for h,a in zip(d.home_team_key,d.away_team_key)],dtype=np.int32)
    keep=split!='unused'
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/'inputs.npz',X=x[keep],y=d.target.to_numpy(dtype=np.int64)[keep],
        split=split[keep],match_id=d.match_id.to_numpy(dtype=str)[keep],team_ids=tids[keep],
        sequence_values=sx[keep],sequence_mask=seq['mask'][keep],sequence_observed=observed[keep])
    write_json(output/'preprocessing.json',{'train_end':train_end,'validation_start':validation_start,
        'validation_end':validation_end,'test_start':test_start,'test_end':test_end,'holdout_league':holdout,
        'feature_columns':columns,'numeric_scaler':params,'sequence_scaler':sp,'team_vocabulary':vocab,
        'unknown_team_id':0,'split_counts':{s:int((split==s).sum()) for s in ['train','validation','test']},
        'history_policy':'Observed earlier matches from target league may supply covariates, but target-league rows never fit preprocessing or model weights.'})
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--holdout-league',choices=['E0','D1','I1','SP1','F1'])
    p.add_argument('--train-end',type=int,default=2017)
    p.add_argument('--validation-start',type=int,default=2018);p.add_argument('--validation-end',type=int,default=2020)
    p.add_argument('--test-start',type=int,default=2021);p.add_argument('--test-end',type=int,default=2024)
    a=p.parse_args()
    print(prepare(a.root,a.output,a.train_end,a.validation_start,a.validation_end,a.test_start,a.test_end,a.holdout_league))
