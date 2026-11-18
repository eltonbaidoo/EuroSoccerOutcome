"""Invariance tests target real leakage risks, plus validation of all built rows."""
import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from pipeline import build_features, fit_numeric, market_probabilities, ROOT


def fixture():
    rows=[]
    for i,(day,h,a,hg,ag) in enumerate([
        ('2017-08-01','A','B',2,0),('2017-08-01','C','D',1,1),
        ('2017-08-08','A','C',0,1),('2017-08-15','B','A',1,3),
        ('2017-08-22','C','B',2,2)]):
        rows.append(dict(match_id=f'{i:020d}',date=pd.Timestamp(day),league='E0',season_start=2017,
          home_team=h,away_team=a,home_team_key='E0:'+h,away_team_key='E0:'+a,
          FTHG=hg,FTAG=ag,FTR='H' if hg>ag else 'A' if hg<ag else 'D',
          HS=10+i,AS=8+i,HST=5,AST=4))
    return pd.DataFrame(rows)


class TemporalTests(unittest.TestCase):
    def test_current_and_future_results_cannot_change_earlier_features(self):
        d=fixture(); f,s,_,_=build_features(d)
        changed=d.copy()
        changed.loc[2:,['FTHG','FTAG','HS','AS','HST','AST']]=[9,0,30,1,15,0]
        changed.loc[2:,'FTR']='H'
        f2,s2,_,_=build_features(changed)
        pd.testing.assert_frame_equal(f.iloc[:3],f2.iloc[:3])
        np.testing.assert_allclose(s['values'][:3],s2['values'][:3],equal_nan=True)
        self.assertFalse(f.iloc[3:].equals(f2.iloc[3:]))

    def test_same_day_result_excluded_even_if_same_team_appears_twice(self):
        d=fixture();d.loc[1,['home_team','home_team_key']]=['A','E0:A']
        f,s,_,_=build_features(d)
        self.assertEqual(f.loc[1,'home_history_count'],0)
        self.assertFalse(s['mask'][1,0].any())

    def test_rolling_values_and_rest(self):
        f,s,_,_=build_features(fixture())
        self.assertEqual(f.loc[2,'home_all_points_mean5'],3)
        self.assertEqual(f.loc[2,'home_rest_days'],7)
        self.assertEqual(f.loc[3,'away_all_points_mean5'],1.5)
        self.assertEqual(f.loc[3,'away_venue_n5'],0)
        self.assertEqual(s['values'][3,1,0,0],2)
        self.assertEqual(s['values'][3,1,1,0],0)
        self.assertEqual(int(s['mask'][3,1].sum()),2)

    def test_input_row_order_does_not_matter(self):
        f,s,_,_=build_features(fixture())
        f2,s2,_,_=build_features(fixture().sample(frac=1,random_state=42))
        pd.testing.assert_frame_equal(f,f2)
        np.testing.assert_allclose(s['values'],s2['values'],equal_nan=True)

    def test_append_future_match_does_not_change_past(self):
        d=fixture();f,s,_,_=build_features(d)
        future=d.iloc[[-1]].copy();future['date']=pd.Timestamp('2025-08-01');future['season_start']=2025;future['match_id']='future'
        f2,s2,_,_=build_features(pd.concat([d,future]))
        pd.testing.assert_frame_equal(f,f2.iloc[:len(d)])
        np.testing.assert_allclose(s['values'],s2['values'][:len(d)],equal_nan=True)

    def test_odds_cannot_affect_features_or_sequences(self):
        d=fixture();d['B365H']=2.5;d['AvgH']=2.4;d['PSCH']=2.3
        f,s,_,_=build_features(d)
        d[['B365H','AvgH','PSCH']]=9999
        f2,s2,_,_=build_features(d)
        pd.testing.assert_frame_equal(f,f2)
        np.testing.assert_allclose(s['values'],s2['values'],equal_nan=True)

    def test_preprocessing_ignores_validation_and_test(self):
        values=np.array([[1,np.nan],[3,np.nan],[50,2],[100,4]],float)
        x,a=fit_numeric(values,[True,True,False,False])
        values[2:]=99999
        x2,b=fit_numeric(values,[True,True,False,False])
        self.assertEqual(a,b)
        np.testing.assert_array_equal(x[:2],x2[:2])
        self.assertTrue(np.isfinite(x).all())

    def test_odds_invalid_prices_missing_and_probabilities_normalized(self):
        d=pd.DataFrame({'match_id':['a','b'],'league':['E0']*2,'season_start':[2005]*2,'date':['2005-08-01']*2,
                        'B365H':[2,0],'B365D':[3,np.nan],'B365A':[4,2]})
        b=market_probabilities(d)
        self.assertAlmostEqual(b.loc[0,['b365_pre_p_H','b365_pre_p_D','b365_pre_p_A']].sum(),1)
        self.assertFalse(b.loc[1,'b365_pre_available'])
        self.assertFalse(b.pinnacle_close_available.any())


class BuiltDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        out=ROOT/'data/processed'
        if not (out/'model_inputs.npz').exists(): raise unittest.SkipTest('Run pipeline first')
        cls.d=pd.read_csv(out/'model_matches.csv',parse_dates=['date'],low_memory=False)
        cls.f=pd.read_csv(out/'features_prematch.csv')
        cls.a=pd.read_csv(out/'feature_audit.csv',parse_dates=['date','home_latest_history_date','away_latest_history_date'])
        cls.s=np.load(out/'sequences_raw.npz')
        cls.m=np.load(out/'model_inputs.npz')
        cls.manifest=json.loads((out/'feature_manifest.json').read_text())

    def test_all_history_precedes_fixture_and_matches_source(self):
        date_by_id=self.d.set_index('match_id').date.dt.strftime('%Y-%m-%d').to_dict()
        for side in ['home','away']:
            dates=self.a[side+'_latest_history_date']
            self.assertTrue(((dates<self.a.date)|dates.isna()).all())
        dates=self.d.date.dt.strftime('%Y-%m-%d').to_numpy()[:,None,None]
        valid=self.s['mask']
        self.assertTrue((self.s['history_date'][valid]<np.broadcast_to(dates,valid.shape)[valid]).all())
        expected=np.array([date_by_id[x] for x in self.s['history_match_id'][valid]])
        np.testing.assert_array_equal(expected,self.s['history_date'][valid])

    def test_inputs_are_aligned_finite_and_odds_free(self):
        np.testing.assert_array_equal(self.d.match_id,self.f.match_id)
        np.testing.assert_array_equal(self.d.match_id,self.m['match_id'])
        self.assertTrue(np.isfinite(self.m['X']).all())
        self.assertTrue(np.isfinite(self.m['sequence_values']).all())
        cols=self.manifest['primary_numeric_features']
        self.assertEqual(cols,self.f.columns.drop('match_id').tolist())
        self.assertTrue(all(c=='season_day' or c=='elo_difference' or c.startswith(('home_','away_')) for c in cols))
        self.assertFalse(any(x in cols for x in ['target','FTR','FTHG','FTAG','B365H','AvgH','PSCH','split','season_start']))
        expected=np.where(self.d.FTHG>self.d.FTAG,0,np.where(self.d.FTHG<self.d.FTAG,2,1))
        np.testing.assert_array_equal(expected,self.m['y'])

    def test_splits_are_strictly_chronological(self):
        self.assertLess(self.d[self.d.split=='train'].date.max(),self.d[self.d.split=='validation'].date.min())
        self.assertLess(self.d[self.d.split=='validation'].date.max(),self.d[self.d.split=='test'].date.min())
        self.assertEqual(len(self.d.groupby(['league','season_start'])),100)
        self.assertFalse(self.d.match_id.duplicated().any())

    def test_train_only_team_vocabulary_and_scaler(self):
        train=self.d.split.eq('train')
        keys=set(self.d.loc[train,'home_team_key'])|set(self.d.loc[train,'away_team_key'])
        self.assertEqual(keys,set(self.manifest['team_vocabulary']))
        _,params=fit_numeric(self.f[self.manifest['primary_numeric_features']],train)
        # CSV is deliberately serialized to 8 significant digits; allow that rounding.
        for name in ['median','mean','std']:
            np.testing.assert_allclose(params[name],self.manifest['numeric_scaler'][name],rtol=1e-6,atol=1e-6)
        self.assertTrue((self.m['sequence_values'][~self.m['sequence_mask']]==0).all())

if __name__=='__main__': unittest.main(verbosity=2)
