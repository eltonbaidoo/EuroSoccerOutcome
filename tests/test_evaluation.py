import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, f1_score, accuracy_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluation import probability_metrics, classification_metrics, training_prior, development_masks

class EvaluationTests(unittest.TestCase):
    def test_perfect_predictions(self):
        m=probability_metrics([0,1,2],np.eye(3))
        self.assertEqual(m,dict(accuracy=1.0,macro_f1=1.0,log_loss=0.0,brier=0.0,rps=0.0))
    def test_uniform_hand_calculation(self):
        m=probability_metrics([0],[[1/3]*3])
        self.assertAlmostEqual(m['log_loss'],np.log(3))
        self.assertAlmostEqual(m['brier'],2/3)
        self.assertAlmostEqual(m['rps'],5/18)
    def test_rps_distinguishes_adjacent_and_opposite_errors(self):
        self.assertEqual(probability_metrics([0],[[0,1,0]])['rps'],0.5)
        self.assertEqual(probability_metrics([0],[[0,0,1]])['rps'],1.0)
    def test_matches_independent_sklearn_metrics(self):
        y=np.array([0,0,1,2,2]);p=np.array([[.7,.2,.1],[.2,.5,.3],[.3,.4,.3],[.2,.2,.6],[.4,.35,.25]])
        m=probability_metrics(y,p)
        self.assertAlmostEqual(m['log_loss'],log_loss(y,p,labels=[0,1,2]))
        self.assertAlmostEqual(m['accuracy'],accuracy_score(y,p.argmax(1)))
        self.assertAlmostEqual(m['macro_f1'],f1_score(y,p.argmax(1),average='macro',labels=[0,1,2],zero_division=0))
    def test_invalid_probability_inputs_fail(self):
        for p in [[[.1,.1,.1]],[[np.nan,.5,.5]],[[-.1,.5,.6]],[[.5,.5]]]:
            with self.assertRaises(ValueError):probability_metrics([0],p)
        with self.assertRaises(ValueError):probability_metrics([3],[[.2,.3,.5]])
    def test_prior_uses_only_supplied_training_counts(self):
        np.testing.assert_allclose(training_prior([0,0,1]),[3/6,2/6,1/6])
        self.assertAlmostEqual(classification_metrics([0,0],[0,0])['macro_f1'],1/3)
    def test_calibration_and_test_excluded(self):
        meta=pd.DataFrame({'split':['train','validation','validation','validation','test'], 'season_start':[2017,2018,2019,2020,2021], 'date':pd.to_datetime(['2018-05-01','2018-08-01','2019-08-01','2020-09-01','2021-08-01'])})
        t,v=development_masks(meta)
        np.testing.assert_array_equal(t,[True,False,False,False,False])
        np.testing.assert_array_equal(v,[False,True,True,False,False])
        meta.loc[0,'season_start']=2021
        with self.assertRaises(ValueError):development_masks(meta)

if __name__=='__main__':unittest.main()
