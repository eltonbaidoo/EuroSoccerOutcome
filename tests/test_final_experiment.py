import sys, unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from final_experiment import GRU, probabilities, temperature_fit, paired_interval
from evaluation import probability_metrics

class FinalExperimentTests(unittest.TestCase):
    def test_padding_has_no_effect_and_empty_history_is_zero(self):
        torch.manual_seed(1);model=GRU([0]);model.eval()
        seq=torch.randn(3,2,10,20);mask=torch.zeros(3,2,10,dtype=torch.bool)
        mask[0,:,:3]=True;mask[1,:,:7]=True
        altered=seq.clone();altered[~mask]=9999
        with torch.no_grad():
            a=model.encode(seq,mask);b=model.encode(altered,mask)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(a[2],torch.zeros(64))
    def test_temperature_preserves_argmax_and_never_worsens_fit(self):
        logits=np.array([[12,0,0],[12,0,0],[0,12,0],[0,0,12]],float);y=np.array([0,1,1,2])
        t=temperature_fit(logits,y)
        self.assertGreater(t,0)
        p=probabilities(logits);q=probabilities(logits,t)
        np.testing.assert_array_equal(p.argmax(1),q.argmax(1))
        self.assertLessEqual(probability_metrics(y,q)['log_loss'],probability_metrics(y,p)['log_loss']+1e-12)
    def test_paired_bootstrap_identical_predictions_is_zero(self):
        y=np.array([0,1,2,0]);p=np.full((4,3),1/3)
        result=paired_interval(y,p,p,np.array(['a','a','b','c']),50)
        self.assertEqual(result['mean_difference'],0);self.assertEqual(result['lower'],0);self.assertEqual(result['upper'],0)
    def test_eval_mode_disables_dropout(self):
        from final_experiment import MLP
        m=MLP([0,1]);m.eval();x=torch.ones(4,2)
        with torch.no_grad():torch.testing.assert_close(m(x,None,None),m(x,None,None))


class SavedStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        cls.root=Path(__file__).resolve().parents[1]
        cls.public=cls.root/'reports/final'
        if not (cls.public/'evaluation_receipt.json').exists():raise unittest.SkipTest('Run frozen final evaluation first')
        cls.read=lambda self,name:json.loads((self.public/(name+'.json')).read_text())
    def test_receipt_matches_frozen_selection(self):
        import hashlib
        receipt=self.read('evaluation_receipt');selection=self.read('selection')
        self.assertEqual(receipt['selection_sha256'],hashlib.sha256((self.public/'selection.json').read_bytes()).hexdigest())
        self.assertEqual(selection['counts'],dict(train=23733,development=3551,calibration=1826,test=7153))
        self.assertFalse(selection['final_test_evaluated']);self.assertTrue(receipt['final_test_evaluated'])
    def test_restored_checkpoints_match_development_minimum(self):
        for name in self.read('selection')['selected_neural']:
            record=self.read(name)
            chosen=next(v for v in record['history'] if v['epoch']==record['best_epoch'])
            self.assertAlmostEqual(chosen['development_log_loss'],record['development']['log_loss'],places=10)
            self.assertLessEqual(record['development']['log_loss'],min(v['development_log_loss'] for v in record['history'])+1e-6)
    def test_temperature_does_not_change_test_labels(self):
        import pandas as pd
        path=self.root/'experiments/final/test_predictions.csv'
        if not path.exists():self.skipTest('Private predictions not available')
        d=pd.read_csv(path)
        for name in self.read('selection')['selected_neural']:
            a=d[[name+'_'+k for k in 'HDA']].to_numpy().argmax(1)
            b=d[[name+'_cal_'+k for k in 'HDA']].to_numpy().argmax(1)
            np.testing.assert_array_equal(a,b)
    def test_saved_test_metrics_match_independent_library(self):
        import pandas as pd
        from sklearn.metrics import log_loss, accuracy_score
        path=self.root/'experiments/final/test_predictions.csv'
        if not path.exists():self.skipTest('Private predictions not available')
        d=pd.read_csv(path);self.assertEqual(len(d),7153);self.assertFalse(d.match_id.duplicated().any())
        self.assertTrue(d.season_start.between(2021,2024).all())
        for name,m in self.read('final_metrics').items():
            if name=='always_home':continue
            p=d[[name+'_'+k for k in 'HDA']].to_numpy()
            self.assertAlmostEqual(log_loss(d.target,p,labels=[0,1,2]),m['log_loss'],places=10)
            self.assertAlmostEqual(accuracy_score(d.target,p.argmax(1)),m['accuracy'],places=10)

if __name__=='__main__':unittest.main()
