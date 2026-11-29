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

if __name__=='__main__':unittest.main()
