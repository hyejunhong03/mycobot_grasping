import importlib.util
from pathlib import Path
import unittest
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('onset',ROOT/'experiments/vla/e4_bias_onset.py')
onset=importlib.util.module_from_spec(spec);spec.loader.exec_module(onset)
class Followup(unittest.TestCase):
 def test_matched_seed_controls_preserve_original_interventions(self):
  baseline=yaml.safe_load((ROOT/'configs/vla/e_series.yaml').read_text());new=yaml.safe_load((ROOT/'configs/vla/e_matched_seeds.yaml').read_text())
  for k,v in baseline.items():
   if k not in ['output','variants']:self.assertEqual(v,new[k],k)
  self.assertEqual(len(new['variants']),4)
  for name,spec in new['variants'].items():
   family,seed=name.rsplit('_s',1);self.assertEqual(spec['seed'],int(seed));self.assertIn(int(seed),[43,44])
   self.assertEqual({k:v for k,v in spec.items() if k!='seed'},baseline['variants'][family])
 def test_no_extrapolation_or_time_reversal_in_temporal_comparison(self):
  q=np.array([[0.,2.],[2.,4.]])
  np.testing.assert_allclose(onset.interp(.5,np.array([0.,1.]),q),[1.,3.])
  for t in [-.01,1.01]:
   with self.assertRaises(ValueError):onset.interp(t,np.array([0.,1.]),q)
  with self.assertRaises(ValueError):onset.interp(.5,np.array([1.,0.]),q)
 def test_identical_pose_has_zero_lateral_error(self):
  q=np.array([0.,-.5,-.9,-.2,0.,0.]);self.assertAlmostEqual(onset.tangent_delta(q,q,[.18,.01]),0.)
