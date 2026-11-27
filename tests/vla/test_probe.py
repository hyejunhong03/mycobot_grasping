import copy
from pathlib import Path
import unittest
import numpy as np
import yaml
from vla.probe import evaluate,grid,validate_splits,fit_ridge,predict


class ProbeContract(unittest.TestCase):
    def test_mae_l2_relative_and_boundary_are_distinct(self):
        m=evaluate([[6.,8.]],[[0.,0.]],[50.])
        self.assertEqual(m['pixel_mae'],7.)
        self.assertEqual(m['mean_l2_pixel_error'],10.)
        self.assertAlmostEqual(m['relative_error']['mean'],.2)
        self.assertEqual(evaluate([[5.,5.]],[[0.,0.]],[20.])['grade'],'excellent')
        self.assertEqual(evaluate([[10.,10.]],[[0.,0.]],[20.])['grade'],'further_validation')
        p=np.zeros((20,2));p[0,0]=16.
        self.assertTrue(evaluate(p,np.zeros_like(p),np.ones(20))['large_error_pass'])
        p[1,0]=15.
        self.assertEqual(evaluate(p,np.zeros_like(p),np.ones(20))['large_error_count'],1)
        p[1,0]=15.01
        self.assertFalse(evaluate(p,np.zeros_like(p),np.ones(20))['large_error_pass'])

    def test_invalid_predictions_not_silently_removed(self):
        for pred,width in (([[np.nan,1.]],[10.]),([[1.,1.]],[0.])):
            with self.assertRaises(ValueError):evaluate(pred,[[0.,0.]],width)
        self.assertGreater(evaluate([[1000.,0.]],[[0.,0.]],[10.])['pixel_mae'],100.)

    def test_family_colour_variants_cannot_cross_split(self):
        cfg=yaml.safe_load((Path(__file__).resolve().parents[2]/'configs/vla/m1_5.yaml').read_text())
        rows=grid(cfg)
        self.assertEqual(len(rows),80)
        self.assertEqual({s:sum(r['split']==s for r in rows) for s in ('train','validation','test')},
                         dict(train=48,validation=16,test=16))
        for i,r in enumerate(rows):r['rgb_sha256']=str(i)
        self.assertEqual(validate_splits(rows),0)
        duplicate=copy.deepcopy(rows[0]);duplicate['split']='test' if duplicate['split']!='test' else 'train'
        duplicate['rgb_sha256']='different-colour-image'
        with self.assertRaisesRegex(ValueError,'Split leakage'):validate_splits(rows+[duplicate])

    def test_linear_probe_generalizes_without_fitting_test_statistics(self):
        x=np.arange(5.)[:,None]; y=np.c_[2*x[:,0]+3,-x[:,0]+7]
        model=fit_ridge(x,y,1e-8)
        np.testing.assert_allclose(predict(model,[[10.]]),[[23.,-3.]],atol=1e-6)
        np.testing.assert_array_equal(model['x_mean'],[2.])


if __name__=='__main__':unittest.main()
