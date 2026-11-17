import unittest
from pathlib import Path
import numpy as np
import yaml
from vla.data.alignment import interpolate, make_steps

C = yaml.safe_load((Path(__file__).resolve().parents[2]/'configs/vla/m0.yaml').read_text())
A = yaml.safe_load((Path(__file__).resolve().parents[2]/'configs/vla/m1.yaml').read_text())['alignment']


class Alignment(unittest.TestCase):
    def fixture(self):
        t=np.arange(0, 3.001, .02)
        actual=np.tile(np.r_[np.full(6, .2), .8], (len(t),1))
        ref=np.tile(np.r_[np.full(6, .4)], (len(t),1))
        grip=np.tile([-.295]*6, (len(t),1))  # g=.5, distinct from actual g=.8
        signals={'joints':np.c_[t,t,t,actual], 'arm':np.c_[t,t,t,ref,ref],
                 'gripper':np.c_[t,t,t,grip,grip]}
        frames=[dict(stamp=float(s),received_sim=float(s+.005)) for s in np.arange(.2, 2.91, 1/15)]
        return signals, frames

    def test_desired_not_actual_and_episode_padding(self):
        signals,frames=self.fixture()
        steps,report=make_steps(signals,frames,.2,2.8,C,A)
        np.testing.assert_allclose(steps['qg_actual'][:,:6],.2)
        np.testing.assert_allclose(steps['action'][steps['action_mask']][:,:6],.4)
        np.testing.assert_allclose(steps['action'][steps['action_mask']][:,6],.5)
        self.assertTrue((steps['action_time'][steps['action_mask']]<=2.8).all())
        self.assertTrue((steps['action'][~steps['action_mask']]==0).all())
        self.assertGreater((~steps['action_mask']).sum(),0)

    def test_receipt_is_causal_not_only_header(self):
        signals,frames=self.fixture()
        frames[2]['received_sim']=2.0
        steps,_=make_steps(signals,frames,.2,2.8,C,A)
        self.assertTrue((steps['t_obs']<=steps['t_decision']).all())
        self.assertTrue((steps['image_received_sim']<=steps['t_decision']).all())
        self.assertFalse((steps['frame_index']==2).any())

    def test_signal_gap_and_extrapolation_mask(self):
        values,valid=interpolate([0,.01,1],np.array([[0],[1],[2]]),[-.1,.005,.5,1,1.1],.02)
        np.testing.assert_array_equal(valid,[False,True,False,True,False])
        self.assertAlmostEqual(values[1,0],.5)
        with self.assertRaises(ValueError):
            interpolate([0,.1,.05],np.zeros((3,1)),[.04],.02)

    def test_dropout_rejected_and_reuse_blocked(self):
        signals,frames=self.fixture()
        frames=[f for f in frames if not .8<f['stamp']<1.4]
        steps,report=make_steps(signals,frames,.2,2.8,C,A)
        self.assertGreater(report['rejected']['stale_image'],0)
        self.assertEqual(len(np.unique(steps['frame_index'])),len(steps['frame_index']))

    def test_late_joint_receipt_is_not_future_input(self):
        signals,frames=self.fixture()
        # Their header timestamps look usable but none of these samples arrived yet.
        signals['joints'][:,1]=5.
        with self.assertRaisesRegex(ValueError,'No valid training observations'):
            make_steps(signals,frames,.2,2.8,C,A)

if __name__=='__main__':
    unittest.main()
