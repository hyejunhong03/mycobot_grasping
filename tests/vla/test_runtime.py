import unittest
from pathlib import Path
import numpy as np,yaml
from vla.runtime import observation_ready,measured_state_reason,append_failure

class RuntimeGuards(unittest.TestCase):
    def test_new_but_stale_frame_must_wait(self):
        self.assertFalse(observation_ready(1.,1.01,1.2,.9,.1))
        self.assertTrue(observation_ready(1.15,1.16,1.2,.9,.1))
    def test_repeated_future_and_nonfinite_frames_rejected(self):
        for stamp,receipt,now,last in [(1.,1.,1.,1.),(1.1,1.,1.2,0.),(1.,1.2,1.1,0.),(float('nan'),1.,1.,0.)]:
            self.assertFalse(observation_ready(stamp,receipt,now,last,.1))
    def test_observation_failure_does_not_reject_successful_goal(self):
        records=[dict(execution=dict(ok=True))];f=append_failure(records,'fresh_observation_timeout','observation',2.)
        self.assertNotIn('rejection',records[0]);self.assertIsNone(f['command_index'])
    def test_pending_goal_failure_and_success_guard(self):
        records=[{},dict(execution=dict(ok=True))];append_failure(records,'velocity_limit','validation',1.,0)
        self.assertEqual(records[0]['rejection'],'velocity_limit')
        with self.assertRaises(ValueError):append_failure(records,'bad','validation',1.,1)
    def test_state_guard_preserves_measurements_and_tolerance(self):
        cfg=yaml.safe_load((Path(__file__).resolve().parents[2]/'configs/vla/m0.yaml').read_text());q=np.zeros(7);q[6]=1.00005
        self.assertIsNone(measured_state_reason(q,cfg));self.assertEqual(q[6],1.00005)
        q[6]=1.0002;self.assertEqual(measured_state_reason(q,cfg),'measured_state_range')
        q[0]=np.nan;self.assertEqual(measured_state_reason(q,cfg),'state_shape')
if __name__=='__main__':unittest.main()
