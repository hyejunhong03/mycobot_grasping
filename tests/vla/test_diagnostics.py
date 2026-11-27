import copy
from pathlib import Path
import unittest
import numpy as np
import yaml
from vla.diagnostics import motion_details,crossing_time


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.cfg=yaml.safe_load((Path(__file__).resolve().parents[2]/'configs/vla/m0.yaml').read_text())
        for k in ('arm','gripper'):
            self.cfg[k]['probe_velocity_rad_s']=2.
            self.cfg[k]['probe_acceleration_rad_s2']=10.

    def test_boundary_vs_internal_and_all_violations(self):
        q=np.zeros(7);q[6]=.5;a=np.tile(q,(2,1));a[0,0]=.15;a[1,0]=-.15
        r=motion_details(a,[.1,.2],q,0,np.zeros(7),self.cfg)
        self.assertEqual(r['first_reason'],'velocity_limit')
        self.assertTrue(any(e['kind']=='acceleration' and e['location']=='entry_boundary' for e in r['events']))
        self.assertTrue(any(e['kind']=='acceleration' and e['location']=='inside_chunk' for e in r['events']))
        self.assertTrue(any(e['kind']=='velocity' and e['location']=='inside_chunk' for e in r['events']))

    def test_actual_velocity_is_used_not_assumed_zero(self):
        q=np.zeros(7);q[6]=.5;a=np.tile(q,(2,1));a[:,0]=[.15,.30]
        v=np.zeros(7);v[0]=1.5
        self.assertIsNone(motion_details(a,[.1,.2],q,0,v,self.cfg)['first_reason'])
        self.assertEqual(motion_details(a,[.1,.2],q,0,np.zeros(7),self.cfg)['first_reason'],'acceleration_limit')

    def test_crossing_is_first_directional_interpolated_crossing(self):
        self.assertAlmostEqual(crossing_time([0,1,2],[1,.4,.9],.7,-1),.5)
        self.assertAlmostEqual(crossing_time([0,1,2],[1,.4,.9],.7,1),1.6)
        self.assertIsNone(crossing_time([0,1],[.5,.4],.7,-1))

    def test_gripper_rate_uses_drive_radians(self):
        self.cfg['gripper']['probe_velocity_rad_s']=.8
        q=np.zeros(7);q[6]=.5;a=np.tile(q,(2,1));a[:,6]=[.6,.7]
        velocity=np.zeros(7);velocity[6]=.89
        result=motion_details(a,[.1,.2],q,0,velocity,self.cfg)
        self.assertEqual(result['first_reason'],'velocity_limit')
        self.assertAlmostEqual(result['secant_velocity'][0][6],.89)
        self.assertAlmostEqual(result['sampled_acceleration'][0][6],0.)

    def test_measured_tolerance_does_not_relax_command_limits(self):
        q=np.zeros(7);q[6]=1.00005;a=np.tile(q,(2,1))
        result=motion_details(a,[.1,.2],q,0,np.zeros(7),self.cfg)
        self.assertEqual(result['first_reason'],'gripper_range')
        self.assertEqual([e['kind'] for e in result['events']],['command_range','command_range'])


if __name__=='__main__':unittest.main()
