"""Independent checks of the new Teacher plan from perturbed measured poses."""
import sys
from pathlib import Path
import numpy as np
import pytest
import yaml
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/vla'))
pytest.importorskip('rclpy')
from b_recovery import plan_path
from vla.contracts import validate_motion
from mycobot_280_gazebo.kinematics import forward
from mycobot_280_gazebo.gripper_gap import angle_for_width,pad_vertices


def test_recovery_plans_obey_original_limits_and_return_to_cartesian_path():
    source=ROOT/'experiments/vla/artifacts/m1_z20/episodes/S0_00'
    if not source.exists():pytest.skip('Sealed simulator evidence not installed')
    import json
    steps=np.load(source/'steps.npz');meta=json.loads((source/'metadata.json').read_text())
    cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());m2=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text())
    cases=yaml.safe_load((ROOT/'configs/vla/b_series.yaml').read_text())['recovery']
    for k in ['arm','gripper']:
        cfg[k]['probe_velocity_rad_s']=m2['rollout'][k+'_velocity_rad_s'];cfg[k]['probe_acceleration_rad_s2']=m2['rollout'][k+'_acceleration_rad_s2']
    _,_,tool=angle_for_width(pad_vertices(),.025,clearance=-.001)
    for anchor in cases['anchor_s']:
        i=np.argmin(abs(steps['t_obs']-meta['ready_sim']-anchor));nominal=steps['qg_actual'][i].copy();nominal[6]=np.clip(nominal[6],0,1)
        for case in cases['perturbations']:
            actual=nominal.copy();actual[case['joint']-1]+=case['delta_rad']
            times,points,trace=plan_path(actual,nominal,anchor,cfg)
            validate_motion(points,times,actual,0,cfg,current_velocity=np.zeros(7))
            recovered=trace[0]['target']
            assert np.linalg.norm(forward(recovered[:6],tool)[:3,3]-forward(nominal[:6],tool)[:3,3])<.001
            assert np.array_equal(trace[0]['seed'],actual)
            assert all(row['ik_position_error_m']<.001 for row in trace)
            assert not (case['joint']==5 and case['delta_rad']==.005)
            assert [r['name'] for r in trace][-8:]==['lift','move','lower','release','clear1','clear2','open','retreat']
