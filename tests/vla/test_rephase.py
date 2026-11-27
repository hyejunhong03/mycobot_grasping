import numpy as np
import pytest
from vla.data.alignment import make_steps


def test_receipt_time_anchor_keeps_settled_frame_and_original_future_times():
    t=np.arange(0,2.001,.01);base=np.zeros((len(t),15));base[:,0]=t;base[:,1]=t
    joints=base[:,:10].copy();joints[:,3]=np.maximum(0,t-1.);joints[:,9]=1.
    arm=base.copy();arm[:,3]=np.maximum(0,t-1.)
    grip=base.copy();grip[:,3]=.15
    frames=[dict(stamp=.98,received_sim=1.01),dict(stamp=1.05,received_sim=1.06)]
    cfg={'gripper':{'closed_rad':-.74,'open_rad':.15}}
    align=dict(dt_s=.1,horizon=16,max_image_age_s=.1,max_joint_gap_s=.02,max_reference_gap_s=.06)
    data,_=make_steps(dict(joints=joints,arm=arm,gripper=grip),frames,1.01,1.3,cfg,align,first_observation=.98,first_decision=1.01)
    assert data['frame_index'][0]==0
    assert data['t_obs'][0]==.98 and data['t_decision'][0]==1.01
    assert data['qg_actual'][0,0]==0
    assert np.isclose(data['action_time'][0,0],1.08)
    assert np.isclose(data['action'][0,0,0],.08)
    assert not data['action_mask'][0,-1]
    with pytest.raises(ValueError):
        make_steps(dict(joints=joints,arm=arm,gripper=grip),frames,1.01,1.3,cfg,align,first_observation=.98,first_decision=.97)
