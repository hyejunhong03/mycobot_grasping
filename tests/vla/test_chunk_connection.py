import copy
from pathlib import Path
import numpy as np
import pytest
import yaml
from scipy.interpolate import CubicHermiteSpline
from vla.chunk_connection import connect, extrema, revalidate
from vla.contracts import ContractError


def config():
    cfg=yaml.safe_load((Path(__file__).resolve().parents[2]/'configs/vla/m0.yaml').read_text())
    for k in ['arm','gripper']:
        cfg[k]['probe_velocity_rad_s']=2 if k=='arm' else 1
        cfg[k]['probe_acceleration_rad_s2']=10
    return cfg


def test_exact_extrema_detect_between_knot_overshoot():
    s=CubicHermiteSpline([0,1],[[0.],[0.]],[[4.],[-4.]])
    e=extrema(s)
    assert e['upper'][0]==pytest.approx(1)
    assert e['acceleration'][0]==pytest.approx(8)


def test_delay_is_bounded_uniform_and_preserves_targets_and_velocity():
    cfg=config();q=np.zeros(7);q[6]=.5
    a=np.tile(q,(8,1));a[:,0]=np.linspace(.12,.26,8);before=a.copy()
    times=.12+np.arange(8)*.1;v=np.zeros(7)
    assert not connect(a,times,q,0,v,cfg,'C1')['ok']
    r=connect(a,times,q,0,v,cfg,'C2');assert r['ok']
    assert 0<r['delay_s']<=.2
    np.testing.assert_allclose(np.array(r['times'])-times,r['delay_s'])
    np.testing.assert_array_equal(a,before)
    s,e=revalidate(a,r['times'],q,0,v,r['velocities'],cfg)
    np.testing.assert_allclose(s(0,1),v,atol=1e-12)
    np.testing.assert_allclose(s(r['times'][-1],1),0,atol=1e-12)
    assert max(e['acceleration'])<=10+1e-9
    # Independent dense sampling also stays within the analytical envelope.
    dense=s(np.linspace(0,r['times'][-1],10001),2)
    assert np.max(abs(dense))<=10+1e-9


def test_fresh_state_is_revalidated_not_clamped():
    cfg=config();q=np.zeros(7);q[6]=.5;a=np.tile(q,(8,1));times=.12+np.arange(8)*.1
    r=connect(a,times,q,0,np.zeros(7),cfg,'C1');assert r['ok']
    bad=q.copy();bad[0]=.5
    with pytest.raises(ContractError):revalidate(a,times,bad,0,np.zeros(7),r['velocities'],cfg)


def test_infeasible_goal_not_silently_retimed_or_clipped():
    cfg=config();q=np.zeros(7);q[6]=.5;a=np.tile(q,(8,1));a[:,0]=2.
    r=connect(a,.12+np.arange(8)*.1,q,0,np.zeros(7),cfg,'C2')
    assert not r['ok'] and len(r['attempts'])==21
    assert r['attempts'][-1]['delay_s']==.2


def test_gripper_drive_units_and_unchanged_config():
    cfg=config();original=copy.deepcopy(cfg);q=np.zeros(7);q[6]=.5;a=np.tile(q,(8,1))
    r=connect(a,.12+np.arange(8)*.1,q,0,np.zeros(7),cfg,'C1')
    assert r['ok'];assert cfg==original
    assert r['extrema']['lower'][6]==pytest.approx(-.295)


def test_ros_goal_sends_position_velocity_cubic_without_acceleration():
    pytest.importorskip('rclpy')
    from vla.ros_executor import goal
    g=goal(['joint'],[[.1],[.2]],[1.1,1.2],1.,initial=[0.],velocities=[[.5],[0.]],initial_velocity=[.25])
    assert [list(p.velocities) for p in g.trajectory.points]==[[.25],[.5],[0.]]
    assert all(not p.accelerations for p in g.trajectory.points)
    old=goal(['joint'],[[.1]],[1.1],1.,initial=[0.])
    assert all(not p.velocities and not p.accelerations for p in old.trajectory.points)
