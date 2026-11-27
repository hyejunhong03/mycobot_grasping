from pathlib import Path
import copy
import numpy as np
import pytest
import yaml
from vla.chunk_connection import connect
from vla.chunk_connection_c3 import connect_c3, verify, physical


def fixture():
    cfg=yaml.safe_load((Path(__file__).resolve().parents[2]/'configs/vla/m0.yaml').read_text())
    for k in ['arm','gripper']:
        cfg[k]['probe_velocity_rad_s']=2 if k=='arm' else 1
        cfg[k]['probe_acceleration_rad_s2']=10
    cfg['measurement_tolerance']=.005
    q=np.zeros(7);q[6]=.9993;v=np.zeros(7);v[6]=.038
    a=np.tile(q,(8,1));a[:,6]=.9997
    return cfg,q,v,a,.12+np.arange(8)*.1


def test_braking_nodes_preserve_act_knots_and_bounds():
    cfg,q,v,a,t=fixture();before=copy.deepcopy(cfg)
    assert not connect(a,t,q,0,v,cfg,'C2')['ok']
    r=connect_c3(a,t,q,0,v,cfg);assert r['ok']
    np.testing.assert_array_equal(np.array(r['actions'])[r['act_indices']],a)
    np.testing.assert_allclose(np.array(r['times'])[r['act_indices']],t+r['delay_s'])
    assert r['delay_s']<=.2 and len(r['times'])>len(t) and cfg==before
    curve,e=verify(r['actions'],r['times'],q,0,v,r['velocities'],cfg)
    dense=np.linspace(0,r['times'][-1],10001)
    assert np.max(curve(dense)[:,6])<=.15+1e-9
    assert np.max(abs(curve(dense,2)))<=10+1e-8
    np.testing.assert_allclose(curve(0,1),v,atol=1e-10)


def test_outside_inward_recovery_is_explicit_and_monotone():
    cfg,q,v,a,t=fixture();q[6]=1.0001;v[6]=-.02
    r=connect_c3(a,t,q,0,v,cfg);assert r['ok'] and r['recovery']['side']==1
    curve,_=verify(r['actions'],r['times'],q,0,v,r['velocities'],cfg)
    first=r['times'][0];dense=np.linspace(0,first,101)
    assert max(curve(dense,1)[:,6])<=1e-9
    assert curve(0)[6]==pytest.approx(physical(q,cfg)[6])
    assert curve(first)[6]<=.15+1e-9
    assert np.max(np.array(r['actions'])[:,6])<=1


def test_outside_outward_and_measurement_overflow_are_rejected():
    cfg,q,v,a,t=fixture();q[6]=1.0001
    assert connect_c3(a,t,q,0,v,cfg)['reason']=='c3_recovery_outward_velocity'
    q[6]=1.006;v[6]=-.02
    assert connect_c3(a,t,q,0,v,cfg)['reason']=='measured_state_range'


def test_lower_boundary_recovery_and_no_arm_exception():
    cfg,q,v,a,t=fixture();q[6]=-.0001;v[6]=.02;a[:,6]=.0003
    r=connect_c3(a,t,q,0,v,cfg);assert r['ok'] and r['recovery']['side']==-1
    q[0]=cfg['arm']['upper'][0]+.0001
    assert connect_c3(a,t,q,0,v,cfg)['reason']=='c3_arm_anchor_outside'


def test_ros_serialized_knots_match_verified_curve():
    pytest.importorskip('rclpy')
    from vla.ros_executor import goal
    cfg,q,v,a,t=fixture();r=connect_c3(a,t,q,0,v,cfg);assert r['ok']
    curve,_=verify(r['actions'],r['times'],q,0,v,r['velocities'],cfg)
    p=physical(r['actions'],cfg);initial=physical(q,cfg)
    msg=goal(['drive'],p[:,6,None],r['times'],0,initial=initial[6:],
        velocities=np.array(r['velocities'])[:,6,None],initial_velocity=v[6:])
    points=msg.trajectory.points
    for k in range(len(points)-1):
        left,right=points[k:k+2]
        ts=lambda pt:pt.time_from_start.sec+pt.time_from_start.nanosec*1e-9
        start,end=ts(left),ts(right);h=end-start
        for u in [.2,.5,.8]:
            # Independent Hermite basis, same position+velocity cubic as JTC.
            value=(2*u**3-3*u*u+1)*left.positions[0]+(u**3-2*u*u+u)*h*left.velocities[0]+(-2*u**3+3*u*u)*right.positions[0]+(u**3-u*u)*h*right.velocities[0]
            assert value==pytest.approx(curve(start+u*h)[6],abs=1e-8)
