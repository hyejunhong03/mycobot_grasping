import copy
from pathlib import Path
import numpy as np
import pytest
import yaml
from vla.chunk_connection_c3 import connect_c3,verify
from vla.chunk_connection_c3b import DEFAULTS,RetryBudget,RefreshObservation,deadline_gate,regenerate,regenerate_fast,batch_forward_positions
from vla.contracts import ContractError


def setup():
    cfg=yaml.safe_load((Path(__file__).resolve().parents[2]/'configs/vla/m0.yaml').read_text())
    for k in ['arm','gripper']:
        cfg[k]['probe_velocity_rad_s']=2 if k=='arm' else 1;cfg[k]['probe_acceleration_rad_s2']=10
    cfg['measurement_tolerance']=.005
    q=np.zeros(7);q[6]=.5;v=np.zeros(7);a=np.tile(q,(8,1));a[:,0]=np.linspace(.005,.04,8)
    t=.2+np.arange(8)*.1
    return cfg,q,v,a,t


def test_deadline_gate_includes_rebuild_verification_dispatch():
    needed=sum(DEFAULTS[k] for k in ['planning_budget_sim_s','rebuild_budget_sim_s','validation_dispatch_budget_sim_s'])
    with pytest.raises(RefreshObservation):deadline_gate(0,.079,.1,needed)
    assert deadline_gate(0,.017,.1,needed)==pytest.approx(.083)
    with pytest.raises(RefreshObservation):deadline_gate(0,.101,.1,0.)


def test_rebuild_after_old_internal_knots_expired_preserves_act():
    cfg,q,v,a,t=setup();p=connect_c3(a,t,q,0,v,cfg);assert p['ok']
    fresh=.045;assert p['times'][0]<fresh
    q2=q.copy();q2[0]+=.0001;v2=v.copy();v2[0]=.002
    r=regenerate(p,q2,fresh,v2,cfg)
    assert r['times'][0]>fresh
    np.testing.assert_array_equal(np.array(r['actions'])[r['act_indices']],a)
    np.testing.assert_allclose(np.array(r['times'])[r['act_indices']],p['act_times'],atol=1e-9,rtol=0)
    curve,_=verify(r['actions'],r['times'],q2,fresh,v2,r['velocities'],cfg)
    np.testing.assert_allclose(curve(0,1),v2,atol=1e-10)
    assert r['delay_s']==p['delay_s']


def test_act_expiry_requires_new_observation_not_rebase():
    cfg,q,v,a,t=setup();p=connect_c3(a,t,q,0,v,cfg);before=copy.deepcopy(p)
    with pytest.raises(RefreshObservation):regenerate(p,q,p['act_times'][0],v,cfg)
    assert p==before


def test_fast_rebuild_regenerates_all_internal_knots_and_keeps_act_times():
    cfg,q,v,a,t=setup();p=connect_c3(a,t,q,0,v,cfg)
    p['plan_anchor']=dict(sim_s=0.,qg=q.tolist(),velocity=v.tolist());old=copy.deepcopy(p)
    fresh=.03;q2=q.copy();q2[0]+=.00001
    r=regenerate_fast(p,q2,fresh,v,cfg)
    assert p==old and r['times'][0]>fresh and r['delay_s']==p['delay_s']
    np.testing.assert_array_equal(np.array(r['actions'])[r['act_indices']],a)
    np.testing.assert_allclose(np.array(r['times'])[r['act_indices']],p['act_times'],atol=1e-9,rtol=0)
    assert not np.allclose(np.array(r['actions'])[:r['act_indices'][0]],np.array(p['actions'])[:p['act_indices'][0]])
    curve,_=verify(r['actions'],r['times'],q2,fresh,v,r['velocities'],cfg)
    np.testing.assert_allclose(curve(0,1),v,atol=1e-12)
    with pytest.raises(RefreshObservation):regenerate_fast(p,q,t[0],v,cfg)


def test_outward_gripper_rule_unchanged_after_refresh():
    cfg,q,v,a,t=setup();p=connect_c3(a,t,q,0,v,cfg);q[6]=1.0001;v[6]=.06
    with pytest.raises(ContractError,match='c3_recovery_outward_velocity'):regenerate(p,q,.04,v,cfg)


def test_retry_budget_bounded_even_across_submissions():
    b=RetryBudget(dict(max_refreshes_total=3,max_refreshes_consecutive=2))
    b.refresh('expired');b.refresh('expired');b.submitted();b.refresh('expired')
    with pytest.raises(ContractError,match='budget_exhausted'):b.refresh('expired')
    b=RetryBudget(dict(max_refreshes_total=10,max_refreshes_consecutive=2))
    b.refresh('late');b.refresh('late')
    with pytest.raises(ContractError):b.refresh('late')


def test_batch_fk_matches_original_chain():
    kin=pytest.importorskip('mycobot_280_gazebo.kinematics')
    q=np.random.default_rng(12).uniform(-1,1,(100,6))
    np.testing.assert_allclose(batch_forward_positions(q,kin.CHAIN),[kin.forward(x)[:3,3] for x in q],atol=1e-12)


@pytest.mark.parametrize('variant',['C3b','C3bR1'])
def test_online_prepare_uses_deadline_and_fresh_bridge(monkeypatch,variant):
    import sys,time
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments/vla'))
    pytest.importorskip('mycobot_280_gazebo.kinematics')
    import c3b_runtime
    cfg,q,v,a,t=setup()
    class Node:
        def __init__(self):self.sim=.015;self.cfg=cfg;self.control_rows=[[self.sim]]
        def spin_control_once(self,*args):self.control_rows=[[self.sim]]
        def check(self,stream):pass
        def current(self):return q.copy()
        def velocity(self):return v.copy()
        def wait_checked(self,predicate,*args):
            while not predicate():time.sleep(.0001)
            self.sim+=.006;self.control_rows=[[self.sim]]
    cfg_run=dict(execution=dict(connection=variant,c3b=dict(DEFAULTS),max_feedback_age_sim_s=.02),
        rollout=dict(workspace_min_m=[-1,-1,-1],workspace_max_m=[1,1,1]))
    node=Node();record={}
    selected,times,_,_,start,plan=c3b_runtime.prepare(node,a,t,0.,70.,None,record,cfg_run)
    assert times[0]>start and node.sim<.1
    if variant=='C3bR1':assert plan['plan_anchor']['sim_s']==start
    assert [s['stage'] for s in record['c3b_stages']]==['before_plan','after_plan','after_rebuild']
    np.testing.assert_array_equal(selected[plan['act_indices']],a)
    node=Node();node.sim=.079
    monkeypatch.setattr(c3b_runtime,'connect_c3',lambda *args:pytest.fail('Expired observation must not enter planner'))
    with pytest.raises(RefreshObservation):c3b_runtime.prepare(node,a,t,0.,70.,None,{},cfg_run)


def test_audit_detects_continuous_violation_even_if_sampled_check_passes():
    from vla.connection_audit import inspect
    cfg,q,v,a,t=setup();a=np.tile(q,(2,1));v[0]=1.
    slopes=np.zeros((2,7));slopes[0,0]=-1.
    plan=dict(ok=True,actions=a.tolist(),times=[.1,.2],velocities=slopes.tolist(),act_indices=[0,1])
    d=inspect(plan,q,0.,v,cfg)
    assert d['sampled']['first_reason'] is None
    assert any(e['joint_index']==0 and e['segment']==0 and e['kind']=='acceleration' and e['value']>10 for e in d['continuous'])
