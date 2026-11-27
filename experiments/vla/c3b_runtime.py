"""Online C3b preparation; every retry discards the previous ACT prediction."""
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from vla.contracts import ContractError
from vla.chunk_connection_c3 import connect_c3,verify
from vla.chunk_connection_c3b import deadline_gate,regenerate,regenerate_fast,RefreshObservation,batch_forward_positions
from vla.chunk_connection_c3 import physical
from scipy.interpolate import CubicHermiteSpline
from mycobot_280_gazebo.kinematics import CHAIN


def prepare(node,selected,times,stamp,deadline,stream,record,cfg):
    runtime=cfg['execution'];policy=runtime['c3b'];maximum=node.cfg['timing']['max_image_age_s']
    refine=runtime.get('connection')=='C3bR1'
    stages=[];record['c3b_stages']=stages
    def snapshot(label):
        node.spin_control_once(0.);node.check(stream)
        now=node.sim;q=node.current();v=node.velocity();state_stamp=node.control_rows[-1][0]
        stages.append(dict(stage=label,sim_s=now,wall_s=time.monotonic(),observation_age_s=now-stamp,
            state_stamp=state_stamp,qg=q.tolist(),velocity=v.tolist()))
        if not 0<=now-state_stamp<=runtime['max_feedback_age_sim_s']:raise RefreshObservation('c3b_stale_feedback')
        if now>=deadline:raise ContractError('connection_episode_deadline')
        return now,q,v
    def work(fn,*args):
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(fn,*args)
            node.wait_checked(future.done,2.,stream,'c3b_planning_timeout')
            return future.result()
    now,q,v=snapshot('before_plan')
    required=sum(policy[k] for k in ['planning_budget_sim_s','rebuild_budget_sim_s','validation_dispatch_budget_sim_s'])
    record['c3b_deadline_required_s']=required
    deadline_gate(stamp,now,maximum,required)
    record['original_absolute_times']=np.asarray(times).tolist();record['original_selected_actions']=np.asarray(selected).tolist()
    started=time.monotonic();plan=work(connect_c3,selected,times,q,now,v,node.cfg)
    record['connection_planning_wall_s']=time.monotonic()-started;record['connection']=plan
    if not plan['ok']:raise ContractError(plan['reason'])
    plan['plan_anchor']=dict(sim_s=now,qg=q.tolist(),velocity=v.tolist())
    # Rebuild only internal bridge, preserving the chosen ACT times and velocities.
    now,q,v=snapshot('after_plan')
    deadline_gate(stamp,now,maximum,policy['rebuild_budget_sim_s']+policy['validation_dispatch_budget_sim_s'])
    # Boundary correction is algebraic; avoid another LP solve/thread hand-off.
    started=time.monotonic()
    if refine:
        plan=work(regenerate,plan,q,now,v,node.cfg)
        plan['plan_anchor']=dict(sim_s=now,qg=q.tolist(),velocity=v.tolist())
    else:plan=regenerate_fast(plan,q,now,v,node.cfg)
    record['c3b_rebuild_wall_s']=time.monotonic()-started;record['connection']=plan
    now,q,v=snapshot('after_rebuild')
    deadline_gate(stamp,now,maximum,policy['validation_dispatch_budget_sim_s'])
    if not refine and plan['times'][0]<=now:raise RefreshObservation('c3b_internal_knot_expired')
    if np.any(np.array(plan['act_times'])-times>.2+1e-9):raise ContractError('connection_target_expired')
    if plan['times'][-1]>deadline:raise ContractError('connection_episode_deadline')
    # Fresh measured anchor, no blind time shift or removal of past points.
    try:
        if refine:
            # Last measured anchor gets a NEW bridge, not just a new start stamp.
            plan=regenerate_fast(plan,q,now,v,node.cfg)
            record['connection']=plan
            curve=CubicHermiteSpline(np.r_[0.,np.asarray(plan['times'])-now],
                np.vstack([physical(q,node.cfg),physical(plan['actions'],node.cfg)]),np.vstack([v,plan['velocities']]))
            ex={k:np.asarray(z) for k,z in plan['validated_extrema'].items()}
        else:curve,ex=verify(plan['actions'],plan['times'],q,now,v,plan['velocities'],node.cfg)
    except ContractError as exc:
        if str(exc) in ['measured_state_range','c3_recovery_outward_velocity','c3_arm_anchor_outside']:raise
        raise RefreshObservation('c3b_fresh_validation_'+str(exc)) from exc
    samples=curve(np.linspace(0.,plan['times'][-1]-now,max(2,int(np.ceil((plan['times'][-1]-now)/.01))+1)))
    xyz=batch_forward_positions(samples[:,:6],CHAIN)
    if (xyz<cfg['rollout']['workspace_min_m']).any() or (xyz>cfg['rollout']['workspace_max_m']).any():raise ContractError('connection_workspace_limit')
    plan['fresh_extrema']={k:z.tolist() for k,z in ex.items()}
    record.update(header_start_sim=now,current_qg=q.tolist(),current_velocity=v.tolist(),state_stamp=node.control_rows[-1][0],
        absolute_times=plan['times'],executed_actions=plan['actions'],c3b_ready_wall_s=time.monotonic())
    return np.asarray(plan['actions']),np.asarray(plan['times']),q,v,now,plan
