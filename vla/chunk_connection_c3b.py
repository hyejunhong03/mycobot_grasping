"""C3b timing and boundary reconstruction. Original ACT targets/times are fixed.

No expired internal knot is reused. A new first bridge is solved at the refreshed
state/time, with the first ACT target velocity and all later ACT knots unchanged.
"""
import copy
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import linprog
from vla.contracts import ContractError
from vla.chunk_connection_c3 import initial_check, physical, limits, verify

DEFAULTS = dict(planning_budget_sim_s=.040, rebuild_budget_sim_s=.020,
    validation_dispatch_budget_sim_s=.010, max_refreshes_total=160,
    max_refreshes_consecutive=8, max_boundary_rebuilds=1)


class RefreshObservation(ContractError):
    """Discard prediction, acquire a NEW RGB/state pair and infer again."""


class RetryBudget:
    def __init__(self, config):
        self.config=config;self.total=0;self.consecutive=0;self.reasons={}
    def refresh(self, reason):
        self.total+=1;self.consecutive+=1;self.reasons[reason]=self.reasons.get(reason,0)+1
        if self.total>self.config['max_refreshes_total'] or self.consecutive>self.config['max_refreshes_consecutive']:
            raise ContractError('c3b_refresh_budget_exhausted')
    def submitted(self):self.consecutive=0


def deadline_gate(stamp, now, max_age, required):
    remaining=stamp+max_age-now
    if not np.isfinite([stamp,now,max_age,required]).all() or now<stamp:
        raise ContractError('c3b_invalid_clock')
    if remaining<required-1e-9:raise RefreshObservation('c3b_deadline_gate')
    return remaining


def regenerate(plan, current, start, velocity, cfg):
    """Optimize only free bridge knots. Do not shift ACT times a second time."""
    side=initial_check(current,velocity,cfg)
    indices=np.asarray(plan['act_indices']);actions=np.asarray(plan['actions'])[indices]
    act_times=np.asarray(plan['act_times']);act_v=np.asarray(plan['velocities'])[indices]
    remaining=act_times[0]-start
    if remaining<=0:raise RefreshObservation('c3b_first_act_target_expired')
    x=np.round(np.linspace(0.,remaining,max(2,int(np.ceil(remaining/.02))+1))*1e9)/1e9
    n=len(x);q0=physical(current,cfg);target=physical(actions[0],cfg)
    lo,hi,vl,al=limits(cfg);qs=[];vs=[]
    for j in range(7):
        bounds=[(lo[j],hi[j])]*n+[(-vl[j],vl[j])]*n+[(0,al[j])]
        bounds[0]=(q0[j],q0[j]);bounds[n-1]=(target[j],target[j])
        bounds[n]=(velocity[j],velocity[j]);bounds[2*n-1]=(act_v[0,j],act_v[0,j])
        rows=[];rhs=[]
        def put(coeff,b):
            row=np.zeros(2*n+1)
            for k,v in coeff.items():row[k]=v
            rows.append(row);rhs.append(b)
        for i,h in enumerate(np.diff(x)):
            for c in [{i:-6/h**2,i+1:6/h**2,n+i:-4/h,n+i+1:-2/h},
                      {i:6/h**2,i+1:-6/h**2,n+i:2/h,n+i+1:4/h}]:
                for sign in [-1,1]:put({**{k:sign*v for k,v in c.items()},2*n:-1},0.)
            middle={i:-3/h,i+1:3/h,n+i:-1,n+i+1:-1}
            for sign in [-1,1]:put({k:sign*v for k,v in middle.items()},vl[j])
            lower,upper=lo[j],hi[j]
            if i==0 and j==6 and side:
                lower=min(lower,q0[j]);upper=max(upper,q0[j])
                put({n:side},0.);put({n+1:side},0.);put({k:side*v for k,v in middle.items()},0.)
            for c in [{i:1,n+i:h/3},{i+1:1,n+i+1:-h/3}]:
                put(c,upper);put({k:-v for k,v in c.items()},-lower)
        cost=np.zeros(2*n+1);cost[-1]=1
        fit=linprog(cost,A_ub=rows,b_ub=rhs,bounds=bounds,method='highs')
        if not fit.success:raise RefreshObservation('c3b_rebuild_infeasible')
        qs.append(fit.x[:n]);vs.append(fit.x[n:2*n])
    q=np.asarray(qs).T;v=np.asarray(vs).T;q[0]=q0;q[-1]=target;v[0]=velocity;v[-1]=act_v[0]
    bridge=q[1:].copy();g=cfg['gripper'];bridge[:,6]=(bridge[:,6]-g['closed_rad'])/(g['open_rad']-g['closed_rad']);bridge[-1]=actions[0]
    out=copy.deepcopy(plan)
    out.update(actions=np.vstack([bridge,actions[1:]]).tolist(),velocities=np.vstack([v[1:],act_v[1:]]).tolist(),
        times=np.r_[start+x[1:],act_times[1:]].tolist(),act_indices=np.arange(n-2,n-2+len(actions)).tolist(),
        rebuild_start_sim=float(start),rebuild_current_qg=np.asarray(current).tolist(),rebuild_velocity=np.asarray(velocity).tolist(),
        recovery=dict(side=side,rule='monotone_inward_to_first_internal_knot',measured_g=float(current[6]),
                      entry_deadline_sim=float(start+x[1]) if side else None))
    verify(out['actions'],out['times'],current,start,velocity,out['velocities'],cfg)
    np.testing.assert_array_equal(np.array(out['actions'])[out['act_indices']],actions)
    np.testing.assert_allclose(np.array(out['times'])[out['act_indices']],act_times,rtol=0,atol=1e-9)
    return out


def regenerate_fast(plan,current,start,velocity,cfg,audit=None):
    """Regenerate bridge by affine time mapping plus cubic boundary correction.

    ACT knots/times/velocities are unchanged. All internal positions, velocities
    and times are recomputed, not simply shifted or removed. This is only a
    candidate family; complete sampled/continuous checks decide acceptance.
    """
    side=initial_check(current,velocity,cfg)
    anchor=plan['plan_anchor'];indices=np.asarray(plan['act_indices']);first=int(indices[0])
    act_t=np.asarray(plan['act_times']);remaining=act_t[0]-start
    if remaining<=0:raise RefreshObservation('c3b_first_act_target_expired')
    old_x=np.r_[0.,np.asarray(plan['times'][:first+1])-anchor['sim_s']]
    old_q=np.vstack([physical(anchor['qg'],cfg),physical(np.array(plan['actions'])[:first+1],cfg)])
    old_v=np.vstack([anchor['velocity'],np.array(plan['velocities'])[:first+1]])
    if np.any(np.diff(old_x)<=0):raise ContractError('c3b_invalid_plan_anchor')
    seed=CubicHermiteSpline(old_x,old_q,old_v);scale=old_x[-1]/remaining
    x=np.round(old_x/scale*1e9)/1e9
    if np.any(np.diff(x)<=0):raise RefreshObservation('c3b_internal_grid_collapsed')
    # Derivatives account for time scaling; correction satisfies BOTH boundaries.
    correction=CubicHermiteSpline([0.,remaining],np.vstack([physical(current,cfg)-old_q[0],np.zeros(7)]),
        np.vstack([np.asarray(velocity)-scale*old_v[0],(1-scale)*old_v[-1]]))
    q=seed(x*scale)+correction(x);v=scale*seed(x*scale,1)+correction(x,1)
    q[0]=physical(current,cfg);q[-1]=old_q[-1];v[0]=velocity;v[-1]=old_v[-1]
    commands=q[1:].copy();g=cfg['gripper'];commands[:,6]=(commands[:,6]-g['closed_rad'])/(g['open_rad']-g['closed_rad'])
    commands[-1]=plan['actions'][first]
    out=copy.deepcopy(plan)
    out.update(actions=np.vstack([commands,np.array(plan['actions'])[first+1:]]).tolist(),
        velocities=np.vstack([v[1:],np.array(plan['velocities'])[first+1:]]).tolist(),
        times=np.r_[start+x[1:],np.asarray(plan['times'])[first+1:]].tolist(),
        plan_anchor=dict(sim_s=float(start),qg=np.asarray(current).tolist(),velocity=np.asarray(velocity).tolist()),
        rebuild_kind='time_mapping_with_cubic_boundary_correction',
        recovery=dict(side=side,rule='monotone_inward_to_first_internal_knot',measured_g=float(current[6]),entry_deadline_sim=float(start+x[1]) if side else None))
    if audit is not None:audit['candidate']=out
    try:
        _,checked=verify(out['actions'],out['times'],current,start,velocity,out['velocities'],cfg)
        out['validated_extrema']={k:v.tolist() for k,v in checked.items()}
    except ContractError as exc:
        if str(exc) in ['measured_state_range','c3_recovery_outward_velocity','c3_arm_anchor_outside']:raise
        raise RefreshObservation('c3b_fast_rebuild_'+str(exc)) from exc
    np.testing.assert_array_equal(np.array(out['actions'])[indices],np.array(plan['actions'])[indices])
    np.testing.assert_allclose(np.array(out['times'])[indices],act_t,rtol=0,atol=1e-9)
    return out


def batch_forward_positions(q, chain):
    """Same URDF chain as forward(), vectorized to reduce final-check latency."""
    q=np.asarray(q);mat=np.broadcast_to(np.eye(4),(len(q),4,4)).copy();j=0
    for fixed,rotates in chain:
        mat=mat@fixed
        if rotates:
            rot=np.broadcast_to(np.eye(4),(len(q),4,4)).copy();c=np.cos(q[:,j]);s=np.sin(q[:,j])
            rot[:,0,0]=c;rot[:,0,1]=-s;rot[:,1,0]=s;rot[:,1,1]=c
            mat=mat@rot;j+=1
    return mat[:,:3,3]
