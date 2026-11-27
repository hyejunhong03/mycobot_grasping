"""C3: free intermediate positions before first ACT target, fixed ACT knots.

Recovery exception applies ONLY to the measured initial anchor: if the gripper
is outside command range but within measurement tolerance, velocity must already
point inward (or be zero). First segment must be monotone inward, and its endpoint
and every subsequent command/segment must satisfy strict command bounds.
Outside-and-outward states are rejected, never clipped or allowed to worsen.
"""
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import linprog
from vla.contracts import ContractError, split_actions, validate_motion
from vla.runtime import measured_state_reason
from vla.chunk_connection import physical, extrema


def limits(cfg):
    g=cfg['gripper']
    return (np.r_[cfg['arm']['lower'],g['closed_rad']],np.r_[cfg['arm']['upper'],g['open_rad']],
        np.r_[[cfg['arm']['probe_velocity_rad_s']]*6,g['probe_velocity_rad_s']],
        np.r_[[cfg['arm']['probe_acceleration_rad_s2']]*6,g['probe_acceleration_rad_s2']])


def initial_check(current, velocity, cfg):
    reason=measured_state_reason(current,cfg)
    if reason:raise ContractError(reason)
    velocity=np.asarray(velocity)
    if velocity.shape!=(7,) or not np.isfinite(velocity).all():raise ContractError('velocity_state')
    lo,hi,vl,_=limits(cfg);q=physical(current,cfg)
    if np.any(q[:6]<lo[:6]) or np.any(q[:6]>hi[:6]):raise ContractError('c3_arm_anchor_outside')
    if np.any(abs(velocity)>vl+1e-9):raise ContractError('c3_initial_speed')
    side=1 if q[6]>hi[6] else -1 if q[6]<lo[6] else 0
    if side and side*velocity[6]>1e-12:raise ContractError('c3_recovery_outward_velocity')
    return side


def solve(x, initial, targets, target_indices, velocity, cfg, side):
    n=len(x);lo,hi,vl,al=limits(cfg);positions=[];speeds=[]
    for j in range(7):
        bounds=[(lo[j],hi[j]) for _ in range(n)]+[(-vl[j],vl[j]) for _ in range(n)]+[(0,al[j])]
        bounds[0]=(initial[j],initial[j]);bounds[n]=(velocity[j],velocity[j]);bounds[2*n-1]=(0.,0.)
        for k,q in zip(target_indices,targets[:,j]):bounds[k]=(q,q)
        rows=[];rhs=[]
        def constraint(coeff,bound):
            row=np.zeros(2*n+1)
            for k,v in coeff.items():row[k]=v
            rows.append(row);rhs.append(bound)
        for i,h in enumerate(np.diff(x)):
            for coeff in [{i:-6/h**2,i+1:6/h**2,n+i:-4/h,n+i+1:-2/h},
                          {i:6/h**2,i+1:-6/h**2,n+i:2/h,n+i+1:4/h}]:
                for sign in [-1,1]:constraint({**{k:sign*v for k,v in coeff.items()},2*n:-1},0.)
            middle={i:-3/h,i+1:3/h,n+i:-1,n+i+1:-1}
            for sign in [-1,1]:constraint({k:sign*v for k,v in middle.items()},vl[j])
            lower=lo[j];upper=hi[j]
            if i==0 and j==6 and side:
                lower=min(lower,initial[j]);upper=max(upper,initial[j])
                # All three derivative Bezier controls point inward throughout.
                constraint({n:side},0.);constraint({n+1:side},0.)
                constraint({k:side*v for k,v in middle.items()},0.)
            for coeff in [{i:1,n+i:h/3},{i+1:1,n+i+1:-h/3}]:
                constraint(coeff,upper);constraint({k:-v for k,v in coeff.items()},-lower)
        cost=np.zeros(2*n+1);cost[-1]=1
        fit=linprog(cost,A_ub=rows,b_ub=rhs,bounds=bounds,method='highs')
        if not fit.success:return None,dict(kind='c3_cubic_infeasible',joint=j)
        positions.append(fit.x[:n]);speeds.append(fit.x[n:2*n])
    return (np.array(positions).T,np.array(speeds).T),None


def verify(actions,times,current,start,velocity,slopes,cfg):
    side=initial_check(current,velocity,cfg)
    validate_motion(actions,times,current,start,cfg,current_velocity=velocity)
    x=np.r_[0.,np.asarray(times)-start]
    if np.any(np.diff(x)<=0):raise ContractError('c3_expired_knots')
    q=np.vstack([physical(current,cfg),physical(actions,cfg)]);v=np.vstack([velocity,slopes])
    curve=CubicHermiteSpline(x,q,v);lo,hi,vl,al=limits(cfg)
    for i in range(len(x)-1):
        part=CubicHermiteSpline([0.,x[i+1]-x[i]],q[i:i+2],v[i:i+2]);e=extrema(part)
        lower=lo.copy();upper=hi.copy()
        if i==0 and side:
            lower[6]=min(lower[6],q[0,6]);upper[6]=max(upper[6],q[0,6])
            # Exact velocity sign extrema, including interior stationary point.
            a,b,c,_=part.c[:,0,6];h=x[1];ts=[0.,h]
            if abs(a)>1e-14 and 0 < -b/(3*a) < h:ts.append(-b/(3*a))
            if max(side*float(part(t,1)[6]) for t in ts)>1e-9:raise ContractError('c3_recovery_not_monotone')
        if (np.any(e['lower']<lower-1e-9) or np.any(e['upper']>upper+1e-9) or
            np.any(e['velocity']>vl+1e-9) or np.any(e['acceleration']>al+1e-8)):
            raise ContractError('c3_continuous_limits')
    return curve,extrema(curve)


def connect_c3(actions,times,current,start,velocity,cfg):
    actions=np.asarray(actions,float);times=np.asarray(times,float)
    split_actions(actions,cfg)
    attempts=[]
    try:side=initial_check(current,velocity,cfg)
    except ContractError as exc:return dict(ok=False,reason=str(exc),attempts=attempts)
    if len(times)<2 or not np.isfinite(times).all() or np.any(np.diff(np.r_[start,times])<=0):raise ContractError('connection_time')
    original=physical(actions,cfg);initial=physical(current,cfg)
    for tick in range(21):
        delay=tick*.01;shifted=times+delay;first=shifted[0]-start
        # <=20 ms free segments before first ACT knot. Later ACT knots untouched.
        bridge=np.linspace(0.,first,max(2,int(np.ceil(first/.02))+1))
        # Match ROS Duration nanoseconds before optimization/verification.
        x=np.round(np.r_[bridge,shifted[1:]-start]*1e9)/1e9
        indices=np.arange(len(bridge)-1,len(x))
        fit,fault=solve(x,initial,original,indices,velocity,cfg,side)
        if fit is None:
            attempts.append(dict(delay_s=delay,fault=fault));continue
        q,v=fit
        # Restore immutable knots exactly (LP floating point error is not a label edit).
        q[indices]=original;q[0]=initial;v[0]=velocity;v[-1]=0.
        commands=q[1:].copy();g=cfg['gripper'];commands[:,6]=(commands[:,6]-g['closed_rad'])/(g['open_rad']-g['closed_rad'])
        commands[indices-1]=actions
        try:curve,e=verify(commands,x[1:]+start,current,start,velocity,v[1:],cfg)
        except ContractError as exc:
            attempts.append(dict(delay_s=delay,fault=dict(kind=str(exc))));continue
        attempts.append(dict(delay_s=delay,fault=None))
        return dict(ok=True,delay_s=delay,times=(x[1:]+start).tolist(),actions=commands.tolist(),
            velocities=v[1:].tolist(),act_indices=(indices-1).tolist(),act_times=shifted.tolist(),
            original_times=times.tolist(),recovery=dict(side=side,rule='monotone_inward_to_first_internal_knot',
                measured_g=float(current[6]),entry_deadline_sim=float(start+x[1]) if side else None),
            extrema={k:z.tolist() for k,z in e.items()},attempts=attempts)
    return dict(ok=False,reason='c3_connection_infeasible',attempts=attempts)
