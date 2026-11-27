"""Bounded uniform-delay Hermite experiment. Pure planner; never executes.

Inputs are absolute joint targets (six radians + normalized g), physical measured
velocity (six radians/s + drive radians/s), and original absolute timestamps.
All target values and inter-target times are preserved. No fallback clipping.
"""
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import linprog
from vla.contracts import ContractError, validate_motion, split_actions


def physical(q, cfg):
    p = np.array(q, dtype=float, copy=True)
    g = cfg['gripper']
    p[..., 6] = g['closed_rad'] + p[..., 6]*(g['open_rad']-g['closed_rad'])
    return p


def extrema(spline):
    """Exact scalar cubic extrema per segment/joint, including both endpoints."""
    a, b, c, d = spline.c
    h = np.diff(spline.x)[:, None]
    def pos(t): return ((a*t+b)*t+c)*t+d
    def vel(t): return (3*a*t+2*b)*t+c
    candidates = [np.zeros_like(a), np.broadcast_to(h, a.shape)]
    disc = 4*b*b-12*a*c
    for sign in [-1, 1]:
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (-2*b+sign*np.sqrt(np.maximum(0, disc)))/(6*a)
        candidates.append(np.where((disc>=0)&(t>=0)&(t<=h), t, 0))
    with np.errstate(divide='ignore', invalid='ignore'):
        linear = -c/(2*b)
    candidates.append(np.where((abs(a)<1e-14)&(linear>=0)&(linear<=h), linear, 0))
    ps = np.stack([pos(t) for t in candidates])
    with np.errstate(divide='ignore', invalid='ignore'):
        turn = -b/(3*a)
    turn = np.where((turn>=0)&(turn<=h), turn, 0)
    vs = np.stack([abs(vel(t)) for t in [np.zeros_like(a), h, turn]])
    ac = np.stack([abs(2*b), abs(6*a*h+2*b)])
    return dict(lower=ps.min(axis=(0,1)), upper=ps.max(axis=(0,1)),
                velocity=vs.max(axis=(0,1)), acceleration=ac.max(axis=(0,1)))


def bounded_slopes(x, q, initial_velocity, lo, hi, vl, al):
    """Per-joint LP minimizes peak acceleration with fixed endpoint velocities.

    Cubic acceleration is affine, so endpoint constraints bound it everywhere.
    Bezier position/velocity control bounds conservatively bound the full curve.
    No position targets or times are optimization variables.
    """
    n = len(x); h = np.diff(x); result = []
    for j in range(q.shape[1]):
        rows = []; rhs = []; bounds = [(-vl[j],vl[j]) for _ in range(n)]
        for i, dt in enumerate(h):
            delta = q[i+1,j]-q[i,j]
            for coeff, const in [((-4/dt,-2/dt),6*delta/dt**2),((2/dt,4/dt),-6*delta/dt**2)]:
                for sign in [-1,1]:
                    row = np.zeros(n+1); row[i:i+2] = sign*np.array(coeff);row[-1]=-1
                    rows.append(row);rhs.append(-sign*const)
            # Middle Bernstein control of velocity: 3*delta/dt-v_i-v_{i+1}.
            for sign in [-1,1]:
                row=np.zeros(n+1);row[i:i+2]=-sign
                rows.append(row);rhs.append(vl[j]-sign*3*delta/dt)
            for k, low, high in [(i,3*(lo[j]-q[i,j])/dt,3*(hi[j]-q[i,j])/dt),
                                 (i+1,3*(q[i+1,j]-hi[j])/dt,3*(q[i+1,j]-lo[j])/dt)]:
                bounds[k]=(max(bounds[k][0],low),min(bounds[k][1],high))
        for k,value in [(0,initial_velocity[j]),(n-1,0.)]:
            if not bounds[k][0]-1e-9<=value<=bounds[k][1]+1e-9:return None,j
            bounds[k]=(value,value)
        if any(low>high for low,high in bounds):return None,j
        cost=np.zeros(n+1);cost[-1]=1
        fit=linprog(cost,A_ub=np.array(rows),b_ub=np.array(rhs),bounds=bounds+[(0,al[j])],method='highs')
        if not fit.success:return None,j
        result.append(fit.x[:n])
    return np.array(result).T,None


def connect(actions, times, current, start, velocity, cfg, mode):
    if mode not in ('C1','C2'): raise ValueError('Unknown connection mode')
    actions = np.asarray(actions, float); times = np.asarray(times, float)
    split_actions(actions, cfg)
    if len(times)<2 or np.any(np.diff(np.r_[start,times])<=0):
        raise ContractError('connection_time')
    p = physical(actions,cfg); initial = physical(current,cfg)
    g = cfg['gripper']; lo = np.r_[cfg['arm']['lower'], g['closed_rad']]
    hi = np.r_[cfg['arm']['upper'], g['open_rad']]
    vl = np.r_[[cfg['arm']['probe_velocity_rad_s']]*6,g['probe_velocity_rad_s']]
    al = np.r_[[cfg['arm']['probe_acceleration_rad_s2']]*6,g['probe_acceleration_rad_s2']]
    attempts = []
    for tick in range(1 if mode=='C1' else 21):
        delay = tick*.01; shifted = times+delay
        reason = None
        try: validate_motion(actions,shifted,current,start,cfg,current_velocity=velocity)
        except ContractError as exc: reason = str(exc)
        if reason:
            attempts.append(dict(delay_s=delay,sampled_reason=reason,continuous_faults=[]))
            continue
        x=np.r_[0.,shifted-start]; q=np.vstack([initial,p])
        slopes,failed_joint=bounded_slopes(x,q,velocity,lo,hi,vl,al)
        if slopes is None:
            attempts.append(dict(delay_s=delay,sampled_reason=None,continuous_faults=[dict(kind='cubic_constraints_infeasible',joint=failed_joint)]))
            continue
        spline = CubicHermiteSpline(x,q,slopes)
        ex = extrema(spline)
        faults = []
        for key,bound in [('lower',lo),('upper',hi),('velocity',vl),('acceleration',al)]:
            mask = ex[key]<bound-1e-9 if key=='lower' else ex[key]>bound+1e-9
            faults.extend(dict(kind=key,joint=int(j),value=float(ex[key][j]),limit=float(bound[j])) for j in np.flatnonzero(mask))
        attempts.append(dict(delay_s=delay,sampled_reason=reason,continuous_faults=faults))
        if reason is None and not faults:
            return dict(ok=True,delay_s=delay,times=shifted.tolist(),
                        velocities=slopes[1:].tolist(),initial_velocity=np.asarray(velocity).tolist(),
                        extrema={k:v.tolist() for k,v in ex.items()},attempts=attempts)
    return dict(ok=False,reason='connection_infeasible',attempts=attempts)


def revalidate(actions, times, current, start, velocity, slopes, cfg):
    """Fresh-state check after planning; keeps chosen targets and times fixed."""
    validate_motion(actions,times,current,start,cfg,current_velocity=velocity)
    g=cfg['gripper'];lo=np.r_[cfg['arm']['lower'],g['closed_rad']];hi=np.r_[cfg['arm']['upper'],g['open_rad']]
    spline=CubicHermiteSpline(np.r_[0.,np.asarray(times)-start],
        np.vstack([physical(current,cfg),physical(actions,cfg)]),np.vstack([velocity,slopes]))
    ex=extrema(spline)
    vl=np.r_[[cfg['arm']['probe_velocity_rad_s']]*6,g['probe_velocity_rad_s']]
    al=np.r_[[cfg['arm']['probe_acceleration_rad_s2']]*6,g['probe_acceleration_rad_s2']]
    if (np.any(ex['lower']<lo-1e-9) or np.any(ex['upper']>hi+1e-9)
        or np.any(ex['velocity']>vl+1e-9) or np.any(ex['acceleration']>al+1e-9)):
        raise ContractError('connection_fresh_state_infeasible')
    return spline,ex
