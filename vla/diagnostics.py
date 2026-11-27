"""Read-only diagnostic counterparts to the M2 execution checks.

The production validator remains authoritative; this module enumerates ALL failures
instead of stopping at the first. It never clips, corrects, or executes commands.
"""
import numpy as np
from vla.contracts import validate_motion,ContractError


def motion_details(actions,times,current,start,velocity,config):
    actions=np.asarray(actions,dtype=float);times=np.asarray(times,dtype=float)
    current=np.asarray(current,dtype=float);velocity=np.asarray(velocity,dtype=float)
    try:
        validate_motion(actions,times,current,start,config,current_velocity=velocity)
        first=None
    except ContractError as exc:first=str(exc)
    names=config['arm']['joints']+[config['gripper']['joints'][0]];events=[]
    lo=np.r_[config['arm']['lower'],0.];hi=np.r_[config['arm']['upper'],1.]
    tol=config.get('measurement_tolerance',1e-4)
    def append(kind,row,j,value,limit,when,location):
        events.append(dict(kind=kind,point=int(row),joint_index=int(j),joint_name=names[j],
                           value=float(value),limit=float(limit),excess=float(abs(value)-abs(limit)) if kind in ('velocity','acceleration') else float(abs(value-limit)),
                           time=float(when),location=location))
    for j in np.flatnonzero((current<lo-tol)|(current>hi+tol)):
        bound=lo[j]-tol if current[j]<lo[j]-tol else hi[j]+tol
        append('measured_range',-1,j,current[j],bound,start,'measured_state')
    for i,j in np.argwhere((actions<lo)|(actions>hi)):
        append('command_range',i,j,actions[i,j],lo[j] if actions[i,j]<lo[j] else hi[j],times[i],'target')
    dt=np.diff(np.r_[start,times])
    if np.any(dt<=0) or not np.isfinite(actions).all():
        return dict(first_reason=first,events=events,rate_computation_valid=False)
    grip=config['gripper'];physical=actions.copy();initial=current.copy()
    physical[:,6]=grip['closed_rad']+(grip['open_rad']-grip['closed_rad'])*physical[:,6]
    initial[6]=grip['closed_rad']+(grip['open_rad']-grip['closed_rad'])*initial[6]
    v=np.diff(np.vstack([initial,physical]),axis=0)/dt[:,None]
    a=np.diff(np.vstack([velocity,v]),axis=0)/dt[:,None]
    vl=np.r_[[config['arm']['probe_velocity_rad_s']]*6,config['gripper']['probe_velocity_rad_s']]
    al=np.r_[[config['arm']['probe_acceleration_rad_s2']]*6,config['gripper']['probe_acceleration_rad_s2']]
    for kind,values,limits in [('velocity',v,vl),('acceleration',a,al)]:
        for i,j in np.argwhere(np.abs(values)>limits+1e-9):
            append(kind,i,j,values[i,j],limits[j],times[i],'entry_boundary' if i==0 else 'inside_chunk')
    return dict(first_reason=first,events=events,rate_computation_valid=True,
                secant_velocity=v.tolist(),sampled_acceleration=a.tolist(),intervals=dt.tolist())


def crossing_time(times,values,threshold,direction):
    t=np.asarray(times);v=np.asarray(values);signed=(v-threshold)*direction
    indices=np.flatnonzero((signed[:-1]<0)&(signed[1:]>=0))
    if not len(indices):return None
    i=indices[0]
    return float(t[i]+(threshold-v[i])/(v[i+1]-v[i])*(t[i+1]-t[i]))
