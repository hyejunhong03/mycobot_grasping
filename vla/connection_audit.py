"""Enumerate sampled and continuous C3 violations without changing acceptance."""
import numpy as np
from scipy.interpolate import CubicHermiteSpline
from vla.chunk_connection_c3 import limits, physical
from vla.chunk_connection import extrema
from vla.diagnostics import motion_details


def inspect(plan,current,start,velocity,cfg):
    if not plan or not plan.get('ok'):return dict(candidate_available=False)
    times=np.asarray(plan['times']);actions=np.asarray(plan['actions']);slopes=np.asarray(plan['velocities'])
    result=dict(candidate_available=True,measured_qg=np.asarray(current).tolist(),measured_velocity=np.asarray(velocity).tolist(),
        start_sim=float(start),sampled=motion_details(actions,times,current,start,velocity,cfg),continuous=[])
    x=np.r_[0,times-start]
    if np.any(np.diff(x)<=0):return result
    q=np.vstack([physical(current,cfg),physical(actions,cfg)]);v=np.vstack([velocity,slopes]);lo,hi,vl,al=limits(cfg)
    names=cfg['arm']['joints']+[cfg['gripper']['joints'][0]];first=plan['act_indices'][0]
    for i,dt in enumerate(np.diff(x)):
        part=CubicHermiteSpline([0,dt],q[i:i+2],v[i:i+2]);ex=extrema(part)
        lower,upper=lo.copy(),hi.copy()
        # Same explicit measured-anchor envelope as C3, never changed for analysis.
        if i==0:lower[6]=min(lower[6],q[0,6]);upper[6]=max(upper[6],q[0,6])
        for kind,bound in [('lower',lower),('upper',upper),('velocity',vl),('acceleration',al)]:
            tolerance=1e-8 if kind=='acceleration' else 1e-9
            bad=ex[kind]<bound-tolerance if kind=='lower' else ex[kind]>bound+tolerance
            for j in np.flatnonzero(bad):
                result['continuous'].append(dict(kind=kind,joint_index=int(j),joint_name=names[j],segment=i,
                    zone='entry' if i==0 else 'internal_bridge' if i<=first else 'ACT_internal',
                    interval_s=float(dt),start_sim=float(start+x[i]),end_sim=float(start+x[i+1]),
                    value=float(ex[kind][j]),limit=float(bound[j])))
    return result
