"""Explicit diagnostic command intervention; never clips measured states."""
import numpy as np

def apply_open_margin(targets,closed_rad=-.74,open_rad=.15,margin_rad=0.):
    if not 0<=margin_rad<open_rad-closed_rad:raise ValueError('Invalid OPEN margin')
    result=np.asarray(targets,dtype=float).copy()
    if result.ndim!=2 or result.shape[1]!=7:raise ValueError('Expected Nx7')
    if not np.isfinite(result).all() or ((result[:,6]<0)|(result[:,6]>1)).any():raise ValueError('Invalid original commands')
    result[:,6]*=1-margin_rad/(open_rad-closed_rad)
    return result

def monitored_hold(targets,offsets,duration=2.):
    a=np.asarray(targets,dtype=float);t=np.asarray(offsets,dtype=float)
    if len(a)!=len(t) or not len(t) or duration<=0 or t[0]<=0 or (np.diff(t)<=0).any():raise ValueError('Invalid hold schedule')
    return np.vstack([a,a[-1]]),np.r_[t,t[-1]+duration]
