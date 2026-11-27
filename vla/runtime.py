"""Pure runtime guards; no policy, ROS, clipping or relaxed motion limits."""
import numpy as np
from vla.contracts import ContractError


def observation_ready(stamp,received,now,last_stamp,max_age):
    return bool(np.isfinite([stamp,received,now]).all() and stamp>last_stamp
                and stamp<=received<=now and 0<=now-stamp<=max_age)


def measured_state_reason(qg,config):
    q=np.asarray(qg);tol=config.get('measurement_tolerance',1e-4)
    if q.shape!=(7,) or not np.isfinite(q).all():return 'state_shape'
    lo=np.r_[config['arm']['lower'],0.];hi=np.r_[config['arm']['upper'],1.]
    return 'measured_state_range' if np.any(q<lo-tol) or np.any(q>hi+tol) else None


def append_failure(records,reason,stage,sim,pending_index=None):
    """Only a failure before submission belongs to its pending command, never the last successful one."""
    failure=dict(reason=reason,stage=stage,sim_s=float(sim),command_index=pending_index)
    if pending_index is not None:
        record=records[pending_index]
        if record.get('execution',{}).get('ok'):raise ValueError('Cannot reject a successful command')
        record['rejection']=reason
    return failure
