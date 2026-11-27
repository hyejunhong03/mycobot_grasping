"""Opt-in workspace Teacher: retry only the failed elevated place IK.

Other poses, timing, gripper commands and success criteria remain demo_motion's.
Joint-interpolation floor checks are screening, not full collision certification.
"""
import json,os
from pathlib import Path
import numpy as np
from . import demo_motion as demo
from .kinematics import solve,forward,LIMITS,FINGER_AXIS

def retry_place(target,tool,previous,original):
    records=[];candidates=[]
    seeds=[None,np.array([0.,-.5,-.9,-.2,0.,0.]),np.array([1.,-.5,-.9,-.2,0.,0.]),np.array([-1.,-.5,-.9,-.2,0.,0.])]
    for index,seed in enumerate(seeds):
        q,pos,error=solve(target,tool=tool,seed=seed)
        down=float((forward(q,tool)[:3,:3]@FINGER_AXIS)[2])
        delta=np.abs(q-previous)
        # Existing 4s move: zero-velocity cubic segment bounds.
        velocity=float(np.max(1.5*delta/4.));acceleration=float(np.max(6*delta/16.))
        heights=[float(forward(previous+(q-previous)*u,tool)[2,3]) for u in np.linspace(0,1,101)]
        valid=bool(error<=.002 and down<-.999 and np.all(q>=LIMITS[:,0]) and np.all(q<=LIMITS[:,1]) and velocity<=2. and acceleration<=10. and min(heights)>=.04)
        records.append(dict(seed_index=index,seed=None if seed is None else seed.tolist(),q=q.tolist(),position_error_m=error,finger_down_z=down,cubic_velocity_bound=velocity,cubic_acceleration_bound=acceleration,min_interpolated_tcp_z_m=min(heights),accepted=valid))
        if valid:candidates.append((float(np.linalg.norm(q-previous)),index,(q,pos,error)))
    chosen=min(candidates,key=lambda x:x[0]) if candidates else None
    info=dict(original_position_error_m=original[2],previous_q=np.asarray(previous).tolist(),target=list(target),candidates=records,selected_seed_index=chosen[1] if chosen else None,full_collision_check=False)
    return chosen[2] if chosen else original,info

class PlaceRetryTeacher(demo.DemoMotion):
    def _plan(self,pick,place,size,tool,pads):
        original_solver=demo.solve
        place_target=np.array([place[0],place[1],self.get_parameter('carry_height').value])
        calls=0
        def scoped_solver(target,**kwargs):
            nonlocal calls
            calls+=1
            result=original_solver(target,**kwargs)
            # demo_motion's fourth waypoint is elevated place. No retries elsewhere.
            if calls==4 and np.allclose(target,place_target,atol=1e-12) and result[2]>.002:
                result,info=retry_place(target,tool,kwargs['seed'],result)
                trace=os.environ.get('MYCOBOT_ACTION_TRACE')
                if trace:Path(trace).with_name('place_retry_ik.json').write_text(json.dumps(info,indent=2))
                self.get_logger().info(f"place retry: selected={info['selected_seed_index']}, error={result[2]*1000:.2f} mm")
            return result
        demo.solve=scoped_solver
        try:return super()._plan(pick,place,size,tool,pads)
        finally:demo.solve=original_solver

def main():
    demo.rclpy.init();node=None
    try:
        node=PlaceRetryTeacher();return 0 if node.run() else 1
    finally:
        if node is not None:node.destroy_node()
        demo.rclpy.shutdown()
if __name__=='__main__':raise SystemExit(main())
