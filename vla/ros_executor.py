"""Paired ROS action transaction for simulation probes (no IK or object truth).

Caller supplies already validated trajectories. Pending/late acceptances are cancelled
on timeout. Cancellation is verified through action terminal results, not only request
acknowledgement. Keep the node spinning after errors for late responses.
"""
import time
import os
import rclpy
from builtin_interfaces.msg import Duration, Time
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from trajectory_msgs.msg import JointTrajectoryPoint


def stamp(seconds, cls=Time):
    ns=round(seconds*1e9)
    return cls(sec=ns//1000000000, nanosec=ns%1000000000)


def goal(joints, points, absolute_times, start, initial=None, velocities=None, initial_velocity=None):
    out=FollowJointTrajectory.Goal()
    out.trajectory.joint_names=[n + "_mimic" if os.environ.get("P3_MIMIC_INTERFACES") == "true" and "gripper" in n and n != "gripper_controller" else n for n in joints]
    out.trajectory.header.stamp=stamp(start)
    if initial is not None:
        # Explicit hold anchor prevents interpolation towards the first target BEFORE
        # a future header stamp on the installed Humble controller.
        pt=JointTrajectoryPoint(); pt.positions=[float(x) for x in initial]
        if velocities is not None:
            if initial_velocity is None or len(initial_velocity)!=len(joints):raise ValueError('initial velocity missing')
            pt.velocities=[float(x) for x in initial_velocity]
        out.trajectory.points.append(pt)
    if len(points) != len(absolute_times): raise ValueError('time length mismatch')
    if velocities is not None and (len(velocities)!=len(points) or any(len(v)!=len(joints) for v in velocities)):
        raise ValueError('velocity shape mismatch')
    previous=start
    for i,(p,t) in enumerate(zip(points,absolute_times)):
        if t <= previous: raise ValueError('nonincreasing time_from_start')
        previous=t
        pt=JointTrajectoryPoint()
        pt.positions=[float(x) for x in p]
        if velocities is not None:pt.velocities=[float(x) for x in velocities[i]]
        pt.time_from_start=stamp(t-start,Duration)
        out.trajectory.points.append(pt)
    return out


class PairedExecutor:
    def __init__(self,node,config):
        self.node=node
        self.clients=[ActionClient(node,FollowJointTrajectory,config[k]['action']) for k in ('arm','gripper')]

    def execute(self,goals,timeout=15,valid=lambda:True,tick=lambda:None):
        if not valid():
            return {'ok':False,'reason':'invalidated_before_send'}
        if not all(c.wait_for_server(timeout_sec=3) for c in self.clients):
            return {'ok':False,'reason':'server_missing'}
        started=time.monotonic(); abort=[False]; handles=[None,None]; results=[None,None]
        acceptance=[None,None]; cancel_futures=[]; canceled=set()
        def cancel(h):
            if id(h) not in canceled:
                canceled.add(id(h)); cancel_futures.append(h.cancel_goal_async())
        def accepted(i,f):
            if f.exception(): return
            h=f.result(); handles[i]=h; acceptance[i]=time.monotonic()-started
            if h and h.accepted:
                results[i]=h.get_result_async()
                if abort[0]: cancel(h)
        sends=[]
        for i,(c,g) in enumerate(zip(self.clients,goals)):
            f=c.send_goal_async(g); f.add_done_callback(lambda f,i=i:accepted(i,f)); sends.append(f)
        reason=None
        while time.monotonic()-started < timeout:
            rclpy.spin_once(self.node,timeout_sec=.01); tick()
            if not valid(): reason='invalidated'; break
            if any(f.done() and f.exception() for f in sends): reason='send_error'; break
            if any(h is not None and not h.accepted for h in handles): reason='partial_rejection'; break
            if any(f is not None and f.done() and (f.exception() or f.result().status!=4 or f.result().result.error_code!=0) for f in results):
                reason='controller_error'; break
            if all(f is not None and f.done() for f in results): break
        else: reason='watchdog_timeout'
        if reason:
            abort[0]=True
            for h in handles:
                if h and h.accepted: cancel(h)
            deadline=time.monotonic()+3
            while time.monotonic()<deadline:
                rclpy.spin_once(self.node,timeout_sec=.01)
                if all(f.done() for f in sends) and all(f is None or f.done() for f in results): break
        values=[]
        for f in results:
            values.append(None if f is None or not f.done() or f.exception() else
                          {'status':f.result().status,'error_code':f.result().result.error_code,
                           'error_string':f.result().result.error_string})
        return {'ok':reason is None and all(v and v['status']==4 and v['error_code']==0 for v in values),
                'reason':reason,'accepted':[bool(h and h.accepted) for h in handles],
                'accept_wall_s':acceptance,'results':values,'wall_s':time.monotonic()-started,
                'cancel_verified': bool(reason) and all(f.done() for f in sends) and
                    all(not h or not h.accepted or (v and v['status'] in (4,5,6)) for h,v in zip(handles,values))}
