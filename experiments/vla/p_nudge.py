#!/usr/bin/env python3
"""P2-1: cube nudge during the approach (closed-loop probe). Evaluation only; never a policy input.

NudgeMixin slides the cube sideways while the policy (or the modular Teacher) is approaching:
from `start_s` after the observation-ready time, over `duration_s`, the cube pose is set every
20 ms of sim time along a straight line to xy0 + tangential offset (constant speed, orientation
unchanged, no twist). Tangential = perpendicular to the base->cube direction; positive = larger
azimuth (counter-clockwise seen from above). The slide is cancelled if the cube is attached first.
Mix in BEFORE the collector class: class X(NudgeMixin, Collector). `nudge=None` -> no effect.
The sent positions and timing are saved to <episode>/nudge.json and metadata.json['nudge'].
"""
import math
import numpy as np
from gazebo_msgs.srv import SetEntityState
from m1_collect import save
PERIOD_S=.02


def spec(mm,start_s,duration_s):
    return None if not mm else dict(tangential_mm=float(mm),start_s=float(start_s),duration_s=float(duration_s))


def target_xy(xy,mm):
    x,y=xy;r=math.hypot(x,y);return [x-y/r*mm/1000,y+x/r*mm/1000]


class NudgeMixin:
    nudge=None;_n=None;_nudge_client=None
    def prepare(self,path,scene,mode):
        self._n=None
        if self.nudge and self._nudge_client is None:self._nudge_client=self.create_client(SetEntityState,'/gazebo/set_entity_state')
        meta=super().prepare(path,scene,mode)
        if self.nudge:
            xy=list(meta.get('object_xy') or self.plan['scenes'][scene]['xy'])
            self._n=dict(self.nudge,t0=self.sim,xy0=xy,xy1=target_xy(xy,self.nudge['tangential_mm']),calls=0,last=-1.,done=False,start_sim=None,end_sim=None,cancelled=None)
        return meta
    def clock(self,msg):
        super().clock(msg);n=self._n
        if not n or n['done']:return
        t=self.sim-n['t0']-n['start_s']
        if t<0:return
        if any(e.get('event')=='attach' for e in self.attach_events):n.update(done=True,cancelled='attached_before_end');return
        f=1. if n['duration_s']<=0 else min(1.,t/n['duration_s'])
        if f<1 and self.sim-n['last']<PERIOD_S:return
        p=np.array(n['xy0'])+f*(np.array(n['xy1'])-np.array(n['xy0']))
        req=SetEntityState.Request();req.state.name=self.plan['object_id'];req.state.reference_frame='world'
        req.state.pose.position.x,req.state.pose.position.y=float(p[0]),float(p[1]);req.state.pose.position.z=float(self.plan['object_size_m'])/2;req.state.pose.orientation.w=1.
        self._nudge_client.call_async(req)
        if n['start_sim'] is None:n['start_sim']=self.sim;self.event('nudge_start',**self.nudge)
        n['last']=self.sim;n['calls']+=1
        if f>=1:n.update(done=True,end_sim=self.sim);self.event('nudge_end')
    def finish(self,path,meta,execution):
        if self._n:
            row={k:v for k,v in self._n.items() if k not in ('last','done')};row['ready_sim']=row.pop('t0');meta['nudge']=row;save(path/'nudge.json',row)
        self._n=None
        return super().finish(path,meta,execution)
