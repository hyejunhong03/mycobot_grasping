"""Nonblocking paired goals for receding-horizon simulation execution.

Every goal has a bounded horizon. Replacement is explicit and old goal terminal
results are retained. Any partial rejection or unexpected termination cancels all.
Callbacks and all bookkeeping run on the caller's ROS executor thread.
"""
import time
import rclpy
from rclpy.action import ActionClient
from control_msgs.action import FollowJointTrajectory


class Transaction:
    def __init__(self,owner,goals,index):
        self.owner=owner;self.index=index;self.started=time.monotonic();self.sent_sim=owner.node.sim
        self.handles=[None,None];self.results=[None,None];self.accept_wall=[None,None];self.accept_sim=[None,None]
        self.superseded=False;self.cancel_requested=False;self.cancelled_handles=set();self.cancel_futures=[]
        self.sends=[]
        for i,(client,g) in enumerate(zip(owner.clients,goals)):
            future=client.send_goal_async(g);future.add_done_callback(lambda f,i=i:self.accept(i,f));self.sends.append(future)
    def accept(self,i,f):
        if f.exception():return
        h=f.result();self.handles[i]=h;self.accept_wall[i]=time.monotonic()-self.started;self.accept_sim[i]=self.owner.node.sim
        if h and h.accepted:
            self.results[i]=h.get_result_async()
            if self.cancel_requested:self.cancel_handle(h)
    def cancel_handle(self,h):
        if id(h) not in self.cancelled_handles:
            self.cancelled_handles.add(id(h));self.cancel_futures.append(h.cancel_goal_async())
    def cancel(self):
        self.cancel_requested=True
        for h in self.handles:
            if h and h.accepted:self.cancel_handle(h)
    def accepted(self):return all(h is not None and h.accepted for h in self.handles)
    def terminal(self):
        return all(f.done() for f in self.sends) and all(h is not None and (not h.accepted or (r is not None and r.done())) for h,r in zip(self.handles,self.results))
    def values(self):
        return [None if r is None or not r.done() or r.exception() else dict(status=r.result().status,error_code=r.result().result.error_code,error_string=r.result().result.error_string) for r in self.results]
    def failure(self):
        if any(f.done() and f.exception() for f in self.sends):return 'send_error'
        if any(h is not None and not h.accepted for h in self.handles):return 'partial_rejection'
        if not self.accepted() and time.monotonic()-self.started>1:return 'accept_timeout'
        for r in self.results:
            if r is None or not r.done():continue
            if r.exception():return 'result_error'
            v=r.result()
            if v.status==4 and v.result.error_code==0:continue
            if (self.superseded or self.cancel_requested) and v.status==5 and v.result.error_code==0:continue
            return 'unexpected_controller_result'
        return None
    def summary(self):
        values=self.values()
        return dict(ok=self.terminal() and self.failure() is None,accepted=[bool(h and h.accepted) for h in self.handles],
                    accept_wall_s=self.accept_wall,accept_sim=self.accept_sim,send_sim=self.sent_sim,results=values,
                    superseded=self.superseded,cancel_requested=self.cancel_requested,
                    cancel_verified=self.cancel_requested and self.terminal() and all(not h.accepted or (v and v['status'] in (4,5,6)) for h,v in zip(self.handles,values)))


class StreamingExecutor:
    def __init__(self,node,config):
        self.node=node;self.clients=[ActionClient(node,FollowJointTrajectory,config[k]['action']) for k in ('arm','gripper')];self.transactions=[];self.pending_health=[]
    def ready(self):return all(c.wait_for_server(timeout_sec=3) for c in self.clients)
    def submit(self,goals):
        if self.transactions:self.transactions[-1].superseded=True
        tx=Transaction(self,goals,len(self.transactions));self.transactions.append(tx);self.pending_health.append(tx);return tx
    def failure(self):
        remaining=[]
        for tx in self.pending_health:
            reason=tx.failure()
            if reason:return reason
            if not tx.terminal():remaining.append(tx)
        self.pending_health=remaining
        return None
    def cancel_all(self):
        active=[tx for tx in self.transactions if not tx.terminal()]
        for tx in active:tx.cancel()
        deadline=time.monotonic()+3
        while time.monotonic()<deadline and any(not tx.terminal() for tx in active):
            if hasattr(self.node,'spin_control_once'):self.node.spin_control_once(.005)
            else:rclpy.spin_once(self.node,timeout_sec=.005)
        return all(tx.summary()['cancel_verified'] for tx in active)
    def close(self):
        verified=self.cancel_all()
        for client in self.clients:client.destroy()
        return verified
