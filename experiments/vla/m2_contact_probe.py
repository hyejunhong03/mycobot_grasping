#!/usr/bin/env python3
"""Replay the diagnosed gripper failure with independent pad contact logging."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import rclpy
import yaml
from gazebo_msgs.msg import ContactsState
from gazebo_msgs.srv import SetEntityState
from rclpy.qos import qos_profile_sensor_data
from m2_diagnose_live import DiagnosticCollector,A
from m2_diagnostic_common import read,save

class ContactProbe(DiagnosticCollector):
    def __init__(self,*args):
        super().__init__(*args);self.contacts=[];self.remove_cube=False
        for side in ('left','right'):
            self.create_subscription(ContactsState,'/contact/gripper_'+side+'1',lambda m,s=side:self.contact(m,s),qos_profile_sensor_data)
    def contact(self,m,side):
        if not self.recorder:return
        self.contacts.append(dict(side=side,stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9,receipt_sim=self.sim,
            states=[dict(collision1=s.collision1_name,collision2=s.collision2_name,depths=list(s.depths),positions=[[p.x,p.y,p.z] for p in s.contact_positions]) for s in m.states]))
    def prepare(self,*args):
        self.contacts=[];meta=super().prepare(*args)
        if self.remove_cube:
            request=SetEntityState.Request();request.state.name='cube';request.state.reference_frame='world';request.state.pose.position.x=.6;request.state.pose.position.z=.0125;request.state.pose.orientation.w=1.0
            if not self.service(SetEntityState,'/gazebo/set_entity_state',request).success:raise RuntimeError('Cube move failed')
            self.spin(.2);meta['cube_removed_after_visibility_check']=True
        return meta
    def trial(self,path,condition):
        result=super().trial(path,condition);save(path/'contacts.json',self.contacts)
        active=[c for c in self.contacts if c['receipt_sim']>=result['ready'] and c['states']]
        summary=dict(**result,nonempty_contacts=len(active),collision_pairs=sorted(set((s['collision1'],s['collision2']) for c in active for s in c['states'])),first_contact=active[0] if active else None,cube_removed=self.remove_cube)
        save(path/'contact_result.json',summary);return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=read(A/'m2_rollout_global_matched/protocol.json')['execution_contract'];plan=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());node=ContactProbe(cfg,plan,out);rows=[]
    try:
        node.wait(lambda:node.sim>0 and all(k in node.latest for k in ('joints','arm','gripper','rgb','models','urdf')),40)
        for i,remove in enumerate([False,True]):
            node.remove_cube=remove;rows.append(node.trial(out/f'{i:02d}_cube_{"removed" if remove else "present"}','recorded_arm_and_gripper'));save(out/'results.json',rows)
    finally:
        if node.recorder:recorder=node.recorder;node.recorder=None;recorder.close()
        node.destroy_node()
if __name__=='__main__':
    rclpy.init(args=[])
    try:main()
    finally:
        if rclpy.ok():rclpy.shutdown()
