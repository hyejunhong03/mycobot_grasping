#!/usr/bin/env python3
"""D3 controlled Gazebo replays without a policy or image encoder."""
import argparse,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import rclpy,yaml
from m1_collect import Collector
from m2_diagnostic_common import read,save
from vla.contracts import validate_motion,ContractError
from vla.data.alignment import replay_path
from vla.ros_executor import goal
from vla.checkpoint import assert_camera_mount
A=ROOT/'experiments/vla/artifacts'

class DiagnosticCollector(Collector):
    def __init__(self,*args):
        self.monitor=False;self.fault=None;self.age=[];self.last_age=-1.;super().__init__(*args)
    def clock(self,msg):
        super().clock(msg)
        if self.monitor and self.samples['rgb'] and self.sim-self.last_age>=.009:
            rgb=self.samples['rgb'][-1];self.age.append([self.sim,rgb['stamp'],rgb['received_sim'],time.monotonic(),self.sim-rgb['stamp'],rgb['received_sim']-rgb['stamp']]);self.last_age=self.sim
    def receive(self,key,msg):
        super().receive(key,msg)
        if self.monitor and key=='joints' and self.fault is None:
            q=self.current();tol=self.cfg.get('measurement_tolerance',1e-4);lo=np.r_[self.cfg['arm']['lower'],0];hi=np.r_[self.cfg['arm']['upper'],1]
            if np.any(q<lo-tol) or np.any(q>hi+tol):
                self.fault=dict(reason='measured_state_range',sim_s=self.sim,qg=q.tolist());self.event('diagnostic_range_fault',reason=self.fault['reason'],qg=self.fault['qg'])
    def valid(self):return self.fault is None and not self.gate.reset_required
    def execute(self,actions,offsets):
        self.spin(.015);current=self.current();m=self.latest['joints'];vs=dict(zip(m.name,m.velocity));velocity=np.array([vs[n] for n in self.cfg['arm']['joints']+[self.cfg['gripper']['joints'][0]]]);start=self.sim+.02;ts=start+offsets
        arm,fingers=validate_motion(actions,ts,current,start,self.cfg,current_velocity=velocity)
        drive=self.cfg['gripper']['closed_rad']+current[6]*(self.cfg['gripper']['open_rad']-self.cfg['gripper']['closed_rad']);initial=[current[:6],drive*np.array(self.cfg['gripper']['multipliers'])]
        goals=[goal(self.cfg[k]['joints'],a,ts,start,initial=i) for k,a,i in zip(('arm','gripper'),(arm,fingers),initial)]
        self.event('diagnostic_command',planned_header=start,absolute_times=ts.tolist(),targets=actions.tolist(),actual=current.tolist(),velocity=velocity.tolist())
        return self.paired_executor.execute(goals,timeout=float(offsets[-1])+10,valid=self.valid)
    def trial(self,path,condition):
        self.monitor=False;self.fault=None;self.age=[];self.last_age=-1
        meta=self.prepare(path,'S0','D3_'+condition);meta.update(split='diagnostic_only',purpose='Policy-free range/camera diagnosis; no full-task success claim')
        self.monitor=True;fixed=self.current()[:6].copy();records=[];reason=None
        try:
            if condition=='idle_camera':
                end=self.sim+70;self.wait(lambda:self.sim>=end,130)
            elif condition=='teacher_gripper':
                offsets,positions,correction=replay_path(A/'m1_z20/episodes/S0_00',self.cfg,.02);positions[:,:6]=fixed
                result=self.execute(positions[1:],offsets[1:]);records.append(dict(source='M1 S0_00 dense desired gripper',numerical_command_projection=correction,execution=result))
                if not result['ok']:reason=result['reason']
            else:
                commands=read(A/'m2_rollout_global_matched/S0_00/policy_commands.json')
                for i,c in enumerate(commands):
                    if not c.get('execution',{}).get('ok'):continue
                    actions=np.array(c['predicted_chunk'])[c['selected_indices']];offsets=np.array(c['absolute_times'])-(c['post_inference_sim']+.02)
                    if condition=='recorded_gripper':actions[:,:6]=fixed
                    result=self.execute(actions,offsets);records.append(dict(source_command=i,offsets=offsets,execution=result))
                    if not result['ok']:reason=result['reason'];break
        except (ContractError,TimeoutError,ValueError) as e:reason=str(e);self.event('diagnostic_abort',reason=reason)
        end=self.sim;save(path/'diagnostic_commands.json',records)
        self.finish(path,meta,dict(ok=reason is None,reason=reason,active_end_sim=end));self.monitor=False
        ages=np.array(self.age);np.save(path/'camera_age_probes.npy',ages)
        signals=np.load(path/'signals.npz');j=signals['joints'];active=j[(j[:,1]>=meta['ready_sim'])&(j[:,1]<=end)];g=active[:,9];tol=self.cfg.get('measurement_tolerance',1e-4)
        age=ages[(ages[:,0]>=meta['ready_sim'])&(ages[:,0]<=end)]
        row=dict(condition=condition,path=str(path.relative_to(ROOT)),policy_used=False,ready=meta['ready_sim'],end=end,reason=reason,range_fault=self.fault,command_transactions=len(records),actual_gripper_min=float(g.min()),actual_gripper_max=float(g.max()),gripper_out_of_range_samples=int(((g< -tol)|(g>1+tol)).sum()),joint_samples=len(g),camera_probes=len(age),stale_camera_probes=int((age[:,4]>.1).sum()),max_camera_age_s=float(age[:,4].max()),p95_camera_age_s=float(np.percentile(age[:,4],95)),max_receipt_lag_s=float(age[:,5].max()),command_schedule='Replay saved targets and within-chunk time offsets, fresh now+0.02 header/current-state anchor each transaction; original inter-chunk wall timing not forced',fault_watchdog='Measured range monitored during replay; no limit relaxation')
        save(path/'diagnostic_result.json',row);print(json.dumps(row),flush=True);return row

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=read(A/'m2_rollout_global_matched/protocol.json')['execution_contract'];plan=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());node=DiagnosticCollector(cfg,plan,out);rows=[]
    try:
        node.wait(lambda:node.sim>0 and all(k in node.latest for k in ('joints','arm','gripper','rgb','models','urdf')),40)
        assert 'mycobot_280' in node.latest['models'].name;assert_camera_mount(node.latest['urdf'],node.camera);(out/'robot.urdf').write_text(node.latest['urdf']);save(out/'protocol.json',dict(execution_contract=cfg,conditions=['idle_camera','teacher_gripper','recorded_gripper','recorded_arm_and_gripper'],policy_used=False))
        for i,condition in enumerate(['idle_camera','teacher_gripper','recorded_gripper','recorded_gripper','recorded_arm_and_gripper','recorded_arm_and_gripper']):
            rows.append(node.trial(out/f'{i:02d}_{condition}',condition));save(out/'results.json',rows)
    finally:
        if node.recorder:recorder=node.recorder;node.recorder=None;recorder.close()
        node.destroy_node()
if __name__=='__main__':
    rclpy.init(args=[])
    try:main()
    finally:
        if rclpy.ok():rclpy.shutdown()
