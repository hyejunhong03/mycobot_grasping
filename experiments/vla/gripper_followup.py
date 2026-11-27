"""G1-G4 policy-free diagnosis; original normalized-state watchdog retained."""
import json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,rclpy,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from m2_contact_probe import ContactProbe
from m2_diagnostic_common import save
from m2_d5_analyze import sha
from vla.contracts import ContractError
from vla.gripper_diagnostic_conditions import apply_open_margin,monitored_hold
BASE=ROOT/'experiments/vla/artifacts/gripper_followup_20261118'
SOURCES=ROOT/'experiments/vla/artifacts/w1_series_20261118/evaluation'

class Probe(ContactProbe):
    stream=None
    def receive(self,key,msg):
        super().receive(key,msg)
        if self.stream is None or not self.monitor or key not in ['joints','arm','gripper']:return
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        if key=='joints':row=dict(kind=key,stamp=stamp,receipt=self.sim,names=list(msg.name),position=list(msg.position),velocity=list(msg.velocity))
        elif key in ['arm','gripper']:
            row=dict(kind=key,stamp=stamp,receipt=self.sim,names=list(msg.joint_names),desired_position=list(msg.desired.positions),actual_position=list(msg.actual.positions),desired_velocity=list(msg.desired.velocities),actual_velocity=list(msg.actual.velocities))
        else:return
        self.stream.write(json.dumps(row)+'\n')
    def trial_g(self,label,model=None,experiment="G5",margin=0.):
        out=BASE/(experiment+'_'+label+('_'+model if model else ''))
        if out.exists():raise RuntimeError('Existing condition output')
        self.monitor=False;self.fault=None;self.remove_cube=label in ['G1','G2']
        meta=self.prepare(out,'S0',label);meta.update(split='diagnostic_only',purpose='G1-G4 normalized vs physical gripper limits',cube_absent_by_relocation=self.remove_cube)
        meta.update(experiment=experiment,open_margin_rad=margin,original_mapping_unchanged=True,hold_watchdog=True)
        meta['ready_sim']=self.sim;self.contacts=[];records=[];reason=None
        urdf=self.latest['urdf'];(out/'robot.urdf').write_text(urdf)
        limits={j.attrib['name']:dict(j.find('limit').attrib) for j in ET.fromstring(urdf).findall('joint') if j.find('limit') is not None}
        save(out/'limits_and_mapping.json',dict(limits=limits,gripper_mapping=self.cfg['gripper'],normalized_tolerance=self.cfg.get('measurement_tolerance',1e-4),normalized_guard_unchanged=True))
        self.stream=(out/'joint_controller_trace.jsonl').open('w');self.monitor=True
        try:
            if label=='G1':
                action=self.current().copy();action[6]=1.
                targets=apply_open_margin(action[None],margin_rad=margin);targets,offsets=monitored_hold(targets,[15.])
                result=self.execute(targets,offsets);records.append(dict(targets=targets,offsets=offsets,monitored_hold_s=2.,execution=result));reason=None if result['ok'] else result['reason']
            else:
                source=SOURCES/model/'normal_00/policy_commands.json';commands=[c for c in json.loads(source.read_text()) if 'transaction_index' in c];meta.update(source_command_file=str(source),source_command_sha256=sha(source))
                for i,c in enumerate(commands):
                    if 'transaction_index' not in c:continue
                    targets=np.array(c['predicted_chunk'])[c['selected_indices']].copy()
                    if label in ['G2','G3']:targets[:,6]=1.
                    targets=apply_open_margin(targets,margin_rad=margin)
                    offsets=np.array(c['absolute_times'])-c['header_start_sim']
                    if i==len(commands)-1:targets,offsets=monitored_hold(targets,offsets)
                    record=dict(source_index=i,targets=targets,offsets=offsets);records.append(record)
                    result=self.execute(targets,offsets);record['execution']=result
                    if not result['ok']:reason=result['reason'];break
        except (ContractError,TimeoutError,ValueError) as exc:reason=str(exc)
        finally:
            end=self.sim;self.monitor=False;self.stream.close();self.stream=None
        save(out/'commands.json',records);save(out/'contacts.json',self.contacts)
        save(out/'diagnostic_result.json',dict(condition=label,source_model=model,ready=meta['ready_sim'],end=end,reason=reason,fault=self.fault,transactions=len(records),policy_inference=False,simulation_only=True,replay_timing='Original within-chunk offsets; fresh header and measured anchor; original inter-chunk gaps not reproduced',cube_absent=self.remove_cube,experiment=experiment,open_margin_rad=margin,hold_watchdog=True,hold_definition='Last submitted trajectory retains its final target for 2 more seconds; existing executor valid callback cancels on fault; no additional passive hold'))
        self.finish(out,meta,dict(ok=reason is None,reason=reason,active_end_sim=end))
        print('COMPLETE',out.name,'reason',reason,flush=True)

def main():
    BASE.mkdir(parents=True,exist_ok=True)
    if (BASE/'protocol.json').exists():raise RuntimeError('Existing run: refusing overwrite')
    cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());m2=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text());plan=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());plan['episode']['terminal_hold_s']=0.
    for k in ['arm','gripper']:
        cfg[k]['probe_velocity_rad_s']=m2['rollout'][k+'_velocity_rad_s'];cfg[k]['probe_acceleration_rad_s2']=m2['rollout'][k+'_acceleration_rad_s2']
    original=[('G1',None)]+[(label,model) for label in ['G2','G3','G4'] for model in ['B1','F0']]
    cases=[(label,model,'G5',0.) for label,model in original]+[(label,model,'G8' if label=='G4' else 'G7',.005) for label,model in original]
    save(BASE/'protocol.json',dict(cases=cases,contract=cfg,repetitions=1,scope='one pilot per condition and source trajectory; no grasp success claim',no_cube='relocated to x=.6 outside workspace; not deleted',G4='saved submitted K2 targets; no policy inference; timing replay is not bit-identical original runtime'))
    node=Probe(cfg,plan,BASE)
    try:
        node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),40)
        from gripper_structure_audit import audit
        audit(node.latest['urdf'],BASE/'G6')
        for label,model,experiment,margin in cases:node.trial_g(label,model,experiment,margin)
        save(BASE/'complete.json',dict(completed=True,conditions=len(cases)))
    finally:
        if node.stream:node.stream.close()
        if node.recorder:
            recorder=node.recorder;node.recorder=None;recorder.close()
        node.destroy_node()
if __name__=='__main__':
    rclpy.init(args=[])
    try:main()
    finally:
        if rclpy.ok():rclpy.shutdown()
