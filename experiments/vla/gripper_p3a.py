"""P3-A only: identical baseline/false trajectories with richer contact recording."""
import os,json,sys,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import rclpy,yaml
import gripper_followup as experiment
from gripper_structure_audit import audit
from m2_diagnostic_common import save
variant=os.environ['P3_OPEN_LOOP'];assert variant in ['true','false']
BASE=ROOT/'experiments/vla/artifacts/gripper_physics_20261119'/('P3A_'+variant)
experiment.BASE=BASE

class Probe(experiment.Probe):
    def contact(self,msg,side):
        super().contact(msg,side)
        if not self.recorder or not self.contacts:return
        row=self.contacts[-1]
        for target,state in zip(row['states'],msg.states):
            def wrench(w):return dict(force=[w.force.x,w.force.y,w.force.z],torque=[w.torque.x,w.torque.y,w.torque.z])
            target.update(normals=[[v.x,v.y,v.z] for v in state.contact_normals],total_wrench=wrench(state.total_wrench),wrenches=[wrench(w) for w in state.wrenches])
        if self.stream is not None:
            self.stream.write(json.dumps(dict(kind='contact',**row))+'\n')
    def receive(self,key,msg):
        super().receive(key,msg)
        if self.stream is not None and self.monitor and key=='joints':
            self.stream.write(json.dumps(dict(kind='effort_observation',stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9,names=list(msg.name),effort=list(msg.effort),meaning='JointState effort; not calibrated joint reaction wrench'))+'\n')

def main():
 BASE.mkdir(parents=True,exist_ok=False)
 cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());m2=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text());plan=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());plan['episode']['terminal_hold_s']=0.
 for k in ['arm','gripper']:
  cfg[k]['probe_velocity_rad_s']=m2['rollout'][k+'_velocity_rad_s'];cfg[k]['probe_acceleration_rad_s2']=m2['rollout'][k+'_acceleration_rad_s2']
 node=Probe(cfg,plan,BASE)
 try:
  node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),40)
  value=subprocess.run(['ros2','param','get','/gripper_trajectory_controller','open_loop_control'],capture_output=True,text=True,timeout=15,check=True).stdout
  assert value.strip().lower().endswith(variant),value
  audit(node.latest['urdf'],BASE/'structure')
  for item in ET.fromstring(node.latest['urdf']).findall('.//gazebo/plugin/parameters'):
   file=Path(item.text.strip())
   if file.exists() and 'gripper_trajectory_controller' in file.read_text():
    (BASE/'generated_controllers.yaml').write_bytes(file.read_bytes())
  assert (BASE/'generated_controllers.yaml').exists()
  parsed=yaml.safe_load((BASE/'generated_controllers.yaml').read_text())
  assert parsed['gripper_trajectory_controller']['ros__parameters']['open_loop_control']==(variant=='true')
  if variant=='false':
   baseline=yaml.safe_load((BASE.parent/'P3A_true/generated_controllers.yaml').read_text())
   baseline['gripper_trajectory_controller']['ros__parameters']['open_loop_control']=False
   assert baseline==parsed,'More than one controller parameter changed'
  save(BASE/'protocol.json',dict(open_loop_control=variant,live_parameter=value,limits=cfg,changed_variable='gripper_trajectory_controller.open_loop_control only',margin=0.,force_measurement='Existing pad contact sensor wrenches; not joint reaction sensor'))
  for label in ['G2','G3','G4']:
   for model in ['B1','F0']:node.trial_g(label,model,'P3A',0.)
  save(BASE/'complete.json',dict(completed=True,cases=6))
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
