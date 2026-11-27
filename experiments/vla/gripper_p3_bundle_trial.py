import os,json,sys,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import rclpy,yaml,numpy as np
os.environ['P3_OPEN_LOOP']='true'
from gripper_p3a import Probe as BaseProbe
from vla.contracts import ContractError
import gripper_followup as experiment
from gripper_structure_audit import audit
from m2_diagnostic_common import save
variant=os.environ['P3_VARIANT'];BASE=Path(os.environ.get('P3_OUTPUT_ROOT',str(ROOT/'experiments/vla/artifacts/p3_bundle_20261119')))/variant
experiment.BASE=BASE

class Probe(BaseProbe):
 def receive(self,key,msg):
  # Preserve values; translate only transport aliases back to physical joint names.
  if variant == 'D' and key in ('joints','gripper'):
   import copy
   msg=copy.deepcopy(msg)
   field='name' if key=='joints' else 'joint_names'
   setattr(msg,field,[n.removesuffix('_mimic') for n in getattr(msg,field)])
  super().receive(key,msg)

def main():
 BASE.mkdir(parents=True,exist_ok=False)
 cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());m2=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text());plan=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());plan['episode']['terminal_hold_s']=0.
 for k in ['arm','gripper']:
  cfg[k]['probe_velocity_rad_s']=m2['rollout'][k+'_velocity_rad_s'];cfg[k]['probe_acceleration_rad_s2']=m2['rollout'][k+'_acceleration_rad_s2']
 node=Probe(cfg,plan,BASE)
 try:
  node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),40)
  value=subprocess.run(['ros2','param','get','/gripper_trajectory_controller','open_loop_control'],capture_output=True,text=True,timeout=15,check=True).stdout
  assert value.strip().lower().endswith('true')
  audit(node.latest['urdf'],BASE/'structure');description=ET.fromstring(node.latest['urdf'])
  control=description.findall('./ros2_control/joint');finger=[j for j in control if 'gripper' in j.get('name','')]
  mimics=[j for j in finger if j.find("param[@name='mimic']") is not None];pid=[j for j in finger if j.find("param[@name='pos_kp']") is not None]
  assert len(mimics)==(5 if variant=='D' else 0)
  assert len(pid)==(6 if variant=='B' else 0)
  assert all(j.find("param[@name='pos_kp']") is None for j in control if j not in finger)
  for e in description.findall('.//gazebo/plugin/parameters'):
   p=Path(e.text.strip())
   if p.exists() and 'gripper_trajectory_controller' in p.read_text():(BASE/'generated_controllers.yaml').write_bytes(p.read_bytes())
  baseline=ROOT/'experiments/vla/artifacts/p3_bundle_20261119/baseline/generated_controllers.yaml'
  expected=yaml.safe_load(baseline.read_text())
  if variant=='D':
   params=expected['gripper_trajectory_controller']['ros__parameters']
   params['joints']=[n if n=='gripper_controller' else n+'_mimic' for n in params['joints']]
  assert yaml.safe_load((BASE/'generated_controllers.yaml').read_text())==expected
  if variant=='B':
   systems=description.findall('ros2_control');assert len(systems)==2
   for system in systems:
    joints=system.findall('joint')
    assert len(joints)==6
    assert all('gripper' in j.get('name') for j in joints) or all('gripper' not in j.get('name') for j in joints)
  from controller_manager_msgs.srv import ListHardwareInterfaces
  from rosidl_runtime_py.convert import message_to_ordereddict
  interfaces=node.service(ListHardwareInterfaces,'/controller_manager/list_hardware_interfaces')
  save(BASE/'hardware_interfaces.json',message_to_ordereddict(interfaces))
  save(BASE/'protocol.json',dict(variant=variant,launch_args=json.loads(os.environ['P3_LAUNCH_ARGS']),limits=cfg,parameter=value,mimic_count=len(mimics),pid_count=len(pid)))
  # Noncontact small gripper move and return; unchanged range/rate watchdog.
  node.monitor=True;node.fault=None;pre=[];arm=node.current()[:6].copy()
  for g in [.98,1.]:
   target=np.r_[arm,g]
   before=node.current().copy()
   entry=dict(target=target,before=before,arm_lower=cfg['arm']['lower'],arm_upper=cfg['arm']['upper'],passed=False)
   pre.append(entry)
   save(BASE/'preflight.json',dict(results=pre,passed=False,status='in_progress'))
   try:
    result=node.execute(target[None],np.array([2.]));actual=node.current()
    entry.update(actual=actual,execution=result,fault=node.fault,passed=bool(result['ok'] and node.fault is None and max(abs(actual[:6]-arm))<=.005 and abs(actual[6]-g)<=.02))
   except (ContractError,TimeoutError,ValueError) as error:
    entry.update(error=str(error),actual=node.current(),fault=node.fault)
   if not entry['passed']:break
  node.monitor=False;save(BASE/'preflight.json',dict(results=pre,passed=all(r['passed'] for r in pre),scope='Provisional setup tracking gate; not grasp success'))
  if not all(r['passed'] for r in pre):
   save(BASE/'complete.json',dict(completed=False,status='preflight_failed',cases=0));return
  for label in ['G2','G3','G4']:
   for model in ['B1','F0']:node.trial_g(label,model,'P3'+variant,0.)
  save(BASE/'complete.json',dict(completed=True,status='evaluated',cases=6))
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
