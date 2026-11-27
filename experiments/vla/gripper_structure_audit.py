"""Inspect expanded URDF and its SDF conversion; no parameter changes."""
import json,subprocess,xml.etree.ElementTree as ET
from pathlib import Path

def audit(urdf,out):
 out.mkdir(parents=True,exist_ok=False);(out/'robot.urdf').write_text(urdf);root=ET.fromstring(urdf);joints={}
 for j in root.findall('joint'):
  if 'gripper' not in j.get('name',''):continue
  joints[j.get('name')]=dict(type=j.get('type'),limit=j.find('limit').attrib if j.find('limit') is not None else None,mimic=j.find('mimic').attrib if j.find('mimic') is not None else None,parent=j.find('parent').attrib,child=j.find('child').attrib)
 interfaces={j.get('name'):dict(command_interfaces=[x.get('name') for x in j.findall('command_interface')],parameters={x.get('name'):x.text for x in j.findall('param')}) for j in root.findall('./ros2_control/joint') if 'gripper' in j.get('name','')}
 result=subprocess.run(['gz','sdf','-p',str(out/'robot.urdf')],capture_output=True,text=True,timeout=30);(out/'conversion.stderr').write_text(result.stderr)
 sdf={}
 if result.returncode==0:
  (out/'converted.sdf').write_text(result.stdout);converted=ET.fromstring(result.stdout)
  for j in converted.findall('.//joint'):
   if 'gripper' in j.get('name',''):sdf[j.get('name')]=dict(lower=j.findtext('axis/limit/lower'),upper=j.findtext('axis/limit/upper'),effort=j.findtext('axis/limit/effort'),velocity=j.findtext('axis/limit/velocity'),physics=ET.tostring(j.find('physics'),encoding='unicode') if j.find('physics') is not None else None)
 rootpath=Path(__file__).resolve().parents[2]
 for name,path in [('controllers.yaml',rootpath/'src/mycobot_280_gazebo/config/mycobot_280_controllers.yaml'),('model.xacro',rootpath/'src/mycobot_280_gazebo/urdf/mycobot_280_m5_adaptive_gripper_gazebo.urdf.xacro')]: (out/name).write_bytes(path.read_bytes())
 (out/'audit.json').write_text(json.dumps(dict(urdf_joints=joints,control_interfaces=interfaces,sdf_conversion_returncode=result.returncode,sdf_joints=sdf,scope='URDF actually read from robot_description; SDF is offline conversion, not engine internal state dump. No physics parameters changed.'),indent=2)+'\n')
