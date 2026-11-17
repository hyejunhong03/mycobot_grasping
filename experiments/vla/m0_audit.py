#!/usr/bin/env python3
"""M0 live simulator audit. Never run against hardware.

Uses ROS_DOMAIN_ID=121 by default via run_m0.sh. Requires the launched Gazebo robot,
/clock and simulator services before issuing motion. Raw audit artifacts are separate
from source; no ground truth enters the action adapter.
"""
import argparse
from collections import defaultdict, deque
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from rcl_interfaces.srv import ListParameters, GetParameters
from sensor_msgs.msg import Image, JointState, CameraInfo
from rosgraph_msgs.msg import Clock
from control_msgs.msg import JointTrajectoryControllerState
from gazebo_msgs.msg import ModelStates
from gazebo_msgs.srv import SetEntityState
from std_msgs.msg import String
from std_srvs.srv import Empty
from controller_manager_msgs.srv import ListControllers, ListHardwareInterfaces
from rosidl_runtime_py.convert import message_to_ordereddict
from vla.contracts import ChunkGate, gripper_fraction, validate_motion, split_actions
from vla.ros_executor import PairedExecutor, goal


def seconds(s): return s.sec+s.nanosec*1e-9

def command(args):
    p=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,timeout=20)
    return {'exit':p.returncode,'stdout':p.stdout,'stderr':p.stderr}


class Audit(Node):
    def __init__(self,cfg,out,sensor_qos=qos_profile_sensor_data):
        super().__init__('vla_m0_audit',parameter_overrides=[Parameter('use_sim_time',value=True)])
        self.cfg=cfg; self.out=out; self.gate=ChunkGate('m0'); self.sim=0.
        self.latest={}; self.samples=defaultdict(lambda:deque(maxlen=50000))
        self.counts=defaultdict(int); self.truth=[]; self.record_truth=False; self.images={}
        self.create_subscription(Clock,'/clock',self.clock,qos_profile_sensor_data)
        for key,typ,topic in [('joints',JointState,cfg['topics']['joints']),
                              ('rgb',Image,cfg['topics']['rgb']),('camera_info',CameraInfo,cfg['topics']['camera_info']),
                              ('arm',JointTrajectoryControllerState,cfg['arm']['state']),
                              ('arm_legacy',JointTrajectoryControllerState,'/arm_controller/state'),
                              ('gripper_legacy',JointTrajectoryControllerState,'/gripper_trajectory_controller/state'),
                              ('gripper',JointTrajectoryControllerState,cfg['gripper']['state'])]:
            self.create_subscription(typ,topic,lambda m,k=key:self.receive(k,m),sensor_qos)
        self.create_subscription(ModelStates,'/gazebo/model_states',self.models,qos_profile_sensor_data)
        self.create_subscription(String,'/robot_description',lambda m:self.latest.update(urdf=m.data),
                                 QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.paired_executor=PairedExecutor(self,cfg)

    def clock(self,m):
        self.sim=seconds(m.clock); self.gate.clock(self.sim); self.counts['clock']+=1

    def receive(self,key,m):
        self.latest[key]=m; self.counts[key]+=1
        stamp=seconds(m.header.stamp)
        # Controller reference/feedback arrays are small; image data is NOT copied here.
        item={'stamp':stamp,'received_sim':self.sim,'wall':time.monotonic()}
        if key in ('arm','gripper','arm_legacy','gripper_legacy'):
            item.update(reference=list(m.reference.positions),feedback=list(m.feedback.positions),
                        desired=list(m.desired.positions),actual=list(m.actual.positions))
        self.samples[key].append(item)

    def models(self,m):
        self.latest['models']=m
        if self.record_truth and 'cube' in m.name:
            i=m.name.index('cube'); p=m.pose[i].position; v=m.twist[i].linear
            self.truth.append([self.sim,p.x,p.y,p.z,v.x,v.y,v.z])

    def wait(self,predicate,timeout=15):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            rclpy.spin_once(self,timeout_sec=.01)
            if predicate(): return True
        raise TimeoutError('audit condition timeout')

    def spin(self,wall):
        end=time.monotonic()+wall
        while time.monotonic()<end: rclpy.spin_once(self,timeout_sec=.01)

    def service(self,typ,name,request=None):
        client=self.create_client(typ,name)
        try:
            if not client.wait_for_service(timeout_sec=5): raise RuntimeError('missing service '+name)
            f=client.call_async(request or typ.Request()); self.wait(f.done,10)
            if f.exception(): raise f.exception()
            return f.result()
        finally: self.destroy_client(client)

    def current(self):
        m=self.latest['joints']; values=dict(zip(m.name,m.position))
        return np.array([values[n] for n in self.cfg['arm']['joints']]+
                        [float(gripper_fraction(values[self.cfg['gripper']['joints'][0]],self.cfg['gripper']))])

    def move(self,target,duration=2,start_delay=.3,zero_stamp=False,invalid_gripper=False,timeout=15,anchor=True,tick=lambda:None):
        self.spin(.05); current=self.current(); now=self.sim
        arm,fingers=validate_motion([target],[now+(0 if zero_stamp else start_delay)+duration],current,
                                   now+max(0,start_delay) if not zero_stamp else now,self.cfg)
        start=0 if zero_stamp else now+start_delay
        targets=[duration] if zero_stamp else [start+duration]
        initial_arm=current[:6]
        initial_grip=(self.cfg['gripper']['closed_rad']+current[6]*(self.cfg['gripper']['open_rad']-self.cfg['gripper']['closed_rad']))*np.array(self.cfg['gripper']['multipliers'])
        goals=[goal(self.cfg[k]['joints'],p,targets,start,initial=init if anchor else None)
               for k,p,init in zip(('arm','gripper'),(arm,fingers),(initial_arm,initial_grip))]
        if invalid_gripper: goals[1].trajectory.joint_names[0]='invalid_joint_for_m0_test'
        epoch=self.gate.epoch
        result=self.paired_executor.execute(goals,timeout,valid=lambda:self.gate.epoch==epoch and not self.gate.reset_required,tick=tick)
        self.spin(.15)
        result.update(command_sim=now,start_sim=start,final_sim=self.sim,goals=[message_to_ordereddict(g) for g in goals],
                      target=list(map(float,target)),final_actual=list(map(float,self.current())),
                      max_arm_error_rad=float(np.max(np.abs(self.current()[:6]-target[:6]))),
                      gripper_error=float(abs(self.current()[6]-target[6])))
        return result

    def chunk_probe(self, delay):
        self.spin(.05)
        observed=self.sim
        actions=np.tile(np.r_[np.zeros(6),1.0],(self.cfg['timing']['horizon'],1))
        actions[:,0]=.001
        self.spin(delay)
        selected,times,indices=self.gate.select(actions,observed,self.sim,'m0',self.gate.epoch,self.cfg)
        start=self.sim+.05; current=self.current()
        arm,fingers=validate_motion(selected,times,current,start,self.cfg)
        grip=(self.cfg['gripper']['closed_rad']+current[6]*(self.cfg['gripper']['open_rad']-self.cfg['gripper']['closed_rad']))*np.array(self.cfg['gripper']['multipliers'])
        goals=[goal(self.cfg[k]['joints'],p,times,start,initial=initial)
               for k,p,initial in zip(('arm','gripper'),(arm,fingers),(current[:6],grip))]
        epoch=self.gate.epoch
        result=self.paired_executor.execute(goals,valid=lambda:self.gate.epoch==epoch and not self.gate.reset_required)
        result.update(observed_sim=observed,delay_wall_s=delay,indices=indices.tolist(),
                      absolute_targets=times.tolist(),goals=[message_to_ordereddict(g) for g in goals])
        return result

    def save_image(self,name):
        if 'rgb' not in self.latest: return None
        import cv2
        m=self.latest['rgb']
        a=np.frombuffer(m.data,dtype=np.uint8).reshape(m.height,m.step)[:,:m.width*3].reshape(m.height,m.width,3)
        if m.encoding=='rgb8': a=cv2.cvtColor(a,cv2.COLOR_RGB2BGR)
        elif m.encoding!='bgr8': raise ValueError('unexpected camera encoding '+m.encoding)
        cv2.imwrite(str(self.out/(name+'.png')),a)
        side=max(a.shape[:2]); top=(side-a.shape[0])//2; left=(side-a.shape[1])//2
        padded=cv2.copyMakeBorder(a,top,side-a.shape[0]-top,left,side-a.shape[1]-left,cv2.BORDER_CONSTANT,value=(0,0,0))
        cv2.imwrite(str(self.out/(name+'_224.png')),cv2.resize(padded,(224,224),interpolation=cv2.INTER_CUBIC))
        return {'encoding':m.encoding,'width':m.width,'height':m.height,'stamp':seconds(m.header.stamp)}

    def child(self,module,args,label,timeout=90):
        log=self.out/(label+'.log'); before=time.monotonic(); sim_before=self.sim
        with log.open('w') as f:
            env=dict(os.environ, MYCOBOT_ACTION_TRACE=str(self.out/(label+'_actions.jsonl')))
            proc=subprocess.Popen([sys.executable,'-m','mycobot_280_gazebo.'+module,'--ros-args','-p','use_sim_time:=true',*args],stdout=f,stderr=subprocess.STDOUT,env=env)
            try:
                while proc.poll() is None and time.monotonic()-before<timeout:
                    rclpy.spin_once(self,timeout_sec=.01)
                if proc.poll() is None:
                    proc.terminate()
                    try: proc.wait(3)
                    except subprocess.TimeoutExpired: proc.kill(); proc.wait()
                    raise TimeoutError(label)
            finally:
                if proc.poll() is None: proc.terminate(); proc.wait()
        return {'exit':proc.returncode,'wall_s':time.monotonic()-before,'sim_s':self.sim-sim_before,'log':log.name}

    def dump_runtime(self):
        data={}
        for node in ['gazebo','controller_manager','arm_controller','gripper_trajectory_controller','robot_state_publisher']:
            req=ListParameters.Request(); req.depth=10
            names=self.service(ListParameters,'/'+node+'/list_parameters',req).result.names
            req=GetParameters.Request(); req.names=names
            response=self.service(GetParameters,'/'+node+'/get_parameters',req)
            data[node]={n:message_to_ordereddict(v) for n,v in zip(names,response.values)}
        (self.out/'parameters.json').write_text(json.dumps(data,indent=2))
        return data


def run(args):
    out=Path(args.output).resolve(); out.mkdir(parents=True,exist_ok=False)
    cfg=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
    report={'scope':'Gazebo only, M0 audit; not M1 training data','config':cfg,'checks':{},'episodes':[]}
    def save():
        text=json.dumps(report,indent=2,ensure_ascii=False,
                        default=lambda v: v.item() if isinstance(v,np.generic) else str(v))
        tmp=out/'report.tmp';tmp.write_text(text);tmp.replace(out/'report.json')
    node=Audit(cfg,out)
    try:
        node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','camera_info','models','urdf']),30)
        if 'mycobot_280' not in node.latest['models'].name: raise RuntimeError('Gazebo model identity missing')
        report['git']=command(['git','rev-parse','HEAD'])
        report['git_status']=command(['git','status','--short'])
        files=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard'],cwd=ROOT,text=True).splitlines()
        report['source_sha256']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files if (ROOT/p).is_file() and (p.startswith(('vla/','configs/vla/','tests/vla/','experiments/vla/','src/mycobot_280_gazebo/')))}
        (out/'source.diff').write_text(command(['git','diff'])['stdout'])
        report['packages']=command(['dpkg-query','-W','gazebo','ros-humble-gazebo-ros2-control','ros-humble-joint-trajectory-controller','ros-humble-rclpy'])
        report['python']={k:importlib.metadata.version(k) if importlib.util.find_spec(k) else None for k in ['numpy','torch','transformers']}
        report['environment']={k:os.environ.get(k) for k in ['ROS_DISTRO','ROS_DOMAIN_ID','ROS_LOCALHOST_ONLY','GAZEBO_MASTER_URI','RMW_IMPLEMENTATION','DISPLAY']}
        report['topics']=node.get_topic_names_and_types()
        report['controllers']=message_to_ordereddict(node.service(ListControllers,'/controller_manager/list_controllers'))
        report['hardware']=message_to_ordereddict(node.service(ListHardwareInterfaces,'/controller_manager/list_hardware_interfaces'))
        node.dump_runtime()
        (out/'robot.urdf').write_text(node.latest['urdf'])
        urdf=ET.fromstring(node.latest['urdf']); limits={j.attrib['name']:j.find('limit').attrib for j in urdf.findall('joint') if j.find('limit') is not None}
        report['urdf_limits']=limits
        for i,n in enumerate(cfg['arm']['joints']):
            assert abs(float(limits[n]['lower'])-cfg['arm']['lower'][i])<1e-9
            assert abs(float(limits[n]['upper'])-cfg['arm']['upper'][i])<1e-9
        report['checks']['arm_limits_match_urdf']=True
        for k in ('arm','gripper'):
            m=node.latest[k]
            assert list(m.joint_names)==cfg[k]['joints']
            assert len(m.reference.positions)==6 and len(m.feedback.positions)==6
        report['checks']['controller_order_reference_feedback']=True
        report['camera_info']=message_to_ordereddict(node.latest['camera_info'])
        start=time.monotonic(); sim=node.sim; counts=dict(node.counts)
        node.spin(10)
        wall=time.monotonic()-start; elapsed=node.sim-sim
        report['measurement_window']={'wall_s':wall,'sim_s':elapsed,'real_time_factor':elapsed/wall}
        report['rates']={k:{'messages':node.counts[k]-counts.get(k,0),'wall_hz':(node.counts[k]-counts.get(k,0))/wall,
                           'sim_hz':(node.counts[k]-counts.get(k,0))/elapsed} for k in node.counts}
        report['samples']={k:list(v)[-3:] for k,v in node.samples.items()}
        report['checks']['rgb_present']=node.save_image('home_rgb')
        home=np.r_[np.zeros(6),1.0]
        assert node.child('go_home',[],'initial_home')['exit']==0
        report['checks']['manual_7d']=node.move(np.array([.05,-.05,0,0,0,0,.8]),duration=2)
        assert report['checks']['manual_7d']['ok']
        assert node.move(home)['ok']
        report['checks']['zero_stamp']=node.move(home,zero_stamp=True)
        assert report['checks']['zero_stamp']['ok']
        report['checks']['past_start']=node.move(home,start_delay=-.2)
        assert report['checks']['past_start']['ok']
        before=node.current().copy(); future_samples=[]
        def sample(): future_samples.append([node.sim,*node.current().tolist()])
        report['checks']['future_stamp']=node.move(np.r_[.03,np.zeros(5),1.],start_delay=.8,tick=sample)
        r=report['checks']['future_stamp']; pre=[x for x in future_samples if x[0]<r['start_sim']-.02]
        r['max_pre_start_motion_rad']=max((float(np.max(np.abs(np.array(x[1:7])-before[:6]))) for x in pre),default=None)
        assert r['ok'] and r['max_pre_start_motion_rad'] is not None and r['max_pre_start_motion_rad']<.005
        assert node.move(home)['ok']
        report['checks']['partial_rejection']=node.move(np.r_[.03,np.zeros(5),.9],start_delay=1,invalid_gripper=True)
        assert report['checks']['partial_rejection']['cancel_verified']
        report['checks']['watchdog']=node.move(home,duration=4,timeout=.2)
        assert report['checks']['watchdog']['cancel_verified']
        for delay in (.15,.3):
            key=f'chunk_delay_{delay}'
            report['checks'][key]=node.chunk_probe(delay)
            assert report['checks'][key]['ok']
        save(); print('M0 control probes passed; measuring observation and teacher',flush=True)
        assert node.child('go_look',[],'observation_pose')['exit']==0
        node.spin(1); report['checks']['observation_rgb']=node.save_image('observation_rgb')
        report['observation_qg']=node.current().tolist()
        start=time.monotonic(); node.spin(3)
        ages=[x['received_sim']-x['stamp'] for x in node.samples['rgb'] if x['wall']>=start]
        report['rgb_receive_age_s']={'p50':float(np.percentile(ages,50)),'p95':float(np.percentile(ages,95))}
        save()
        for i in range(args.episodes):
            reset_start=time.monotonic()
            assert node.child('go_home',[],f'ep{i:02d}_home')['exit']==0
            req=SetEntityState.Request(); req.state.name='cube'; req.state.reference_frame='world'
            req.state.pose.position.x=.18; req.state.pose.position.y=0.; req.state.pose.position.z=.0125; req.state.pose.orientation.w=1.
            assert node.service(SetEntityState,'/gazebo/set_entity_state',req).success
            node.spin(.5)
            assert node.child('go_look',[],f'ep{i:02d}_look')['exit']==0
            node.spin(.3)
            reset_wall=time.monotonic()-reset_start
            node.truth=[]; node.record_truth=True
            trial=node.child('demo_motion',[],f'ep{i:02d}_teacher')
            node.spin(1.2); node.record_truth=False
            a=np.array(node.truth); np.save(out/f'ep{i:02d}_object.npy',a)
            final=a[-1]; height0=float(np.median(a[:10,3])); above=a[:,3]>height0+.03
            max_hold=0.; begin=None
            for row,up in zip(a,above):
                if up and begin is None: begin=row[0]
                if not up: begin=None
                if begin is not None: max_hold=max(max_hold,row[0]-begin)
            tail=a[a[:,0]>a[-1,0]-1.]
            errors=np.linalg.norm(tail[:,1:3]-[.05,.17],axis=1)
            place=bool(len(tail)>5 and np.all(errors<.02) and np.max(np.abs(tail[:,3]-.0125))<.005 and np.max(np.linalg.norm(tail[:,4:7],axis=1))<.01)
            trial.update(index=i,reset_wall_s=reset_wall,max_lift_m=float(a[:,3].max()-height0),lift_hold_s=float(max_hold),
                         final_xyz=final[1:4].tolist(),place_error_m=float(np.linalg.norm(final[1:3]-[.05,.17])),
                         lift_ok=bool(max_hold>=.5),place_ok=place,success=bool(trial['exit']==0 and max_hold>=.5 and place))
            report['episodes'].append(trial);save()
            print(f"episode {i+1}/{args.episodes}: success={trial['success']}, sim={trial['sim_s']:.2f}s, wall={trial['wall_s']:.2f}s, place={trial['place_error_m']*1000:.2f}mm",flush=True)
        if args.episodes:
            eps=report['episodes']
            report['teacher_summary']={'n':len(eps),'successes':sum(e['success'] for e in eps),
                'wall_duration_p50_s':float(np.percentile([e['wall_s'] for e in eps],50)),
                'wall_duration_p95_s':float(np.percentile([e['wall_s'] for e in eps],95)),
                'sim_duration_p95_s':float(np.percentile([e['sim_s'] for e in eps],95)),
                'reset_wall_p50_s':float(np.percentile([e['reset_wall_s'] for e in eps],50)),
                'note':'Repeated single default cube/layout, not randomized task generalization. IK teacher only.'}
        # Last probe: installed gazebo_ros2_control does not resume updates promptly
        # after clock reversal. Cancel and latch reset; require simulator restart.
        assert node.child('go_home',[],'before_reset_home')['exit']==0
        reset_client=node.create_client(Empty,'/reset_simulation')
        if not reset_client.wait_for_service(timeout_sec=5): raise RuntimeError('reset service missing')
        begun=time.monotonic(); fired=[]
        def reset_tick():
            if not fired and time.monotonic()-begun>.3: fired.append(reset_client.call_async(Empty.Request()))
        report['checks']['clock_reset']=node.move(home,duration=4,tick=reset_tick)
        assert report['checks']['clock_reset']['reason']=='invalidated'
        assert report['checks']['clock_reset']['cancel_verified']
        node.destroy_client(reset_client)
        report['reset_recovery']='STOPPED: restart Gazebo before any subsequent task. Do not resume on the reversed clock.'
        report['completed']=True;save()
    except Exception as exc:
        report['completed']=False;report['error']=repr(exc);save();raise
    finally: node.destroy_node()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--episodes',type=int,default=0)
    args=p.parse_args();rclpy.init(args=[])
    try:run(args)
    finally:rclpy.shutdown()
